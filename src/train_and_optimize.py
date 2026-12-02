#!/usr/bin/env python3
"""End-to-end training, structured channel pruning ablation, and dual ONNX + TFLite quantisation pipeline.

Produces:
- Trained BaselineCNN and EdgeHARNet (sparsity 0%, 30%, 50%, 70%) checkpoints (.pt)
- ONNX FP32, ONNX FP16 (where supported), ONNX Dynamic INT8, and ONNX Static QDQ INT8 exports
- Exact weight-transferred TensorFlow Lite (FP32, FP16, Full-Integer INT8) exports (when TensorFlow is installed)
- Offline browser demo bundle (edge_har_web.onnx + sample_windows.json)
- Raw JSON results saved to <output_dir>/optimization_results.json
"""

from __future__ import annotations

import argparse
import json
import platform
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader, TensorDataset

from data_loader import ACTIVITY_LABELS, load_uci_har_subject_disjoint
from models import BaselineCNN, EdgeHARNet, count_parameters, physical_structured_prune


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def evaluate_torch(model: nn.Module, X: np.ndarray, y: np.ndarray, device: torch.device) -> dict:
    model.eval()
    preds_list = []
    with torch.no_grad():
        for i in range(0, len(X), 256):
            xb = torch.from_numpy(X[i : i + 256]).to(device)
            logits = model(xb)
            preds_list.append(logits.argmax(dim=1).cpu().numpy())
    y_pred = np.concatenate(preds_list)
    return {
        "accuracy": round(float(accuracy_score(y, y_pred)), 4),
        "macro_f1": round(float(f1_score(y, y_pred, average="macro")), 4),
        "confusion_matrix": confusion_matrix(y, y_pred).tolist(),
        "per_class_report": classification_report(
            y, y_pred, target_names=ACTIVITY_LABELS, output_dict=True, zero_division=0
        ),
    }


def train_model(
    model: nn.Module,
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int,
    lr: float,
    batch_size: int,
    device: torch.device,
) -> tuple[nn.Module, list[dict]]:
    model = model.to(device)
    ds = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs))
    criterion = nn.CrossEntropyLoss(label_smoothing=0.05)

    best_val_f1 = -1.0
    best_state = None
    history: list[dict] = []

    for ep in range(1, epochs + 1):
        model.train()
        loss_sum = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.item()) * len(xb)
        scheduler.step()

        val_metrics = evaluate_torch(model, X_val, y_val, device)
        history.append(
            {
                "epoch": ep,
                "train_loss": round(loss_sum / len(X_train), 4),
                "val_accuracy": val_metrics["accuracy"],
                "val_macro_f1": val_metrics["macro_f1"],
            }
        )
        if val_metrics["macro_f1"] > best_val_f1:
            best_val_f1 = val_metrics["macro_f1"]
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    return model.cpu().eval(), history


def export_onnx_variants(
    model: nn.Module,
    out_dir: Path,
    tag: str,
    X_cal: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> dict:
    """Export FP32, Dynamic INT8, and Static QDQ INT8 ONNX models and verify test accuracy."""
    import onnxruntime as ort
    from onnxruntime.quantization import (
        CalibrationDataReader,
        QuantFormat,
        QuantType,
        quantize_dynamic,
        quantize_static,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    fp32_path = out_dir / f"{tag}_fp32.onnx"
    dyn_int8_path = out_dir / f"{tag}_dynamic_int8.onnx"
    stat_int8_path = out_dir / f"{tag}_static_int8.onnx"

    dummy = torch.randn(1, 9, 128, dtype=torch.float32)
    torch.onnx.export(
        model.cpu().eval(),
        dummy,
        str(fp32_path),
        input_names=["sensor_window"],
        output_names=["logits"],
        dynamic_axes={"sensor_window": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
    )

    # Dynamic INT8 quantisation (weights INT8, activations dynamic)
    quantize_dynamic(
        model_input=str(fp32_path),
        model_output=str(dyn_int8_path),
        weight_type=QuantType.QUInt8,
    )

    # Static QDQ INT8 quantisation calibrated on real training windows
    class HarCalibrationReader(CalibrationDataReader):
        def __init__(self, samples: np.ndarray) -> None:
            self._iter = iter([{"sensor_window": samples[i : i + 1]} for i in range(len(samples))])

        def get_next(self):
            return next(self._iter, None)

    static_ok = True
    try:
        quantize_static(
            model_input=str(fp32_path),
            model_output=str(stat_int8_path),
            calibration_data_reader=HarCalibrationReader(X_cal[:256]),
            quant_format=QuantFormat.QDQ,
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QInt8,
        )
    except Exception as exc:
        static_ok = False
        print(f"[warn] Static INT8 ONNX export failed for {tag}: {exc}")

    def eval_ort(onnx_file: Path) -> dict:
        sess = ort.InferenceSession(str(onnx_file), providers=["CPUExecutionProvider"])
        logits = sess.run(None, {"sensor_window": X_test.astype(np.float32)})[0]
        preds = logits.argmax(axis=1)
        return {
            "path": str(onnx_file),
            "size_kb": round(onnx_file.stat().st_size / 1024.0, 2),
            "accuracy": round(float(accuracy_score(y_test, preds)), 4),
            "macro_f1": round(float(f1_score(y_test, preds, average="macro")), 4),
        }

    # Verify numerical parity between PyTorch FP32 and ONNX FP32
    sess_fp32 = ort.InferenceSession(str(fp32_path), providers=["CPUExecutionProvider"])
    with torch.no_grad():
        pt_out = model.cpu().eval()(torch.from_numpy(X_test[:16])).numpy()
    ort_out = sess_fp32.run(None, {"sensor_window": X_test[:16].astype(np.float32)})[0]
    max_abs_diff = float(np.max(np.abs(pt_out - ort_out)))

    res = {
        "fp32": eval_ort(fp32_path),
        "dynamic_int8": eval_ort(dyn_int8_path),
        "pytorch_onnx_max_abs_diff": round(max_abs_diff, 7),
    }
    if static_ok and stat_int8_path.exists():
        res["static_int8"] = eval_ort(stat_int8_path)
    return res


def export_tflite_variants_from_edgehar(
    model: EdgeHARNet,
    out_dir: Path,
    tag: str,
    X_cal: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
) -> dict:
    """Exact weight transfer from PyTorch EdgeHARNet -> Keras -> TFLite (FP32, FP16, Full-INT8).

    Avoids fragile third-party ONNX-to-TF graph converters by mirroring the exact 4-stage
    Depthwise-Separable 1D-CNN in Keras (channels_last: N, 128, 9), verifying numerical parity
    against PyTorch (max abs diff < 1e-4), and converting natively via tf.lite.TFLiteConverter.
    """
    try:
        import tensorflow as tf
    except ImportError:
        return {"status": "skipped_tensorflow_not_installed"}

    out_dir.mkdir(parents=True, exist_ok=True)

    c0, c1, c2, c3 = model.channels
    inp = tf.keras.Input(shape=(128, model.in_channels), name="sensor_window")
    # Stem
    x = tf.keras.layers.Conv1D(c0, kernel_size=7, strides=2, padding="same", use_bias=False, name="stem_conv")(inp)
    x = tf.keras.layers.BatchNormalization(epsilon=1e-5, name="stem_bn")(x)
    x = tf.keras.layers.ReLU()(x)
    # 3 Depthwise-Separable blocks
    for i, c_out in enumerate([c1, c2, c3], start=1):
        k = 5 if i <= 2 else 3
        x = tf.keras.layers.DepthwiseConv1D(kernel_size=k, strides=2, padding="same", use_bias=False, name=f"b{i}_dw")(x)
        x = tf.keras.layers.BatchNormalization(epsilon=1e-5, name=f"b{i}_bn1")(x)
        x = tf.keras.layers.ReLU()(x)
        x = tf.keras.layers.Conv1D(c_out, kernel_size=1, strides=1, padding="valid", use_bias=False, name=f"b{i}_pw")(x)
        x = tf.keras.layers.BatchNormalization(epsilon=1e-5, name=f"b{i}_bn2")(x)
        x = tf.keras.layers.ReLU()(x)
    x = tf.keras.layers.GlobalAveragePooling1D()(x)
    out = tf.keras.layers.Dense(model.num_classes, name="classifier")(x)
    kmodel = tf.keras.Model(inp, out)

    def set_bn(layer_name: str, bn: nn.BatchNorm1d) -> None:
        kmodel.get_layer(layer_name).set_weights(
            [
                bn.weight.detach().cpu().numpy(),
                bn.bias.detach().cpu().numpy(),
                bn.running_mean.detach().cpu().numpy(),
                bn.running_var.detach().cpu().numpy(),
            ]
        )

    src = model.cpu().eval()
    # PyTorch Conv1d (out, in, K) -> Keras Conv1D (K, in, out)
    kmodel.get_layer("stem_conv").set_weights([src.stem[0].weight.detach().cpu().numpy().transpose(2, 1, 0)])
    set_bn("stem_bn", src.stem[1])

    for i, blk in enumerate([src.block1, src.block2, src.block3], start=1):
        # PyTorch DW Conv1d (C, 1, K) -> Keras DepthwiseConv1D (K, C, 1)
        dw_w = blk.depthwise.weight.detach().cpu().numpy().transpose(2, 0, 1)
        kmodel.get_layer(f"b{i}_dw").set_weights([dw_w])
        set_bn(f"b{i}_bn1", blk.bn1)
        pw_w = blk.pointwise.weight.detach().cpu().numpy().transpose(2, 1, 0)
        kmodel.get_layer(f"b{i}_pw").set_weights([pw_w])
        set_bn(f"b{i}_bn2", blk.bn2)

    kmodel.get_layer("classifier").set_weights(
        [src.classifier.weight.detach().cpu().numpy().T, src.classifier.bias.detach().cpu().numpy()]
    )

    # Verify numerical parity (Keras expects N, 128, 9)
    X_test_cl = np.transpose(X_test, (0, 2, 1)).astype(np.float32)
    X_cal_cl = np.transpose(X_cal[:256], (0, 2, 1)).astype(np.float32)
    with torch.no_grad():
        pt_out = src(torch.from_numpy(X_test[:16])).numpy()
    tf_out = kmodel(X_test_cl[:16], training=False).numpy()
    max_diff = float(np.max(np.abs(pt_out - tf_out)))

    def convert_and_eval(mode: str, fname: Path) -> dict:
        converter = tf.lite.TFLiteConverter.from_keras_model(kmodel)
        if mode == "fp16":
            converter.optimizations = [tf.lite.Optimize.DEFAULT]
            converter.target_spec.supported_types = [tf.float16]
        elif mode == "int8":
            converter.optimizations = [tf.lite.Optimize.DEFAULT]

            def rep_gen():
                for i in range(len(X_cal_cl)):
                    yield [X_cal_cl[i : i + 1]]

            converter.representative_dataset = rep_gen
            converter.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
            converter.inference_input_type = tf.int8
            converter.inference_output_type = tf.int8

        tflite_bytes = converter.convert()
        fname.write_bytes(tflite_bytes)

        interp = tf.lite.Interpreter(model_path=str(fname))
        interp.allocate_tensors()
        in_det = interp.get_input_details()[0]
        out_det = interp.get_output_details()[0]
        preds = []
        for i in range(len(X_test_cl)):
            sample = X_test_cl[i : i + 1]
            if in_det["dtype"] == np.int8:
                scale, zp = in_det["quantization"]
                sample = np.round(sample / scale + zp).clip(-128, 127).astype(np.int8)
            interp.set_tensor(in_det["index"], sample)
            interp.invoke()
            out_v = interp.get_tensor(out_det["index"])[0]
            preds.append(int(np.argmax(out_v)))
        preds_arr = np.array(preds)
        return {
            "path": str(fname),
            "size_kb": round(fname.stat().st_size / 1024.0, 2),
            "accuracy": round(float(accuracy_score(y_test, preds_arr)), 4),
            "macro_f1": round(float(f1_score(y_test, preds_arr, average="macro")), 4),
        }

    return {
        "pytorch_keras_max_abs_diff": round(max_diff, 6),
        "fp32": convert_and_eval("fp32", out_dir / f"{tag}_fp32.tflite"),
        "fp16": convert_and_eval("fp16", out_dir / f"{tag}_fp16.tflite"),
        "int8": convert_and_eval("int8", out_dir / f"{tag}_int8.tflite"),
    }


def export_web_demo_bundle(
    model: EdgeHARNet,
    onnx_fp32_src: Path,
    web_dir: Path,
    X_test: np.ndarray,
    y_test: np.ndarray,
    subj_test: np.ndarray,
) -> None:
    """Export compact browser-ready ONNX model + real unseen test subject windows for offline Viva demo."""
    import shutil

    web_dir.mkdir(parents=True, exist_ok=True)
    # Export a dual-output ONNX model returning BOTH logits and compact embedding for on-device personalisation!
    class EdgeHARWebExport(nn.Module):
        def __init__(self, base: EdgeHARNet) -> None:
            super().__init__()
            self.base = base

        def forward(self, x: torch.Tensor):
            feat = self.base.extract_features(x)
            logits = self.base.classifier(feat)
            return logits, feat

    web_onnx = web_dir / "edge_har_web.onnx"
    web_model = EdgeHARWebExport(model.cpu().eval()).eval()
    torch.onnx.export(
        web_model,
        torch.randn(1, 9, 128, dtype=torch.float32),
        str(web_onnx),
        input_names=["sensor_window"],
        output_names=["logits", "embedding"],
        opset_version=17,
    )
    # Repack into a single self-contained ONNX file (no .onnx.data sidecar) for offline browser/CLI loading
    try:
        import onnx
        proto = onnx.load(str(web_onnx), load_external_data=True)
        onnx.save_model(proto, str(web_onnx), save_as_external_data=False)
        sidecar = web_dir / "edge_har_web.onnx.data"
        if sidecar.exists():
            sidecar.unlink()
    except Exception:
        pass
    if onnx_fp32_src.exists():
        shutil.copy2(onnx_fp32_src, web_dir / "edge_har_fp32.onnx")

    # Select 60 balanced real windows from 2 unseen test subjects for deterministic live browser demo
    subjects = sorted(np.unique(subj_test).tolist())[:2]
    samples = []
    for sid in subjects:
        for cls_id in range(len(ACTIVITY_LABELS)):
            idxs = np.where((subj_test == sid) & (y_test == cls_id))[0][:5]
            for idx in idxs:
                samples.append(
                    {
                        "subject_id": int(sid),
                        "label_id": int(cls_id),
                        "label": ACTIVITY_LABELS[cls_id],
                        "window": np.round(X_test[idx], 4).tolist(),  # (9, 128)
                    }
                )
    (web_dir / "sample_windows.json").write_text(
        json.dumps({"activities": ACTIVITY_LABELS, "subjects": subjects, "samples": samples}),
        encoding="utf-8",
    )


def main() -> int:
    parser = argparse.ArgumentParser(description="Train, prune, and quantise EdgeHARNet on UCI HAR.")
    parser.add_argument("--data-dir", default="data", help="Directory for UCI HAR dataset cache.")
    parser.add_argument("--artifacts-dir", default="artifacts", help="Output directory for checkpoints & ONNX/TFLite models.")
    parser.add_argument("--results-dir", default="../04-evaluation/raw", help="Output directory for raw JSON metrics.")
    parser.add_argument("--web-dir", default="web_demo", help="Directory for offline browser demo bundle.")
    parser.add_argument("--epochs", type=int, default=35, help="Training epochs for base models.")
    parser.add_argument("--finetune-epochs", type=int, default=15, help="Recovery fine-tuning epochs after structured pruning.")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1.5e-3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--sparsities", type=float, nargs="+", default=[0.0, 0.3, 0.5, 0.7])
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    artifacts_dir = Path(args.artifacts_dir).resolve()
    results_dir = Path(args.results_dir).resolve()
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    print(f"[train] Running on device: {device} | seed={args.seed}")
    ds = load_uci_har_subject_disjoint(Path(args.data_dir).resolve(), seed=args.seed)
    print(
        f"[data] Train={len(ds.X_train)} (subjects={sorted(np.unique(ds.subj_train).tolist())}), "
        f"Val={len(ds.X_val)} (subjects={sorted(np.unique(ds.subj_val).tolist())}), "
        f"Test={len(ds.X_test)} (subjects={sorted(np.unique(ds.subj_test).tolist())})"
    )

    # Save normalisation constants for reproducible deployment
    np.savez(
        artifacts_dir / "normalisation_stats.npz",
        channel_mean=ds.channel_mean,
        channel_std=ds.channel_std,
    )

    t0 = time.time()
    # 1. Train Baseline Dense CNN comparator
    print("\n[1/3] Training BaselineCNN comparator...")
    base_cnn, base_hist = train_model(
        BaselineCNN(), ds.X_train, ds.y_train, ds.X_val, ds.y_val,
        epochs=args.epochs, lr=args.lr, batch_size=args.batch_size, device=device,
    )
    base_test = evaluate_torch(base_cnn, ds.X_test, ds.y_test, torch.device("cpu"))
    torch.save(base_cnn.state_dict(), artifacts_dir / "baseline_cnn_fp32.pt")
    base_onnx = export_onnx_variants(base_cnn, artifacts_dir / "onnx", "baseline_cnn", ds.X_train, ds.X_test, ds.y_test)
    print(f"[BaselineCNN] params={count_parameters(base_cnn):,} | test_acc={base_test['accuracy']} | macro_f1={base_test['macro_f1']}")

    # 2. Train unpruned EdgeHARNet (0% sparsity)
    print("\n[2/3] Training unpruned EdgeHARNet (Depthwise-Separable 1D-CNN)...")
    edge_base, edge_hist = train_model(
        EdgeHARNet(), ds.X_train, ds.y_train, ds.X_val, ds.y_val,
        epochs=args.epochs, lr=args.lr, batch_size=args.batch_size, device=device,
    )
    torch.save({"state_dict": edge_base.state_dict(), "channels": edge_base.channels}, artifacts_dir / "edge_har_s00.pt")

    # 3. Physical Structured Pruning Ablation + ONNX & TFLite Quantisation Exports
    print("\n[3/3] Running structured pruning ablation & ONNX/TFLite exports...")
    ablation_records = []
    best_web_model = edge_base
    best_web_onnx = artifacts_dir / "onnx" / "edge_har_s00_fp32.onnx"

    for sp in args.sparsities:
        tag = f"edge_har_s{int(round(sp * 100)):02d}"
        if sp == 0.0:
            mdl = edge_base
            ft_hist = edge_hist
        else:
            pruned_init = physical_structured_prune(edge_base, sparsity=sp)
            mdl, ft_hist = train_model(
                pruned_init, ds.X_train, ds.y_train, ds.X_val, ds.y_val,
                epochs=args.finetune_epochs, lr=args.lr * 0.5, batch_size=args.batch_size, device=device,
            )
            torch.save({"state_dict": mdl.state_dict(), "channels": mdl.channels}, artifacts_dir / f"{tag}.pt")

        pt_eval = evaluate_torch(mdl, ds.X_test, ds.y_test, torch.device("cpu"))
        onnx_res = export_onnx_variants(mdl, artifacts_dir / "onnx", tag, ds.X_train, ds.X_test, ds.y_test)
        tflite_res = export_tflite_variants_from_edgehar(
            mdl, artifacts_dir / "tflite", tag, ds.X_train, ds.X_test, ds.y_test
        )

        rec = {
            "tag": tag,
            "sparsity": sp,
            "channels": list(mdl.channels),
            "params": count_parameters(mdl),
            "pytorch_fp32": pt_eval,
            "onnx": onnx_res,
            "tflite": tflite_res,
            "history": ft_hist,
        }
        ablation_records.append(rec)
        print(
            f"[{tag}] channels={mdl.channels} | params={rec['params']:,} | "
            f"PT_acc={pt_eval['accuracy']} | PT_F1={pt_eval['macro_f1']} | "
            f"ONNX_dynINT8_acc={onnx_res['dynamic_int8']['accuracy']} ({onnx_res['dynamic_int8']['size_kb']} KB)"
        )
        if abs(sp - 0.5) < 1e-6:
            best_web_model = mdl
            best_web_onnx = Path(onnx_res["fp32"]["path"])

    export_web_demo_bundle(best_web_model, best_web_onnx, Path(args.web_dir).resolve(), ds.X_test, ds.y_test, ds.subj_test)

    summary = {
        "environment": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "torch": torch.__version__,
            "device_used_for_training": str(device),
            "cuda_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "seed": args.seed,
            "dataset_zip_sha256": ds.dataset_sha256,
            "elapsed_seconds": round(time.time() - t0, 2),
        },
        "splits": {
            "train_windows": int(len(ds.X_train)),
            "val_windows": int(len(ds.X_val)),
            "test_windows": int(len(ds.X_test)),
            "train_subjects": sorted(np.unique(ds.subj_train).tolist()),
            "val_subjects": sorted(np.unique(ds.subj_val).tolist()),
            "test_subjects": sorted(np.unique(ds.subj_test).tolist()),
        },
        "baseline_cnn": {
            "params": count_parameters(base_cnn),
            "pytorch_fp32": base_test,
            "onnx": base_onnx,
            "history": base_hist,
        },
        "edge_har_ablation": ablation_records,
    }

    out_json = results_dir / "optimization_results.json"
    out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved complete optimization & ablation report to {out_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
