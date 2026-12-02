"""Automated pytest verification suite for the COM7002 Edge-Native AI Framework."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

SRC_DIR = Path(__file__).resolve().parent.parent / "src"
sys.path.insert(0, str(SRC_DIR))


def test_local_butterworth_denoise_preserves_shape_and_dtype():
    from data_loader import local_butterworth_denoise

    rng = np.random.default_rng(0)
    raw = rng.standard_normal((12, 9, 128)).astype(np.float32)
    out = local_butterworth_denoise(raw, fs=50.0, cutoff_hz=20.0, order=3)
    assert out.shape == raw.shape
    assert out.dtype == np.float32
    assert np.all(np.isfinite(out))


def test_edge_har_net_forward_and_physical_pruning_reduces_parameters():
    torch = pytest.importorskip("torch")
    from models import BaselineCNN, EdgeHARNet, count_parameters, physical_structured_prune

    x = torch.randn(4, 9, 128)
    base_cnn = BaselineCNN()
    edge_0 = EdgeHARNet()
    assert edge_0(x).shape == (4, 6)
    assert edge_0.extract_features(x).shape == (4, edge_0.channels[-1])
    assert count_parameters(edge_0) < count_parameters(base_cnn)

    edge_30 = physical_structured_prune(edge_0, sparsity=0.3)
    edge_50 = physical_structured_prune(edge_0, sparsity=0.5)
    edge_70 = physical_structured_prune(edge_0, sparsity=0.7)

    assert count_parameters(edge_0) > count_parameters(edge_30) > count_parameters(edge_50) > count_parameters(edge_70)
    for m in (edge_30, edge_50, edge_70):
        assert m(x).shape == (4, 6)


def test_on_device_personalisation_executes_locally():
    torch = pytest.importorskip("torch")
    from models import EdgeHARNet
    from personalisation import head_finetune_predict, prototype_calibrate_predict

    rng = np.random.default_rng(42)
    model = EdgeHARNet(channels=(16, 32, 48, 64)).eval()
    sup_f = rng.standard_normal((30, 64)).astype(np.float32)
    sup_y = np.tile(np.arange(6), 5)
    qry_f = rng.standard_normal((24, 64)).astype(np.float32)
    qry_lg = rng.standard_normal((24, 6)).astype(np.float32)

    p_preds, p_ms = prototype_calibrate_predict(sup_f, sup_y, qry_f, qry_lg)
    h_preds, h_ms, head_kb = head_finetune_predict(model.classifier, sup_f, sup_y, qry_f, steps=5)

    assert p_preds.shape == (24,)
    assert h_preds.shape == (24,)
    assert p_ms >= 0.0 and h_ms >= 0.0
    assert head_kb < 5.0  # Lightweight <5 KB head adaptation footprint


def test_onnx_export_numerical_parity(tmp_path):
    torch = pytest.importorskip("torch")
    ort = pytest.importorskip("onnxruntime")
    from models import EdgeHARNet

    model = EdgeHARNet(channels=(16, 32, 48, 64)).eval()
    x = torch.randn(2, 9, 128)
    onnx_file = tmp_path / "parity_test.onnx"
    torch.onnx.export(
        model,
        x[:1],
        str(onnx_file),
        input_names=["sensor_window"],
        output_names=["logits"],
        dynamic_axes={"sensor_window": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
    )
    sess = ort.InferenceSession(str(onnx_file), providers=["CPUExecutionProvider"])
    ort_out = sess.run(None, {"sensor_window": x.numpy()})[0]
    with torch.no_grad():
        pt_out = model(x).numpy()
    assert np.allclose(pt_out, ort_out, atol=1e-4)
