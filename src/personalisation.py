#!/usr/bin/env python3
"""Privacy-preserving on-device per-user personalisation evaluation on unseen UCI HAR test subjects.

Evaluates TWO zero-cloud-upload local adaptation methods across all unseen test subjects (n=9)
for K in {5, 10, 20} local labelled windows per class:
1. Cosine Prototype Calibration (zero backpropagation; <2 ms in browser JS or edge CPU)
2. Frozen-Backbone Linear Head Adaptation (L2-anchored local SGD on classifier head only; <50 ms)

Strict zero-leakage protocol:
- For each unseen test subject u, windows are split per class into a local support set S_u
  (size K per class) and a strictly disjoint held-out query set Q_u.
- Zero-shot global accuracy and personalised accuracies are evaluated on the EXACT SAME Q_u.
- Reports per-subject deltas, mean +/- SD, 95% bootstrap CIs, paired t-test & Wilcoxon p-values,
  local adaptation latency (ms), memory delta (KB), and bytes transmitted externally (always 0).
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import stats
from sklearn.metrics import accuracy_score, f1_score

from data_loader import ACTIVITY_LABELS, load_uci_har_subject_disjoint
from models import EdgeHARNet


def load_edge_checkpoint(ckpt_path: Path) -> EdgeHARNet:
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = EdgeHARNet(channels=ckpt["channels"])
    model.load_state_dict(ckpt["state_dict"])
    return model.eval()


def extract_all_embeddings_and_logits(
    model: EdgeHARNet, X: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    feats_list, logits_list = [], []
    with torch.no_grad():
        for i in range(0, len(X), 256):
            xb = torch.from_numpy(X[i : i + 256])
            f = model.extract_features(xb)
            lg = model.classifier(f)
            feats_list.append(f.numpy())
            logits_list.append(lg.numpy())
    return np.concatenate(feats_list, axis=0), np.concatenate(logits_list, axis=0)


def prototype_calibrate_predict(
    support_feats: np.ndarray,
    support_y: np.ndarray,
    query_feats: np.ndarray,
    query_global_logits: np.ndarray,
    num_classes: int = 6,
    alpha: float = 0.45,
    temperature: float = 8.0,
) -> tuple[np.ndarray, float]:
    """Zero-backprop on-device cosine prototype calibration blended with global logits."""
    t0 = time.perf_counter()
    # L2-normalise embeddings
    s_norm = support_feats / (np.linalg.norm(support_feats, axis=1, keepdims=True) + 1e-8)
    q_norm = query_feats / (np.linalg.norm(query_feats, axis=1, keepdims=True) + 1e-8)

    prototypes = np.zeros((num_classes, support_feats.shape[1]), dtype=np.float32)
    present = np.zeros(num_classes, dtype=bool)
    for c in range(num_classes):
        mask = support_y == c
        if np.any(mask):
            p = s_norm[mask].mean(axis=0)
            prototypes[c] = p / (np.linalg.norm(p) + 1e-8)
            present[c] = True

    adapt_ms = (time.perf_counter() - t0) * 1000.0

    # Softmax probabilities from global head vs local cosine prototypes
    g_shift = query_global_logits - query_global_logits.max(axis=1, keepdims=True)
    g_prob = np.exp(g_shift)
    g_prob /= g_prob.sum(axis=1, keepdims=True)

    cos_sim = (q_norm @ prototypes.T) * temperature
    cos_sim[:, ~present] = -1e9
    c_shift = cos_sim - cos_sim.max(axis=1, keepdims=True)
    p_prob = np.exp(c_shift)
    p_prob /= p_prob.sum(axis=1, keepdims=True)

    blended = (1.0 - alpha) * g_prob + alpha * p_prob
    return blended.argmax(axis=1), round(adapt_ms, 3)


def head_finetune_predict(
    base_classifier: nn.Linear,
    support_feats: np.ndarray,
    support_y: np.ndarray,
    query_feats: np.ndarray,
    steps: int = 40,
    lr: float = 0.05,
    anchor_lambda: float = 0.02,
) -> tuple[np.ndarray, float, float]:
    """On-device frozen-backbone linear head fine-tuning with L2 anchoring to global weights."""
    t0 = time.perf_counter()
    head = copy.deepcopy(base_classifier).cpu()
    w0 = base_classifier.weight.detach().clone()
    b0 = base_classifier.bias.detach().clone()

    X_s = torch.from_numpy(support_feats.astype(np.float32))
    y_s = torch.from_numpy(support_y.astype(np.int64))
    opt = torch.optim.SGD(head.parameters(), lr=lr, momentum=0.9)
    crit = nn.CrossEntropyLoss()

    head.train()
    for _ in range(steps):
        opt.zero_grad()
        logits = head(X_s)
        anchor_pen = anchor_lambda * (F.mse_loss(head.weight, w0, reduction="sum") + F.mse_loss(head.bias, b0, reduction="sum"))
        loss = crit(logits, y_s) + anchor_pen
        loss.backward()
        opt.step()

    adapt_ms = (time.perf_counter() - t0) * 1000.0
    head_kb = sum(p.numel() * 4 for p in head.parameters()) / 1024.0

    head.eval()
    with torch.no_grad():
        preds = head(torch.from_numpy(query_feats.astype(np.float32))).argmax(dim=1).numpy()
    return preds, round(adapt_ms, 3), round(head_kb, 2)


def bootstrap_ci(diffs: np.ndarray, n_boot: int = 2000, seed: int = 42) -> list[float]:
    rng = np.random.default_rng(seed)
    means = [float(rng.choice(diffs, size=len(diffs), replace=True).mean()) for _ in range(n_boot)]
    lo, hi = np.percentile(means, [2.5, 97.5])
    return [round(float(lo), 4), round(float(hi), 4)]


def paired_stats(before: list[float], after: list[float]) -> dict:
    b = np.array(before, dtype=np.float64)
    a = np.array(after, dtype=np.float64)
    diffs = a - b
    t_stat, t_p = stats.ttest_rel(a, b)
    try:
        if np.allclose(diffs, 0.0):
            w_stat, w_p = 0.0, 1.0
        else:
            w_res = stats.wilcoxon(a, b, zero_method="wilcox")
            w_stat, w_p = float(w_res.statistic), float(w_res.pvalue)
    except Exception:
        w_stat, w_p = float("nan"), float("nan")
    return {
        "mean_before": round(float(b.mean()), 4),
        "std_before": round(float(b.std(ddof=1)), 4) if len(b) > 1 else 0.0,
        "mean_after": round(float(a.mean()), 4),
        "std_after": round(float(a.std(ddof=1)), 4) if len(a) > 1 else 0.0,
        "mean_delta": round(float(diffs.mean()), 4),
        "delta_95_ci": bootstrap_ci(diffs),
        "subjects_improved": int(np.sum(diffs > 0)),
        "subjects_unchanged": int(np.sum(np.isclose(diffs, 0.0))),
        "subjects_decreased": int(np.sum(diffs < 0)),
        "paired_t_stat": round(float(t_stat), 4) if np.isfinite(t_stat) else None,
        "paired_t_pvalue": round(float(t_p), 5) if np.isfinite(t_p) else None,
        "wilcoxon_stat": round(float(w_stat), 4) if np.isfinite(w_stat) else None,
        "wilcoxon_pvalue": round(float(w_p), 5) if np.isfinite(w_p) else None,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate privacy-preserving on-device personalisation on UCI HAR.")
    parser.add_argument("--checkpoint", default="artifacts/edge_har_s50.pt", help="Trained/pruned EdgeHARNet checkpoint.")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--results-dir", default="../04-evaluation/raw")
    parser.add_argument("--k-shots", type=int, nargs="+", default=[5, 10, 20])
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    ckpt_path = Path(args.checkpoint).resolve()
    if not ckpt_path.exists():
        # Fall back to unpruned checkpoint if s50 not present
        fallback = ckpt_path.parent / "edge_har_s00.pt"
        if fallback.exists():
            ckpt_path = fallback
        else:
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_path}")

    ds = load_uci_har_subject_disjoint(Path(args.data_dir).resolve(), seed=args.seed)
    model = load_edge_checkpoint(ckpt_path)
    all_feats, all_logits = extract_all_embeddings_and_logits(model, ds.X_test)
    subjects = sorted(np.unique(ds.subj_test).tolist())

    k_reports = {}
    for k in args.k_shots:
        rng = np.random.default_rng(args.seed + k)
        per_subject = []
        glob_accs, proto_accs, head_accs = [], [], []
        glob_f1s, proto_f1s, head_f1s = [], [], []
        proto_times, head_times = [], []
        head_kb_val = 0.0

        for sid in subjects:
            idx_u = np.where(ds.subj_test == sid)[0]
            y_u = ds.y_test[idx_u]

            sup_idx, qry_idx = [], []
            for c in range(len(ACTIVITY_LABELS)):
                c_idx = idx_u[y_u == c]
                perm = rng.permutation(c_idx)
                take = min(k, max(1, len(perm) // 2))
                sup_idx.extend(perm[:take].tolist())
                qry_idx.extend(perm[take:].tolist())

            sup_idx_arr = np.array(sup_idx, dtype=np.int64)
            qry_idx_arr = np.array(qry_idx, dtype=np.int64)

            y_sup = ds.y_test[sup_idx_arr]
            y_qry = ds.y_test[qry_idx_arr]
            f_sup = all_feats[sup_idx_arr]
            f_qry = all_feats[qry_idx_arr]
            lg_qry = all_logits[qry_idx_arr]

            pred_glob = lg_qry.argmax(axis=1)
            pred_proto, p_ms = prototype_calibrate_predict(f_sup, y_sup, f_qry, lg_qry)
            pred_head, h_ms, head_kb_val = head_finetune_predict(model.classifier, f_sup, y_sup, f_qry)

            g_acc = float(accuracy_score(y_qry, pred_glob))
            p_acc = float(accuracy_score(y_qry, pred_proto))
            h_acc = float(accuracy_score(y_qry, pred_head))
            g_f1 = float(f1_score(y_qry, pred_glob, average="macro", zero_division=0))
            p_f1 = float(f1_score(y_qry, pred_proto, average="macro", zero_division=0))
            h_f1 = float(f1_score(y_qry, pred_head, average="macro", zero_division=0))

            glob_accs.append(g_acc); proto_accs.append(p_acc); head_accs.append(h_acc)
            glob_f1s.append(g_f1); proto_f1s.append(p_f1); head_f1s.append(h_f1)
            proto_times.append(p_ms); head_times.append(h_ms)

            per_subject.append(
                {
                    "subject_id": int(sid),
                    "support_windows": int(len(sup_idx_arr)),
                    "query_windows": int(len(qry_idx_arr)),
                    "global_acc": round(g_acc, 4),
                    "prototype_acc": round(p_acc, 4),
                    "head_adapt_acc": round(h_acc, 4),
                    "global_macro_f1": round(g_f1, 4),
                    "prototype_macro_f1": round(p_f1, 4),
                    "head_adapt_macro_f1": round(h_f1, 4),
                    "prototype_adapt_ms": p_ms,
                    "head_adapt_ms": h_ms,
                }
            )

        k_reports[f"K={k}"] = {
            "k_per_class": k,
            "num_unseen_subjects": len(subjects),
            "external_bytes_transmitted": 0,
            "personalisation_state_kb": head_kb_val,
            "mean_prototype_adapt_ms": round(float(np.mean(proto_times)), 3),
            "mean_head_adapt_ms": round(float(np.mean(head_times)), 3),
            "prototype_vs_global_accuracy": paired_stats(glob_accs, proto_accs),
            "prototype_vs_global_macro_f1": paired_stats(glob_f1s, proto_f1s),
            "head_adapt_vs_global_accuracy": paired_stats(glob_accs, head_accs),
            "head_adapt_vs_global_macro_f1": paired_stats(glob_f1s, head_f1s),
            "per_subject": per_subject,
        }
        pa = k_reports[f"K={k}"]["prototype_vs_global_accuracy"]
        ha = k_reports[f"K={k}"]["head_adapt_vs_global_accuracy"]
        print(
            f"[K={k:2d}] Global={pa['mean_before']:.4f} | "
            f"Prototype={pa['mean_after']:.4f} (delta={pa['mean_delta']:+.4f}, p={pa['paired_t_pvalue']}) | "
            f"HeadAdapt={ha['mean_after']:.4f} (delta={ha['mean_delta']:+.4f}, p={ha['paired_t_pvalue']})"
        )

    out_dir = Path(args.results_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "personalisation_results.json"
    out_path.write_text(
        json.dumps(
            {
                "checkpoint": str(ckpt_path),
                "channels": list(model.channels),
                "seed": args.seed,
                "privacy_guarantee_scope": "All adaptation executes strictly in local device RAM; 0 bytes of raw sensor data or gradients leave the device.",
                "experiments": k_reports,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\n[DONE] Saved personalisation report to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
