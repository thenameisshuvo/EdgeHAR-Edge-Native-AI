#!/usr/bin/env python3
"""Controlled Edge CPU vs. Cloud HTTP vs. Hybrid Offload benchmark suite.

Measures on real CPU hardware (single-window real-time inference):
1. All exported ONNX Runtime variants (FP32, Dynamic INT8, Static INT8) across pruning levels
2. All exported TFLite variants (FP32, FP16, Full-Integer INT8) if TensorFlow/LiteRT is installed
3. PyTorch FP32 CPU comparator
4. Local HTTP Cloud-Inference Server across calibrated RTT profiles:
   - Local Wi-Fi (~15 ms RTT)
   - 4G / LTE (~65 ms RTT)
   - Congested Mobile (~150 ms RTT)
   - Network Outage / Offline Mode (0% Cloud availability vs 100% Edge availability)
5. Hybrid Confidence-Threshold Offload comparator (local INT8 edge + cloud fallback if confidence < 0.70)

Logs p50/p95/p99 latency (ms), mean +/- SD, throughput (win/s), peak RSS memory (MB),
CPU utilisation (%), model size (KB), and exact bytes transmitted over network.
"""

from __future__ import annotations

import argparse
import http.server
import json
import platform
import socketserver
import threading
import time
import urllib.request
from pathlib import Path

import numpy as np
import psutil
import torch

from data_loader import load_uci_har_subject_disjoint
from models import EdgeHARNet


def summarise_latencies(lat_ms: list[float]) -> dict:
    arr = np.array(lat_ms, dtype=np.float64)
    mean_ms = float(arr.mean())
    return {
        "trials": int(len(arr)),
        "mean_ms": round(mean_ms, 4),
        "std_ms": round(float(arr.std(ddof=1)), 4) if len(arr) > 1 else 0.0,
        "p50_ms": round(float(np.percentile(arr, 50)), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
        "p99_ms": round(float(np.percentile(arr, 99)), 4),
        "min_ms": round(float(arr.min()), 4),
        "max_ms": round(float(arr.max()), 4),
        "throughput_win_per_sec": round(1000.0 / max(1e-6, mean_ms), 1),
    }


def benchmark_onnx_file(onnx_path: Path, X_samples: np.ndarray, warmup: int, runs: int) -> dict:
    import onnxruntime as ort

    proc = psutil.Process()
    rss_before = proc.memory_info().rss / (1024 * 1024)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1  # Simulate constrained single-core edge execution consistently
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name

    for i in range(warmup):
        sess.run(None, {in_name: X_samples[i % len(X_samples) : (i % len(X_samples)) + 1]})

    proc.cpu_percent(interval=None)
    lat_ms: list[float] = []
    for i in range(runs):
        x1 = X_samples[i % len(X_samples) : (i % len(X_samples)) + 1]
        t0 = time.perf_counter()
        sess.run(None, {in_name: x1})
        lat_ms.append((time.perf_counter() - t0) * 1000.0)
    cpu_pct = proc.cpu_percent(interval=None)
    rss_after = proc.memory_info().rss / (1024 * 1024)

    return {
        "runtime": "ONNX Runtime CPU (1-thread)",
        "file": onnx_path.name,
        "size_kb": round(onnx_path.stat().st_size / 1024.0, 2),
        "external_bytes_per_inference": 0,
        "rss_mb_after": round(rss_after, 2),
        "rss_delta_mb": round(max(0.0, rss_after - rss_before), 2),
        "cpu_percent_sampled": round(cpu_pct, 1),
        **summarise_latencies(lat_ms),
    }


def benchmark_tflite_file(tflite_path: Path, X_samples_cl: np.ndarray, warmup: int, runs: int) -> dict:
    import tensorflow as tf

    proc = psutil.Process()
    rss_before = proc.memory_info().rss / (1024 * 1024)
    interp = tf.lite.Interpreter(model_path=str(tflite_path), num_threads=1)
    interp.allocate_tensors()
    in_det = interp.get_input_details()[0]
    out_det = interp.get_output_details()[0]
    is_int8 = in_det["dtype"] == np.int8
    scale, zp = in_det["quantization"] if is_int8 else (1.0, 0)

    def prep(x1: np.ndarray) -> np.ndarray:
        if is_int8:
            return np.round(x1 / scale + zp).clip(-128, 127).astype(np.int8)
        return x1.astype(np.float32)

    for i in range(warmup):
        interp.set_tensor(in_det["index"], prep(X_samples_cl[i % len(X_samples_cl) : (i % len(X_samples_cl)) + 1]))
        interp.invoke()

    proc.cpu_percent(interval=None)
    lat_ms: list[float] = []
    for i in range(runs):
        x1 = prep(X_samples_cl[i % len(X_samples_cl) : (i % len(X_samples_cl)) + 1])
        t0 = time.perf_counter()
        interp.set_tensor(in_det["index"], x1)
        interp.invoke()
        _ = interp.get_tensor(out_det["index"])
        lat_ms.append((time.perf_counter() - t0) * 1000.0)
    cpu_pct = proc.cpu_percent(interval=None)
    rss_after = proc.memory_info().rss / (1024 * 1024)

    return {
        "runtime": "TFLite CPU (1-thread)",
        "file": tflite_path.name,
        "size_kb": round(tflite_path.stat().st_size / 1024.0, 2),
        "external_bytes_per_inference": 0,
        "rss_mb_after": round(rss_after, 2),
        "rss_delta_mb": round(max(0.0, rss_after - rss_before), 2),
        "cpu_percent_sampled": round(cpu_pct, 1),
        **summarise_latencies(lat_ms),
    }


def benchmark_pytorch_cpu(ckpt_path: Path, X_samples: np.ndarray, warmup: int, runs: int) -> dict:
    torch.set_num_threads(1)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = EdgeHARNet(channels=ckpt["channels"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    with torch.no_grad():
        for i in range(warmup):
            model(torch.from_numpy(X_samples[i % len(X_samples) : (i % len(X_samples)) + 1]))
        lat_ms = []
        for i in range(runs):
            x1 = torch.from_numpy(X_samples[i % len(X_samples) : (i % len(X_samples)) + 1])
            t0 = time.perf_counter()
            model(x1)
            lat_ms.append((time.perf_counter() - t0) * 1000.0)

    return {
        "runtime": "PyTorch FP32 CPU (1-thread)",
        "file": ckpt_path.name,
        "size_kb": round(ckpt_path.stat().st_size / 1024.0, 2),
        "external_bytes_per_inference": 0,
        **summarise_latencies(lat_ms),
    }


def benchmark_cloud_and_hybrid(
    edge_onnx: Path,
    cloud_onnx: Path,
    X_samples: np.ndarray,
    runs_cloud: int = 80,
) -> dict:
    """Run real local HTTP Cloud inference server with controlled RTT profiles + Hybrid confidence offload."""
    import onnxruntime as ort

    edge_opts = ort.SessionOptions()
    edge_opts.intra_op_num_threads = 1
    edge_sess = ort.InferenceSession(str(edge_onnx), sess_options=edge_opts, providers=["CPUExecutionProvider"])
    cloud_sess = ort.InferenceSession(str(cloud_onnx), providers=["CPUExecutionProvider"])
    in_name = cloud_sess.get_inputs()[0].name

    current_rtt_sec = {"val": 0.0}

    class CloudHandler(http.server.BaseHTTPRequestHandler):
        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            if current_rtt_sec["val"] > 0:
                time.sleep(current_rtt_sec["val"])
            payload = json.loads(raw.decode("utf-8"))
            arr = np.array(payload["window"], dtype=np.float32).reshape(1, 9, 128)
            logits = cloud_sess.run(None, {in_name: arr})[0][0]
            resp = json.dumps({"pred": int(np.argmax(logits))}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp)))
            self.end_headers()
            self.wfile.write(resp)

        def log_message(self, format, *args):
            return

    server = socketserver.TCPServer(("127.0.0.1", 0), CloudHandler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    url = f"http://127.0.0.1:{port}/infer"
    profiles = [
        ("cloud_lan_wifi_15ms", 0.015),
        ("cloud_4g_lte_65ms", 0.065),
        ("cloud_congested_150ms", 0.150),
    ]

    cloud_results = {}
    sample_payload_bytes = 0
    try:
        for name, rtt_s in profiles:
            current_rtt_sec["val"] = rtt_s
            lats = []
            for i in range(runs_cloud):
                x1 = X_samples[i % len(X_samples)]
                body = json.dumps({"window": np.round(x1, 4).tolist()}).encode("utf-8")
                sample_payload_bytes = len(body)
                req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
                t0 = time.perf_counter()
                with urllib.request.urlopen(req, timeout=5) as r:
                    _ = r.read()
                lats.append((time.perf_counter() - t0) * 1000.0)
            cloud_results[name] = {
                "simulated_network_rtt_ms": rtt_s * 1000.0,
                "external_bytes_per_inference": sample_payload_bytes,
                "availability_online_pct": 100.0,
                "availability_offline_pct": 0.0,
                **summarise_latencies(lats),
            }

        # Hybrid confidence-threshold offload (4G 65ms profile; offload if edge max softmax < 0.70)
        current_rtt_sec["val"] = 0.065
        hybrid_lats = []
        offloaded = 0
        total_bytes = 0
        for i in range(runs_cloud):
            x1 = X_samples[i % len(X_samples) : (i % len(X_samples)) + 1]
            t0 = time.perf_counter()
            lg = edge_sess.run(None, {in_name: x1})[0][0]
            s = lg - lg.max()
            conf = float(np.exp(s).max() / np.exp(s).sum())
            if conf < 0.70:
                offloaded += 1
                body = json.dumps({"window": np.round(x1[0], 4).tolist()}).encode("utf-8")
                total_bytes += len(body)
                req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"}, method="POST")
                with urllib.request.urlopen(req, timeout=5) as r:
                    _ = r.read()
            hybrid_lats.append((time.perf_counter() - t0) * 1000.0)

        cloud_results["hybrid_conf070_4g_65ms"] = {
            "confidence_threshold": 0.70,
            "offload_rate_pct": round(100.0 * offloaded / runs_cloud, 1),
            "mean_external_bytes_per_inference": round(total_bytes / runs_cloud, 1),
            "availability_offline_pct": 100.0,  # Degrades gracefully to local edge when offline
            **summarise_latencies(hybrid_lats),
        }
    finally:
        server.shutdown()
        server.server_close()

    return cloud_results


def main() -> int:
    parser = argparse.ArgumentParser(description="Benchmark Edge CPU vs Cloud HTTP vs Hybrid inference.")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--artifacts-dir", default="artifacts")
    parser.add_argument("--results-dir", default="../04-evaluation/raw")
    parser.add_argument("--warmup", type=int, default=50)
    parser.add_argument("--runs", type=int, default=500)
    parser.add_argument("--cloud-runs", type=int, default=80)
    args = parser.parse_args()

    artifacts_dir = Path(args.artifacts_dir).resolve()
    results_dir = Path(args.results_dir).resolve()
    results_dir.mkdir(parents=True, exist_ok=True)

    ds = load_uci_har_subject_disjoint(Path(args.data_dir).resolve(), seed=42)
    X_sub = ds.X_test[:200].astype(np.float32)
    X_sub_cl = np.transpose(X_sub, (0, 2, 1)).astype(np.float32)

    edge_benchmarks = []
    # 1. PyTorch FP32 baselines
    for ckpt in sorted(artifacts_dir.glob("edge_har_s*.pt")):
        res = benchmark_pytorch_cpu(ckpt, X_sub, args.warmup, args.runs)
        edge_benchmarks.append(res)
        print(f"[PyTorch] {ckpt.name}: p50={res['p50_ms']}ms | p95={res['p95_ms']}ms | size={res['size_kb']}KB")

    # 2. ONNX Runtime CPU variants
    for onnx_f in sorted((artifacts_dir / "onnx").glob("*.onnx")):
        res = benchmark_onnx_file(onnx_f, X_sub, args.warmup, args.runs)
        edge_benchmarks.append(res)
        print(f"[ONNX]    {onnx_f.name}: p50={res['p50_ms']}ms | p95={res['p95_ms']}ms | size={res['size_kb']}KB")

    # 3. TFLite CPU variants (if TF installed)
    tflite_dir = artifacts_dir / "tflite"
    if tflite_dir.is_dir():
        try:
            import tensorflow  # noqa: F401
            for tf_f in sorted(tflite_dir.glob("*.tflite")):
                res = benchmark_tflite_file(tf_f, X_sub_cl, args.warmup, args.runs)
                edge_benchmarks.append(res)
                print(f"[TFLite]  {tf_f.name}: p50={res['p50_ms']}ms | p95={res['p95_ms']}ms | size={res['size_kb']}KB")
        except ImportError:
            print("[TFLite] Skipped locally (tensorflow not installed in this environment).")

    # 4. Cloud & Hybrid HTTP comparator
    edge_pick = artifacts_dir / "onnx" / "edge_har_s50_dynamic_int8.onnx"
    if not edge_pick.exists():
        edge_pick = artifacts_dir / "onnx" / "edge_har_s00_dynamic_int8.onnx"
    cloud_pick = artifacts_dir / "onnx" / "baseline_cnn_fp32.onnx"
    if not cloud_pick.exists():
        cloud_pick = artifacts_dir / "onnx" / "edge_har_s00_fp32.onnx"

    cloud_hybrid = benchmark_cloud_and_hybrid(edge_pick, cloud_pick, X_sub, runs_cloud=args.cloud_runs)
    for k, v in cloud_hybrid.items():
        print(f"[{k}] p50={v['p50_ms']}ms | p95={v['p95_ms']}ms")

    report = {
        "hardware_environment": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "cpu_count_logical": psutil.cpu_count(logical=True),
            "ram_total_gb": round(psutil.virtual_memory().total / (1024**3), 2),
            "python": platform.python_version(),
        },
        "edge_benchmarks": edge_benchmarks,
        "cloud_and_hybrid_benchmarks": cloud_hybrid,
    }
    out_path = results_dir / "edge_vs_cloud_benchmark.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"\n[DONE] Saved Edge vs Cloud benchmark report to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
