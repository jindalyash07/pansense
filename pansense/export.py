"""Export the perception stack to ONNX and benchmark latency on this machine.

Components:
  student_seg.onnx      YOLO-seg student (ingredient masks)
  dino_probe.onnx       DINOv2-S + linear probe -> patch tokens + patch-level progress map
  dino_probe_int8.onnx  dynamic INT8 quantised version for CPU-only targets
  temporal.onnx         GRU temporal head over the last K pooled features

Benchmarks PyTorch (GPU fp32/fp16) and ONNX Runtime (CPU, CUDA), plus INT8 fidelity.

Usage:  python -m pansense.export
"""
from __future__ import annotations

import argparse
import os
import shutil
import time

import numpy as np
import torch

from pansense.backbone import DinoBackbone, default_student_weights
from pansense.common import get_device, load_config, save_json


class DinoProbe(torch.nn.Module):
    def __init__(self, backbone: DinoBackbone, w: np.ndarray, b: float):
        super().__init__()
        self.backbone = backbone
        self.register_buffer("w", torch.from_numpy(w).float())
        self.register_buffer("b", torch.tensor(float(b)))

    def forward(self, x):
        _, patches = self.backbone(x)                      # (B, g, g, D)
        prog = (patches @ self.w + self.b).clamp(0, 1)     # (B, g, g)
        return patches, prog


def bench(fn, runs=50, warmup=10, sync=None):
    for _ in range(warmup):
        fn()
    ts = []
    for _ in range(runs):
        if sync:
            sync()
        t0 = time.perf_counter()
        fn()
        if sync:
            sync()
        ts.append((time.perf_counter() - t0) * 1000)
    ts = np.array(ts)
    return {"p50_ms": float(np.percentile(ts, 50)), "p95_ms": float(np.percentile(ts, 95)),
            "fps": float(1000 / np.percentile(ts, 50))}


def ort_session(path, provider):
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if provider not in ort.get_available_providers():
        return None
    sess = ort.InferenceSession(str(path), so, providers=[provider])
    # ORT silently falls back to CPU if the CUDA libraries fail to load; don't mislabel that as GPU.
    if provider not in sess.get_providers():
        print(f"  {provider} unavailable at runtime; skipping that benchmark")
        return None
    return sess


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    device = get_device(cfg["device"])
    out = cfg["runs_dir"] / "export"
    out.mkdir(parents=True, exist_ok=True)
    size = cfg["features"]["img_size"]
    res = {"device": device, "cpu_threads": os.cpu_count(),
           "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}

    # ---------------- DINOv2 + probe
    probe_path = cfg["runs_dir"] / "progress" / "linear_food.npz"
    if not probe_path.exists():
        raise SystemExit("Train progress models first: python -m pansense.video.progress")
    pz = np.load(probe_path)
    backbone = DinoBackbone(cfg["features"]["backbone"]).eval()
    dp = DinoProbe(backbone, pz["w"], float(pz["b"])).eval()
    x = torch.randn(1, 3, size, size)
    onnx_path = out / "dino_probe.onnx"
    try:
        torch.onnx.export(dp, (x,), str(onnx_path), input_names=["image"],
                          output_names=["patch_tokens", "patch_progress"], opset_version=17,
                          dynamo=False)
    except TypeError:  # older torch without the dynamo kwarg
        torch.onnx.export(dp, (x,), str(onnx_path), input_names=["image"],
                          output_names=["patch_tokens", "patch_progress"], opset_version=17)
    res["dino_probe_onnx_mb"] = onnx_path.stat().st_size / 1e6

    with torch.no_grad():
        ref = dp(x)[1].numpy()
        res["dino_probe_torch_cpu_fp32"] = bench(lambda: dp(x))
        if device == "cuda":
            dpc, xc = dp.to("cuda"), x.to("cuda")
            res["dino_probe_torch_gpu_fp32"] = bench(lambda: dpc(xc), sync=torch.cuda.synchronize)
            with torch.autocast("cuda", dtype=torch.float16):
                res["dino_probe_torch_gpu_fp16"] = bench(lambda: dpc(xc), sync=torch.cuda.synchronize)
            dp.to("cpu")

    xn = x.numpy()
    for prov, tag in (("CPUExecutionProvider", "cpu"), ("CUDAExecutionProvider", "cuda")):
        s = ort_session(onnx_path, prov)
        if s is not None:
            got = s.run(["patch_progress"], {"image": xn})[0]
            res[f"dino_probe_ort_{tag}"] = bench(lambda: s.run(None, {"image": xn}))
            res[f"dino_probe_ort_{tag}"]["max_abs_diff_vs_torch"] = float(np.abs(got - ref).max())

    try:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        q_path = out / "dino_probe_int8.onnx"
        quantize_dynamic(str(onnx_path), str(q_path), weight_type=QuantType.QInt8)
        s = ort_session(q_path, "CPUExecutionProvider")
        got = s.run(["patch_progress"], {"image": xn})[0]
        res["dino_probe_ort_cpu_int8"] = bench(lambda: s.run(None, {"image": xn}))
        res["dino_probe_ort_cpu_int8"]["mean_abs_diff_vs_fp32"] = float(np.abs(got - ref).mean())
        res["dino_probe_int8_onnx_mb"] = q_path.stat().st_size / 1e6
    except Exception as e:  # quantisation is a nice-to-have
        res["int8_error"] = repr(e)

    # ---------------- temporal head
    tpath = cfg["runs_dir"] / "progress" / "temporal_food.pt"
    if tpath.exists():
        from pansense.video.progress import build_temporal

        ck = torch.load(tpath, map_location="cpu")
        th = build_temporal(ck["dim"]).eval()
        th.load_state_dict(ck["state_dict"])
        xt = torch.randn(1, ck["window"], ck["dim"])
        torch.onnx.export(th, (xt,), str(out / "temporal.onnx"), input_names=["feats"],
                          output_names=["progress"], opset_version=17)
        s = ort_session(out / "temporal.onnx", "CPUExecutionProvider")
        res["temporal_ort_cpu"] = bench(lambda: s.run(None, {"feats": xt.numpy()}))

    # ---------------- fusion head (vision + clock), runs on CPU
    fpath = cfg["runs_dir"] / "progress" / "fusion.joblib"
    if fpath.exists():
        import joblib

        from pansense.video.progress import change_features

        fusion = joblib.load(fpath)
        d = fusion.pca.n_features_in_ - 1
        f, b0 = np.random.randn(d).astype(np.float32), np.random.randn(d).astype(np.float32)
        res["fusion_cpu"] = bench(lambda: fusion.predict_raw(change_features(f, b0), 30.0))

    # ---------------- student segmenter
    w = default_student_weights(cfg)
    if w is not None:
        from ultralytics import YOLO

        imgsz = cfg["seg"]["student"]["imgsz"]
        model = YOLO(str(w))
        img = (np.random.rand(imgsz, imgsz, 3) * 255).astype(np.uint8)
        dev = 0 if device == "cuda" else "cpu"
        res["student_torch"] = bench(lambda: model.predict(img, imgsz=imgsz, device=dev, verbose=False))
        exported = model.export(format="onnx", imgsz=imgsz, simplify=True)
        shutil.copy2(exported, out / "student_seg.onnx")
        res["student_onnx_mb"] = (out / "student_seg.onnx").stat().st_size / 1e6
        om = YOLO(str(out / "student_seg.onnx"), task="segment")
        res["student_ort_cpu"] = bench(lambda: om.predict(img, imgsz=imgsz, device="cpu", verbose=False), runs=30)

    # ---------------- end-to-end estimate (one decision per frame)
    def p50(k):
        return res.get(k, {}).get("p50_ms")

    gpu_path = [p50("student_torch"), p50("dino_probe_torch_gpu_fp16"), p50("fusion_cpu")]
    cpu_path = [p50("student_ort_cpu"), p50("dino_probe_ort_cpu_int8"), p50("fusion_cpu")]
    for name, parts in (("pipeline_gpu_ms", gpu_path), ("pipeline_cpu_int8_ms", cpu_path)):
        if all(v is not None for v in parts):
            res[name] = float(sum(parts))
    save_json(res, cfg["results_dir"] / "latency.json")
    for k, v in res.items():
        print(f"{k}: {v}")


if __name__ == "__main__":
    main()
