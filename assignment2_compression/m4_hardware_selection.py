"""Assignment 2, Task 3 (Member 4): edge hardware selection for the final compressed model.

Final model (Member 3): Hybrid_w32_INT8 = distilled student (width 32, 64x64 input) + INT8.
The INT8 model in compressed_models/ is only SIMULATED (fake quantization), so this script

  1. converts the distilled student to a REAL INT8 model (PyTorch static post-training
     quantization with the QNNPACK backend, the INT8 backend PyTorch uses on ARM CPUs such as
     the Raspberry Pi 5's Cortex-A76) and measures its accuracy on the official 4,050 test images,
  2. measures storage (real serialized file size), runtime memory (weights, activations,
     input, runtime process memory), compute (MACs/operations per image) and latency,
  3. checks every requirement against the three candidate devices of the assignment sheet,
  4. estimates the latency on the target device in two independent ways.

Run from assignment2_compression/:
    python m4_hardware_selection.py
Outputs: m4_hw_results/ (json, csv, figures).
"""

from __future__ import annotations

import copy
import io
import json
import os
import platform
import random
import subprocess
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from m3_load_models import (DATA_ROOT, MODELS_DIR, get_test_loader,
                            load_baseline, load_compressed_model)

BASE = Path(__file__).parent
OUT = BASE / "m4_hw_results"
SEED = 42
FINAL_FP32 = "Distilled_w32_60ep"   # the network inside Hybrid_w32_INT8
CALIBRATION_IMAGES = 128            # same as Member 1's simulated INT8 model
FPS_REQUIRED = 20
LATENCY_MAX_MS = 1000 / FPS_REQUIRED

# Hardware table of the assignment sheet (design values; 1 MAC = 2 operations)
DEVICES = {
    "MAX78000FTHR": dict(cls="TinyML MCU + CNN accelerator", weight_mem_kb=442, ram_kb=128,
                         storage_kb=512, gops=2, fp32=False, fp16=False, int8=False,
                         note_precision="FP32 / FP16 / INT8 not supported on the CNN accelerator (sheet)"),
    "Raspberry Pi 5 (8 GB)": dict(cls="Edge CPU", weight_mem_kb=8 * 1024 ** 2, ram_kb=8 * 1024 ** 2,
                                  storage_kb=float("inf"), gops=20, fp32=True, fp16="runtime",
                                  int8="runtime",
                                  note_precision="FP32 native; INT8 via runtime (e.g. PyTorch QNNPACK, ONNX Runtime, TFLite/XNNPACK)"),
    "Jetson Orin Nano Super": dict(cls="Edge AI GPU", weight_mem_kb=8 * 1024 ** 2, ram_kb=8 * 1024 ** 2,
                                   storage_kb=float("inf"), gops=2000, fp32=True, fp16=True, int8=True,
                                   note_precision="FP32, FP16 and INT8 hardware accelerated (TensorRT)"),
}


# --------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------
def calibration_loader(checkpoint, n=CALIBRATION_IMAGES, size=64):
    """128 random TRAIN images with the evaluation transform (no test leakage)."""
    norm = checkpoint["dataset"]["normalization"]
    tf = transforms.Compose([transforms.Resize((size, size)), transforms.ToTensor(),
                             transforms.Normalize(norm["mean"], norm["std"])])
    ds = datasets.EuroSAT(root=DATA_ROOT, download=False, transform=tf)
    idx = random.Random(SEED).sample(checkpoint["split"]["train_indices"], n)
    return DataLoader(Subset(ds, idx), batch_size=32, shuffle=False)


@torch.no_grad()
def accuracy(model, loader):
    correct = total = 0
    preds = []
    for x, y in loader:
        p = model(x).argmax(1)
        preds.append(p)
        correct += (p == y).sum().item()
        total += len(y)
    return 100 * correct / total, torch.cat(preds)


# --------------------------------------------------------------------------------------
# Real INT8 conversion (static PTQ, QNNPACK = ARM backend)
# --------------------------------------------------------------------------------------
def to_real_int8(fp32_model, calib):
    from torch.ao.quantization import get_default_qconfig_mapping
    from torch.ao.quantization.quantize_fx import convert_fx, prepare_fx

    torch.backends.quantized.engine = "qnnpack"
    model = copy.deepcopy(fp32_model).eval()
    example = next(iter(calib))[0][:1]
    prepared = prepare_fx(model, get_default_qconfig_mapping("qnnpack"), (example,))
    with torch.no_grad():
        for x, _ in calib:
            prepared(x)
    return convert_fx(prepared)


def serialized_kb(model, example):
    """Real deployable file size: TorchScript file in memory."""
    buf = io.BytesIO()
    torch.jit.save(torch.jit.trace(model, example), buf)
    return buf.tell() / 1024


# --------------------------------------------------------------------------------------
# Compute and activation memory (forward hooks on the FP32 model)
# --------------------------------------------------------------------------------------
def layer_profile(model, size):
    rows = []

    def hook(mod, inp, out):
        x = inp[0]
        if isinstance(mod, nn.Conv2d):
            macs = out.numel() * (mod.in_channels // mod.groups) * mod.kernel_size[0] * mod.kernel_size[1]
        elif isinstance(mod, nn.Linear):
            macs = mod.in_features * mod.out_features
        else:
            macs = 0
        rows.append(dict(layer=names[mod], type=type(mod).__name__, in_shape=tuple(x.shape[1:]),
                         out_shape=tuple(out.shape[1:]), in_elems=x.numel(), out_elems=out.numel(),
                         params=sum(p.numel() for p in mod.parameters(recurse=False)), macs=macs))

    names, handles = {}, []
    for n, m in model.named_modules():
        if isinstance(m, (nn.Conv2d, nn.Linear, nn.MaxPool2d, nn.AdaptiveAvgPool2d)):
            names[m] = n
            handles.append(m.register_forward_hook(hook))
    with torch.no_grad():
        model(torch.zeros(1, 3, size, size))
    for h in handles:
        h.remove()
    df = pd.DataFrame(rows)

    # Peak live activations: inside a residual block the block input (identity) stays alive
    # while conv1 and conv2 run, so live = identity + conv input + conv output.
    live = []
    for r in df.itertuples():
        extra = 0
        if ".conv2" in r.layer:                 # identity still alive while conv2 runs
            block_in = df[df.layer == r.layer.replace("conv2", "conv1")].in_elems.iloc[0]
            extra = block_in
        live.append(r.in_elems + r.out_elems + extra)
    df["live_elems"] = live
    return df


# --------------------------------------------------------------------------------------
# Latency (batch size 1) and process memory
# --------------------------------------------------------------------------------------
@torch.no_grad()
def latency_ms(model, size, threads, warmup=20, runs=200):
    torch.set_num_threads(threads)
    x = torch.randn(1, 3, size, size)
    for _ in range(warmup):
        model(x)
    t = []
    for _ in range(runs):
        s = time.perf_counter()
        model(x)
        t.append((time.perf_counter() - s) * 1000)
    t = np.array(t)
    return dict(mean=float(t.mean()), median=float(np.median(t)), p95=float(np.percentile(t, 95)))


# Peak resident memory is read from /proc/self/status (VmHWM). ru_maxrss is NOT used because on
# Linux it is inherited from the parent process across exec and would report the parent's peak.
RSS_CHILD = r"""
import sys, torch
def hwm():
    for line in open("/proc/self/status"):
        if line.startswith("VmHWM"):
            return int(line.split()[1])
torch.set_num_threads(1)
base = hwm()
m = torch.jit.load(sys.argv[1]); m.eval()
x = torch.randn(1, 3, 64, 64)
with torch.no_grad():
    for _ in range(50): m(x)
peak = hwm()
print(base, peak)
"""


ORT_CHILD = r"""
import sys, numpy as np, onnxruntime as ort
def hwm():
    for line in open("/proc/self/status"):
        if line.startswith("VmHWM"):
            return int(line.split()[1])
o = ort.SessionOptions(); o.intra_op_num_threads = 1
base = hwm()
s = ort.InferenceSession(sys.argv[1], o, providers=["CPUExecutionProvider"])
x = np.random.randn(1, 3, 64, 64).astype(np.float32)
for _ in range(50): s.run(None, {s.get_inputs()[0].name: x})
peak = hwm()
print(base, peak)
"""


def ort_memory_mb(fp32_model, example):
    """Peak memory of a lean runtime (ONNX Runtime, CPU) running the FP32 student."""
    import importlib.util
    if importlib.util.find_spec("onnxruntime") is None:
        return None
    path = OUT / "final_fp32.onnx"
    torch.onnx.export(fp32_model, example, path, input_names=["x"], output_names=["y"], dynamo=False)
    out = subprocess.run([sys.executable, "-c", ORT_CHILD, str(path)], capture_output=True,
                         text=True, check=True).stdout.split()
    return int(out[0]) / 1024, int(out[1]) / 1024


def process_memory_mb(model_file):
    """Peak resident memory of a fresh Python + PyTorch process running the model (KB on Linux)."""
    out = subprocess.run([sys.executable, "-c", RSS_CHILD, str(model_file)], capture_output=True,
                         text=True, check=True).stdout.split()
    base_kb, peak_kb = int(out[0]), int(out[1])
    return base_kb / 1024, peak_kb / 1024


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------
def main():
    torch.manual_seed(SEED)
    OUT.mkdir(exist_ok=True)

    baseline, ckpt = load_baseline()
    fp32, size, _ = load_compressed_model(MODELS_DIR / FINAL_FP32)
    test = get_test_loader(ckpt, size, batch_size=128)
    example = torch.zeros(1, 3, size, size)

    # 1) accuracy: FP32 student vs. real INT8 student
    acc_fp32, pred_fp32 = accuracy(fp32, test)
    int8 = to_real_int8(fp32, calibration_loader(ckpt))
    acc_int8, pred_int8 = accuracy(int8, test)
    flips = int((pred_fp32 != pred_int8).sum())

    # 2) storage: real files
    ts_fp32, ts_int8 = OUT / "final_fp32.torchscript.pt", OUT / "final_int8_qnnpack.torchscript.pt"
    torch.jit.save(torch.jit.trace(fp32, example), ts_fp32)
    torch.jit.save(torch.jit.trace(int8, example), ts_int8)
    file_kb = {"FP32": ts_fp32.stat().st_size / 1024, "INT8": ts_int8.stat().st_size / 1024}

    # 3) compute and activations
    prof = layer_profile(fp32, size)
    prof.to_csv(OUT / "layer_profile.csv", index=False)
    params = sum(p.numel() for p in fp32.parameters())
    macs = int(prof.macs.sum())
    ops = 2 * macs
    peak_elems = int(prof.live_elems.max())
    peak_layer = prof.loc[prof.live_elems.idxmax(), "layer"]
    input_elems = 3 * size * size
    mem = {}
    for prec, b in [("FP32", 4), ("INT8", 1)]:
        mem[prec] = dict(weights_kb=params * b / 1024, peak_activations_kb=peak_elems * b / 1024,
                         input_kb=input_elems * b / 1024)
    # the input arrives as an FP32 tensor in both cases (it is quantized inside the model)
    mem["INT8"]["input_kb"] = input_elems * 4 / 1024

    # 4) latency on this host (batch 1) for calibration of the device estimate
    host = dict(cpu=platform.processor() or platform.machine(), cores=os.cpu_count(),
                torch=torch.__version__)
    lat = {}
    for threads in (1, 2):
        torch.backends.quantized.engine = "qnnpack"
        lat[threads] = dict(baseline_fp32_224=latency_ms(baseline, 224, threads),
                            final_fp32_64=latency_ms(fp32, size, threads),
                            final_int8_64=latency_ms(int8, size, threads))
    base_macs = 1_824_800_000  # Member 3 (ptflops); our hook count for the baseline differs by <0.5%

    # 5) process memory of the deployable runtime
    rss = {p: process_memory_mb(f) for p, f in [("FP32", ts_fp32), ("INT8", ts_int8)]}
    ort_rss = ort_memory_mb(fp32, example)

    # ---- device estimates --------------------------------------------------------------
    # (a) spec-based: ops / effective compute rate of the sheet
    # (b) measurement-based: the baseline's measured latency on this host gives this host's
    #     effective rate; scale our measured student latency by (host rate / device rate).
    #     This keeps all real-world overheads of a small network (per-layer cost, memory access),
    #     so it is the conservative estimate.
    t_ref = 2  # threads used for the scaling (both cores of this host)
    host_gops = 2 * base_macs / (lat[t_ref]["baseline_fp32_224"]["median"] / 1000) / 1e9

    def scaled(student_ms, baseline_ms, device_gops=20):
        host_rate = 2 * base_macs / (baseline_ms / 1000) / 1e9      # effective GOPS of the host
        return student_ms * host_rate / device_gops

    pi_est = dict(
        spec_ops_over_20gops=ops / 20e9 * 1000,
        scaled_from_host_1thread=scaled(lat[1]["final_fp32_64"]["median"], lat[1]["baseline_fp32_224"]["median"]),
        scaled_from_host_2threads=scaled(lat[2]["final_fp32_64"]["median"], lat[2]["baseline_fp32_224"]["median"]),
        # Member 3's laptop CPU (4 threads): baseline 26.15 ms, Distilled_w32_60ep 4.69 ms
        scaled_from_member3_laptop=scaled(4.69, 26.15),
    )
    pi_conservative = max(v for k, v in pi_est.items() if k.startswith("scaled"))
    rows = []
    for name, d in DEVICES.items():
        spec_ms = ops / (d["gops"] * 1e9) * 1000
        # the CPU-to-CPU scaling is only meaningful for the CPU device (Raspberry Pi 5);
        # for the MCU accelerator and the GPU only the spec-based estimate is used
        meas_ms = pi_conservative * 20 / d["gops"] if d["cls"] == "Edge CPU" else float("nan")
        w_int8_kb = file_kb["INT8"]
        rows.append({
            "device": name,
            "class": d["cls"],
            "storage_ok": w_int8_kb <= d["storage_kb"],
            "weights_fit_model_memory": w_int8_kb <= d["weight_mem_kb"],
            "weights_vs_limit": w_int8_kb / d["weight_mem_kb"],
            # MCU: no OS / PyTorch, so only activations + input must fit the SRAM;
            # Linux devices: the whole measured runtime process must fit the RAM
            "runtime_need_kb": (mem["INT8"]["peak_activations_kb"] + input_elems / 1024) if name.startswith("MAX")
            else rss["INT8"][1] * 1024,
            "runtime_ram_ok": ((mem["INT8"]["peak_activations_kb"] + input_elems / 1024) if name.startswith("MAX")
                               else rss["INT8"][1] * 1024) <= d["ram_kb"],
            "macs_per_image_M": macs / 1e6,
            "mac_budget_at_20fps_M": d["gops"] * 1e9 / 2 / FPS_REQUIRED / 1e6,
            "compute_utilisation_at_20fps": ops * FPS_REQUIRED / (d["gops"] * 1e9),
            "precision_fp32": d["fp32"], "precision_int8": d["int8"],
            "precision_note": d["note_precision"],
            "latency_spec_ms": spec_ms,
            "latency_measured_scaled_ms": meas_ms,
            "fps_conservative": 1000 / np.nanmax([spec_ms, meas_ms]),
            "meets_20fps": bool(np.nanmax([spec_ms, meas_ms]) <= LATENCY_MAX_MS),
        })
        r = rows[-1]
        precision_ok = bool(d["int8"]) or bool(d["fp32"])   # INT8 model, FP32 fallback
        r["precision_ok"] = precision_ok
        r["deployable"] = bool(r["storage_ok"] and r["weights_fit_model_memory"] and r["runtime_ram_ok"]
                               and precision_ok and r["meets_20fps"])
    dev = pd.DataFrame(rows)
    dev.to_csv(OUT / "device_check.csv", index=False)

    # how small would a model have to be for the MAX78000?
    max_params_max78000 = int(442 * 1024)  # 1 byte per weight, ignoring biases and scales

    summary = dict(
        final_model=f"{FINAL_FP32} + real INT8 (static PTQ, QNNPACK, {CALIBRATION_IMAGES} train images)",
        accuracy_fp32=round(acc_fp32, 2), accuracy_int8_real=round(acc_int8, 2),
        accuracy_int8_simulated_member1=96.84, prediction_flips_fp32_vs_int8=flips,
        params=params, macs_M=round(macs / 1e6, 2), ops_M=round(ops / 1e6, 2),
        file_kb=dict((k, round(v, 1)) for k, v in file_kb.items()),
        memory_kb={k: {kk: round(vv, 1) for kk, vv in v.items()} for k, v in mem.items()},
        peak_activation_layer=peak_layer,
        process_rss_mb={k: dict(python_torch_only=round(v[0], 1), with_model_peak=round(v[1], 1))
                        for k, v in rss.items()},
        lean_runtime_onnxruntime_fp32_mb=(dict(runtime_only=round(ort_rss[0], 1),
                                               with_model_peak=round(ort_rss[1], 1)) if ort_rss else None),
        pi5_latency_estimates_ms={k: round(v, 2) for k, v in pi_est.items()},
        pi5_latency_conservative_ms=round(pi_conservative, 2),
        host=host,
        latency_host_ms={str(t): {k: {kk: round(vv, 2) for kk, vv in v.items()} for k, v in d.items()}
                         for t, d in lat.items()},
        host_effective_gops_from_baseline=round(host_gops, 1),
        max_params_for_max78000_int8=max_params_max78000,
        param_reduction_needed_for_max78000=round(params / max_params_max78000, 1),
        devices=dev.round(4).to_dict(orient="records"),
    )
    (OUT / "m4_summary.json").write_text(json.dumps(summary, indent=2, default=str))
    print(json.dumps(summary, indent=2, default=str))

    figure(dev, summary)


def figure(dev, s):
    """Requirement vs. capacity per device (log scale): storage/weight memory, MACs, latency."""
    short = ["MAX78000", "Raspberry Pi 5", "Jetson Orin Nano"]
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.8))
    req_w = s["file_kb"]["INT8"]
    caps = [442, 8 * 1024 ** 2, 8 * 1024 ** 2]
    panels = [
        ("Weight memory (KB)", req_w, caps, "model (INT8 file)"),
        ("MACs per image (millions)", s["macs_M"], list(dev.mac_budget_at_20fps_M), "model"),
        ("Latency per image (ms)", None, None, None),
    ]
    colors = ["#c0392b", "#1f7a5c", "#7f8c8d"]
    for ax, (title, req, cap, lab) in zip(axes[:2], panels[:2]):
        ax.bar(short, cap, color=colors, alpha=0.35, label="device limit")
        ax.axhline(req, color="#14213d", lw=2, ls="--", label=f"{lab}: {req:,.0f}")
        ax.set_yscale("log")
        ax.set_ylim(min(min(cap), req) / 3, max(cap) * 15)
        ax.set_title(title, fontsize=10)
        ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, frameon=False)
        for i, c in enumerate(cap):
            ok = req <= c
            ax.text(i, c * 1.25, "fits" if ok else f"{req / c:.1f}x too large", ha="center",
                    fontsize=8, color="#1f7a5c" if ok else "#c0392b", fontweight="bold")
    ax = axes[2]
    x = np.arange(len(short))
    ax.bar(x - 0.2, dev.latency_spec_ms, 0.4, color="#9fb8ad", label="spec-based (ops / GOPS)")
    ax.bar(x + 0.2, dev.latency_measured_scaled_ms, 0.4, color="#14213d", label="measured on CPUs, scaled, worst case (Pi only)")
    ax.axhline(LATENCY_MAX_MS, color="#c0392b", ls="--", lw=1.5, label="limit 50 ms (20 FPS)")
    ax.set_yscale("log")
    ax.set_xticks(x, short)
    ax.set_ylim(0.01, 600)
    ax.set_title("Latency per image, batch 1 (ms)", fontsize=10)
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=1, frameon=False)
    for i, (a, b) in enumerate(zip(dev.latency_spec_ms, dev.latency_measured_scaled_ms)):
        if not np.isnan(b):
            ax.text(i + 0.2, b * 1.25, f"{b:.1f}", ha="center", fontsize=8)
        ax.text(i - 0.2, a * 1.25, f"{a:.2f}" if a < 1 else f"{a:.1f}", ha="center", fontsize=8)
    fig.suptitle("Final model (distilled student, INT8) against the three candidate devices", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "device_fit.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
