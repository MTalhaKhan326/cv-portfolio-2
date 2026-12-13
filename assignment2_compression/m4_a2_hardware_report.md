# Assignment 2, Task 3 (Member 4): Edge Hardware Selection

Code: `m4_hardware_selection.py` · Outputs: `m4_hw_results/` (`m4_summary.json`, `device_check.csv`, `layer_profile.csv`, `device_fit.png`)

## 1. Recommendation

**Deploy the final model on the Raspberry Pi 5 (8 GB), as a real INT8 model.** The FP32 version of the same network is the fallback.

The Raspberry Pi 5 is the only platform that meets **all five** requirements and is not oversized for the job:
* The MAX78000 fails on weight memory (6.4x too large), on storage, and on numerical precision.
* The Jetson Orin Nano Super also works, but at 20 FPS our model would use only 0.08% of its compute, and the board draws more power. On an aircraft where "every gram and watt matters", this is the wrong trade.

## 2. The model we deploy

Final candidate from Task 2 (Member 3): **Hybrid_w32_INT8**, i.e. the distilled student `Distilled_w32_60ep` (ResNet-style, width 32, 64 x 64 input) quantized to INT8.

Member 1's INT8 model is only **simulated** (fake quantization), so its size is analytic and its speed was never measured. To make the deployment claim concrete, I converted the student into a **real INT8 model**:

| Step | Setting |
|---|---|
| Method | static post-training quantization, PyTorch FX graph mode |
| Backend | **QNNPACK**, PyTorch's INT8 backend for ARM CPUs (the Pi 5 has 4x Cortex-A76) |
| Calibration | 128 random **training** images (seed 42), evaluation transform, same count as Member 1 |
| Evaluation | the official 4,050 test images stored in the checkpoint |

| Model | Accuracy | vs. baseline 98.44% | Weights | Deployable file |
|---|---|---|---|---|
| Student FP32 (fallback) | 97.01% | -1.43 | 10,943 KB | 10.8 MB (TorchScript) |
| Student INT8, simulated (Member 1) | 96.84% | -1.60 | 2,736 KB (analytic) | not produced |
| **Student INT8, real (this task)** | **96.74%** | **-1.70** | **2,736 KB** | **2.78 MB (TorchScript)** |

The real INT8 model changes 18 of 4,050 predictions compared with FP32. Accuracy is within 0.1 points of the simulated value, so Member 3's selection holds with a real deployable model.

## 3. Requirement checks

All model numbers below are measured by `m4_hardware_selection.py`; device numbers are the design values of the assignment sheet.

### 3.1 Model storage

| | MAX78000 | Raspberry Pi 5 | Jetson Orin Nano Super |
|---|---|---|---|
| Persistent storage | 512 KB internal flash | microSD / NVMe (GB) | microSD / NVMe (GB) |
| Memory for weights | **442 KB** dedicated CNN memory | shared 8 GB RAM | shared 8 GB RAM |
| Our INT8 model (2,849 KB file, 2,736 KB weights) | **does not fit (6.4x too large)** | fits (0.03% of RAM) | fits (0.03% of RAM) |

For the MAX78000, a model would need at most about 452,000 INT8 weights, **6.2x fewer** than our 2.80 M. That would require a new, much narrower student and retraining, and the sheet notes that external storage does not remove the 442 KB CNN-memory limit.

### 3.2 Runtime memory

Peak memory during one inference (batch size 1), from forward hooks on every layer:

| Item | INT8 | FP32 |
|---|---|---|
| Weights | 2,736 KB | 10,943 KB |
| Peak live activations (stem conv: input 3x64x64 + output 32x32x32) | 44 KB | 176 KB |
| Input image (3 x 64 x 64) | 12 KB as 8-bit, 48 KB as FP32 tensor | 48 KB |
| **Model total** | **about 2.8 MB** | **about 11.2 MB** |
| Whole process, full PyTorch runtime (measured peak) | 550 MB | 549 MB |
| Whole process, lean runtime (ONNX Runtime, measured peak, FP32 model) | | 94 MB |

* **Raspberry Pi 5:** even the full PyTorch process uses 550 MB, which is **6.7% of 8 GB**; a lean runtime needs about 94 MB (1.1%). RAM is not a constraint.
* **Jetson:** same as the Pi (8 GB shared).
* **MAX78000:** activations plus input (56 KB in 8-bit) would fit the 128 KB SRAM, but this does not help because the weights do not fit (3.1).

Note: the measured process memory is dominated by the runtime itself (Python, PyTorch libraries); the model adds only about 36 MB to the PyTorch process. The PyTorch number comes from a CUDA build of PyTorch and is therefore an upper bound.

### 3.3 Computational requirements

| | MAX78000 | Raspberry Pi 5 | Jetson Orin Nano Super |
|---|---|---|---|
| Our model per image | 39.4 MMAC = **78.8 MOP** | 39.4 MMAC = 78.8 MOP | 39.4 MMAC = 78.8 MOP |
| Budget per image at 20 FPS (sheet) | 50 MMAC | 500 MMAC | 50 GMAC |
| Compute used at 20 FPS (78.8 MOP x 20 / rate) | 79% | **7.9%** | 0.08% |

MACs are counted for every convolution and the final linear layer (39.42 M). Member 3's `ptflops` count (39.9 M) also includes BatchNorm and ReLU; the difference does not change any conclusion.

The baseline ResNet-18 (1,825 MMAC) would exceed the Pi's 500 MMAC budget by 3.6x. Only distillation (64 x 64 input, width 32) brings the network into the Pi's range, which is why the Pi becomes feasible at all.

### 3.4 Numerical precision

| | MAX78000 | Raspberry Pi 5 | Jetson Orin Nano Super |
|---|---|---|---|
| FP32 | not on CNN accelerator | yes | yes |
| INT8 | no (sheet) | runtime-dependent | hardware accelerated |
| Our model | INT8 (fallback FP32) | **INT8 via QNNPACK** (fallback FP32 native) | INT8 / FP16 via TensorRT |

"Runtime-dependent" on the Pi means INT8 needs a runtime with ARM INT8 kernels. Our real INT8 model already uses **QNNPACK**, which is exactly such a runtime (ONNX Runtime or TFLite with XNNPACK are alternatives). If INT8 should cause problems on the device, the FP32 model runs natively and still meets the timing (3.5), so precision is not a deployment risk.

### 3.5 Inference performance (≥ 20 FPS, ≤ 50 ms, batch size 1)

No Raspberry Pi 5 was available, so I estimated the latency in four independent ways:

| Estimate for Raspberry Pi 5 | How | Latency | FPS |
|---|---|---|---|
| A. Spec-based | 78.8 MOP / 20 GOPS effective rate of the sheet | 3.9 ms | 254 |
| B. Scaled, 1 thread | our host: baseline 36.3 ms, student 2.49 ms; host rate = 2 x 1,825 MMAC / 36.3 ms; student x (host rate / 20 GOPS) | 12.5 ms | 80 |
| C. Scaled, 2 threads | same with both host cores (baseline 20.6 ms, student 2.30 ms) | 20.4 ms | 49 |
| D. Scaled, Member 3's laptop | baseline 26.15 ms, student 4.69 ms (4 threads) | **32.7 ms** | **31** |

Why the scaled estimates (B to D) matter: they start from **measured** student latencies, so they keep the real overheads of a small network (per-layer cost, memory access). Member 3 already observed that 46x fewer MACs gave only a 5.6x speed-up on CPU. Estimate A ignores this and is optimistic; B to D are conservative because a small network uses the hardware less efficiently than the large baseline that defines the host rate.

**Result:** even the most conservative estimate (D, 32.7 ms) is below the 50 ms limit, a **1.5x margin**, and the realistic range is 4 to 33 ms (30 to 250 FPS). Batch size 1 is used throughout, as required.

For the other devices, only spec-based estimates are meaningful (scaling a CPU measurement to an accelerator or GPU would not be valid):
* MAX78000: 78.8 MOP / 2 GOPS = 39.4 ms, which would meet 20 FPS, but the model cannot be loaded (3.1, 3.4).
* Jetson: 78.8 MOP / 2,000 GOPS = 0.04 ms; real latency will be dominated by framework and data-transfer overhead, but it is clearly far below 50 ms.

## 4. Decision

| Requirement | MAX78000 | Raspberry Pi 5 | Jetson Orin Nano Super |
|---|---|---|---|
| Storage / weight memory | ✗ 6.4x too large | ✓ | ✓ |
| Runtime memory | ✓ (activations only) | ✓ 550 MB of 8 GB | ✓ |
| Compute per image | ✓ 79% of budget | ✓ 7.9% of budget | ✓ 0.08% of budget |
| Precision | ✗ not supported (sheet) | ✓ INT8 via QNNPACK, FP32 native | ✓ |
| ≥ 20 FPS at batch 1 | (✓ by spec, not loadable) | ✓ 4 to 33 ms | ✓ |
| **Deployable** | **no** | **yes** | **yes, but oversized** |

**Why the Raspberry Pi 5 and not the Jetson:** both are technically feasible, but the task asks for a choice based on the model, not on the most powerful device. Our model needs only 7.9% of the Pi's compute and still has a 1.5x latency margin in the worst case. The Jetson would leave 99.9% of its GPU unused while drawing more power: its module runs in 7, 15 or 25 W modes, while a Pi 5 draws roughly 5 W idle and about 12 W at full load (sources below). On a payload-limited aircraft, the smaller and lower-power platform that meets every requirement is the better choice.

## 5. Assumptions and limitations

* The effective compute rates (2 / 20 / 2,000 GOPS) are the design values of the assignment, not manufacturer peak values.
* No measurement on a real Raspberry Pi 5. Latency is estimated from our measurements on two x86 CPUs; the most conservative of four estimates is used for the decision.
* QNNPACK is optimised for ARM. On our x86 host the INT8 model was only slightly faster than FP32 (2.1 vs. 2.5 ms on 1 thread), so INT8 speed-ups on the Pi are expected but not proven here; the FP32 fallback alone already meets the requirement.
* Preprocessing (resizing the camera image to 64 x 64, normalisation) and image capture are not included in the latency; at 64 x 64 these are small compared with the network.
* Power figures are typical published values for the boards, not measurements under this workload.

## 6. Reproduce

```bash
cd assignment2_compression
pip install -r requirements.txt onnxruntime onnx
python m4_hardware_selection.py      # about 1 minute on a laptop CPU
```

The script loads the models with Member 3's `m3_load_models.py`, so it uses exactly the same checkpoint, test split and preprocessing.

## Sources for power values

* Raspberry Pi 5 (8 GB) power draw: bret.dk, "How to Power the Raspberry Pi 5: A Complete Guide" (about 4.8 W idle, up to 11.6 W under full load).
* Jetson Orin Nano Super module power modes (7 / 15 / 25 W): JetsonHacks, "Jetson Orin Nano Super Developer Kit" (December 2024); NVIDIA Developer Forums.
