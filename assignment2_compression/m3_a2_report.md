# Assignment 2 — Member 3: Trade-off analysis and final model selection

## Goal
Compare all compressed models with the original ResNet-18 on accuracy, size, compute and
speed, and choose one final model for edge deployment (requirement: >= 20 FPS, <= 50 ms per image).

## How we measured (same for every model)
- **Test set:** the official 4,050 test images stored in the checkpoint (same split as the 98.44 % baseline).
- **Accuracy:** correct predictions / all test images.
- **Parameters:** number of weights.
- **Size:** real size of the saved weights (state_dict) in KB. INT8/FP16 sizes = params x 1 or 2 bytes (theoretical).
- **MACs:** multiply-accumulate operations per image, counted with `ptflops` (same tool as in the course exercise).
- **Latency:** batch size 1, 10 warm-up runs, mean of 100 runs, 4 CPU threads, on a laptop CPU.
- Each model is tested at its own input size (224x224 for ResNet-18 based models, 64x64 for the distilled students).
- FP16 and simulated INT8 could not be run fairly on our CPU: their accuracy comes from Member 1's
  `metrics.json`; their params and MACs come from the model with the same architecture.

## Results
| Model | Precision | Accuracy | Params | Size | MACs | Latency (CPU) |
|---|---|---|---|---|---|---|
| Baseline (ResNet-18) | FP32 | 98.44 % | 11.18 M | 43.8 MB | 1,825 M | 26.2 ms |
| FP16 | FP16 | 98.44 % | 11.18 M | 21.8 MB* | 1,825 M | – |
| INT8_PTQ_sim_cal128 | INT8 (sim.) | 98.15 % | 11.18 M | 10.9 MB* | 1,825 M | – |
| INT8_PTQ_sim_cal32 | INT8 (sim.) | 98.07 % | 11.18 M | 10.9 MB* | 1,825 M | – |
| Pruned_global_30 (unstructured) | FP32 | 98.37 % | 11.18 M | 43.8 MB | 1,825 M | 25.0 ms |
| Pruned_structured_30 | FP32 | 97.41 % | 5.47 M | 21.4 MB | 908 M | 25.4 ms** |
| Pruned_structured_50 | FP32 | 96.25 % | 2.80 M | 11.0 MB | 489 M | 14.5 ms |
| Pruned_structured_70 | FP32 | 93.21 % | 1.00 M | 4.0 MB | 188 M | 8.1 ms |
| Distilled_w32 | FP32 | 96.40 % | 2.80 M | 11.0 MB | 40 M | 4.8 ms |
| Distilled_w32_60ep | FP32 | 97.01 % | 2.80 M | 11.0 MB | 40 M | 4.7 ms |
| **Hybrid_w32_INT8** | INT8 (sim.) | **96.84 %** | 2.80 M | **2.7 MB*** | **40 M** | – |

\* theoretical size (params x bytes per weight) · \*\* noisy measurement (± 5.2 ms)

Plot: `m3_results/tradeoff.png` (accuracy vs. MACs and vs. size, with device limits).

## Key observations
1. **Unstructured pruning gives no efficiency gain:** same size, MACs and speed as the baseline,
   because zeroed weights are still stored and computed (Edge AI lecture, slide 8).
2. **Structured pruning really shrinks the model,** but accuracy drops faster (−1.0 / −2.2 / −5.2 points).
3. **Input resolution matters as much as parameters:** Pruned_structured_50 and Distilled_w32 have
   exactly the same parameters (2.80 M), but the student needs 12x fewer MACs because it works on
   64x64 instead of 224x224 images ((224/64)^2 ≈ 12).
4. **MACs and real speed are not proportional:** 46x fewer MACs gave a 5.6x speed-up on CPU
   (per-layer overhead and memory access).
5. **Quantization keeps accuracy** (FP16 98.44 %, INT8 98.1 %) and shrinks memory 2–4x, but does not
   reduce MACs.

## Pareto-optimal models
- Accuracy vs. MACs: Baseline, FP16, Pruned_structured_30, Distilled_w32_60ep
- Accuracy vs. size: FP16, INT8_PTQ_sim_cal128, Hybrid_w32_INT8

## Selection rule
1. At most **500 MMAC** per image (Raspberry Pi 5 budget at 20 FPS)
2. At most **2 points** accuracy loss vs. the baseline
3. Among those: the **smallest** model

Only two models pass: Hybrid_w32_INT8 and Distilled_w32_60ep.

## Final model
**Hybrid_w32_INT8** (knowledge distillation + INT8):
96.84 % accuracy (−1.6 points), 46x fewer MACs (40 M) and 16x smaller (2.7 MB) than the baseline.

**Fallback: Distilled_w32_60ep** (same network in FP32): 97.01 %, 11.0 MB, 40 M MACs,
measured 4.7 ms per image (213 FPS) on CPU. Used if the INT8 conversion is not available on the device.

## Limitations
- The INT8 models are simulated (fake quantization): accuracy is realistic, but size is theoretical and
  speed was not measured. A real INT8 conversion is needed on the target device.
- Latency was measured on a laptop CPU, not on the edge devices; it shows relative speed-ups only.
- MAC counts from `ptflops` include small operations (BatchNorm, ReLU), so they differ by ~0.2 %
  from other tools.
- No model fits the MAX78000 (442 KB weight memory); the smallest is 2.7 MB.

## Files
- `m3_load_models.py` – loads all models and the official test split
- `m3_metrics.py` – measures one model (accuracy, params, size, MACs, latency)
- `m3_evaluate_all.py` – measures all models → `m3_results/all_models.csv`
- `m3_tradeoff.py` – adds Member 1's FP16/INT8 results, plot, Pareto analysis, final selection