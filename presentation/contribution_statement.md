# Contribution Statement

CV Portfolio 2 · THWS · Computer Vision · Prof. Dr. Dominik Seuß

Each member was primarily responsible for the tasks below and can explain and defend them in the presentation. All members reviewed the overall solution.

### Assignment 1: Model Forensics

- **Member 1, Muhammad Ismail Raza (Task 1):** 

Inspection and hypotheses
I worked on Task 1 of Assignment 1. I loaded the biased ResNet-18 checkpoint and ran it on the five customer images. I plotted the raw logits and softmax probabilities for each image, which showed that the model classifies the warbler, tern and pelican correctly and misses the slaty-backed gull and the sooty albatross, both waterbirds, with a waterbird probability of about 0.04 and 0.05.
I sorted the customer images by background and bird brightness and found that both factors change together in that set. From this I formulated three hypotheses: a background shortcut, biased training and test data, and bird appearance. For each one I stated what it predicts.
To separate the background and appearance hypotheses, I collected 16 additional images, two for each combination of true class, background and bird brightness. I ran them through the same model and preprocessing, and produced the logit and probability plots, the per-box score table and the factor comparison. In this set, water versus land moved the mean score by 10.95, true class by 6.16 and bird colour by 1.16.


Files: `assignment1_forensics/inspection_hypothesis.ipynb`, `assignment1_forensics/images/extra_images/`.


- **Member 2, Krish (Task 2, visual XAI):** Grad-CAM on `layer4[-1]` and a pixel-level relevance map for all customer images. Files: `assignment1_forensics/visual_xai.py`, `visual_xai_report.md`, `xai_outputs/`.
- **Member 3, Muhammad Talha Khan (Task 2, quantitative XAI):** SHAP (GradientExplainer) and bird vs. background evidence shares for SHAP and Grad-CAM. Files: `assignment1_forensics/m3_shap_analysis.py`, `m3_shap_report.md`, `m3_shap_outputs/`.
- **Member 4, Areej Anjum (Task 2 controlled experiments, Task 3):** input interventions with GrabCut bird masks on 21 images: context ablation (bird only / background only), background swap (126 composites), dose-response blending and a grayscale control; final diagnosis combining the evidence of all members, hypothesis verdicts and the explanation of the high internal accuracy. Files: `assignment1_forensics/m4_controlled_experiments.py`, `m4_report.md`, `task3_diagnosis.md`, `m4_experiment_outputs/`, `presentation/m4_slides_and_notes.md`.

### Assignment 2: Efficient Aerial Land-Use Classification

- **Member 1, Muhammad Ismail Raza:** quantization (+ optional distillation).

**(Quantization, Distillation and Hybrid)**

I was responsible for quantization, knowledge distillation and a hybrid of the two, applied to the EuroSAT ResNet-18.

I first reproduced the baseline from the checkpoint (98.44% test accuracy on the fixed 4,050-image test split) and made evaluation on accuracy, per-class accuracy, confusion matrix, parameter count, file size, MMAC and prediction changes against a reference model. I also tested FP16 as a lossless reference point.

For quantization, I implemented simulated INT8 post-training quantization, ran a calibration size sweep (1 to 512 images), and fixed 128 calibration images before looking at test results. The result is 98.15% test accuracy (−0.30 points) at 10.7 MB, about 4× smaller.

For distillation, I built a width-32 ResNet-18-style student for 64×64 input and trained it from the frozen teacher with a temperature of 4 and a loss weighting of 0.7/0.3. A 30-epoch run reached 96.40% and a 60-epoch run reached 97.01% (−1.43 points), with 46× fewer MACs (39 MMAC). I then quantized this student to build the hybrid, which reaches 96.84% at 2.69 MB, about 16× smaller than the base.

I estimated deployment feasibility for the MAX78000, Raspberry Pi 5 and Jetson Orin Nano from the assignment's design values, saved each model with its config in its own folder.


- **Member 2, Krish:** baseline evaluation + pruning.
- **Member 3, Muhammad Talha Khan (Task 2, trade-off analysis):** loaded and measured all compressed models under the same conditions (accuracy on the official test split, parameters, size, MACs with ptflops, CPU latency with batch size 1), built the accuracy–efficiency trade-off plot and Pareto analysis, and selected the final model (distilled student + INT8) with a clear selection rule. Files: `assignment2_compression/m3_load_models.py`, `m3_metrics.py`, `m3_evaluate_all.py`, `m3_tradeoff.py`, `m3_a2_report.md`, `m3_results/`.
- **Member 4, Areej Anjum (Task 3, edge hardware selection):** real INT8 conversion of the final distilled student (static PTQ, QNNPACK ARM backend, 96.74% test accuracy), measurement of storage, runtime memory, MACs and latency, feasibility check against MAX78000, Raspberry Pi 5 and Jetson Orin Nano Super, and the recommendation of the Raspberry Pi 5. Files: `assignment2_compression/m4_hardware_selection.py`, `m4_a2_hardware_report.md`, `m4_hw_results/`.