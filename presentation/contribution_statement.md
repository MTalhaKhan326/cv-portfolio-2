# Contribution Statement

CV Portfolio 2 · THWS · Computer Vision · Prof. Dr. Dominik Seuß

Each member was primarily responsible for the tasks below and can explain and defend them in the presentation. All members reviewed the overall solution.

### Assignment 1: Model Forensics

- **Member 1, Muhammad Ismail Raza (Task 1):** ran the biased ResNet-18 on the five customer images, plotted logits and softmax probabilities, formulated hypotheses H1 (background shortcut), H2 (biased training and test data) and H3 (bird appearance), and collected 16 coded extra images for a factor comparison. Files: `assignment1_forensics/inspection_hypothesis.ipynb`, `assignment1_forensics/images/extra_images/`.
- **Member 2, Krish (Task 2, visual XAI):** Grad-CAM on `layer4[-1]` and a pixel-level relevance map for all customer images. Files: `assignment1_forensics/visual_xai.py`, `visual_xai_report.md`, `xai_outputs/`.
- **Member 3, Muhammad Talha Khan (Task 2, quantitative XAI):** SHAP (GradientExplainer) and bird vs. background evidence shares for SHAP and Grad-CAM. Files: `assignment1_forensics/m3_shap_analysis.py`, `m3_shap_report.md`, `m3_shap_outputs/`.
- **Member 4, Areej Anjum (Task 2 controlled experiments, Task 3):** input interventions with GrabCut bird masks on 21 images: context ablation (bird only / background only), background swap (126 composites), dose-response blending and a grayscale control; final diagnosis combining the evidence of all members, hypothesis verdicts and the explanation of the high internal accuracy. Files: `assignment1_forensics/m4_controlled_experiments.py`, `m4_report.md`, `task3_diagnosis.md`, `m4_experiment_outputs/`, `presentation/m4_slides_and_notes.md`.

### Assignment 2: Efficient Aerial Land-Use Classification

- **Member 1, Muhammad Ismail Raza:** quantization (+ optional distillation).
- **Member 2, Krish:** baseline evaluation + pruning.
- **Member 3, Muhammad Talha Khan (Task 2, trade-off analysis):** loaded and measured all compressed models under the same conditions (accuracy on the official test split, parameters, size, MACs with ptflops, CPU latency with batch size 1), built the accuracy–efficiency trade-off plot and Pareto analysis, and selected the final model (distilled student + INT8) with a clear selection rule. Files: `assignment2_compression/m3_load_models.py`, `m3_metrics.py`, `m3_evaluate_all.py`, `m3_tradeoff.py`, `m3_a2_report.md`, `m3_results/`.
- **Member 4, Areej Anjum (Task 3, edge hardware selection):** real INT8 conversion of the final distilled student (static PTQ, QNNPACK ARM backend, 96.74% test accuracy), measurement of storage, runtime memory, MACs and latency, feasibility check against MAX78000, Raspberry Pi 5 and Jetson Orin Nano Super, and the recommendation of the Raspberry Pi 5. Files: `assignment2_compression/m4_hardware_selection.py`, `m4_a2_hardware_report.md`, `m4_hw_results/`.