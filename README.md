# CV Portfolio 2

THWS · Computer Vision · Prof. Dr. Dominik Seuß

- **Assignment 1:** Model Forensics (waterbird vs. landbird)
- **Assignment 2:** Efficient Aerial Land-Use Classification (EuroSAT, edge deployment)

## Folder structure

```
cv-portfolio-2/
├── assignment1_forensics/                 # Assignment 1: model forensics
│   ├── images/                            # 5 customer images + 16 extra test images
│   ├── waterbirds_erm_resnet18_biased.pt  # provided bird model
│   ├── waterbirds_model.py                # model loading (shared)
│   ├── inspection_hypothesis.ipynb        # Member 1: inspection + hypotheses
│   ├── visual_xai.py, xai_outputs/        # Member 2: Grad-CAM + gradient x input
│   ├── m3_shap_analysis.py, m3_shap_outputs/  # Member 3: SHAP + bird/background evidence
│   ├── m4_controlled_experiments.py, m4_experiment_outputs/  # Member 4: experiments
│   ├── task3_diagnosis.md                 # final diagnosis (Task 3)
│   └── *_report.md                        # one report per member
├── assignment2_compression/               # Assignment 2: compression + edge deployment
│   ├── data/eurosat/                      # EuroSAT dataset
│   ├── eurosat_resnet18_dense_student_checkpoint.pt  # provided baseline (98.44 %)
│   ├── quantization_and_distilation.ipynb # Member 1: quantization + distillation
│   ├── pruning.py, structured_pruning.py  # Member 2: unstructured + structured pruning
│   ├── compressed_models/                 # all compressed models (one folder each)
│   ├── m3_*.py, m3_results/               # Member 3: measurements, trade-off, final model
│   ├── m4_hardware_selection.py, m4_hw_results/  # Member 4: real INT8 model + device choice
│   └── *_report.md                        # reports
├── presentation/                          # slides + contribution statement
├── requirements.txt
└── README.md
```

## Setup

```bash
git clone <repo-url>
cd cv-portfolio-2
pip install -r requirements.txt
```

Datasets and model files are stored inside the two assignment folders.

## Team

| Member | Assignment 1 (forensics) | Assignment 2 (compression) |
|---|---|---|
| Member 1: Muhammad Ismail Raza | Task 1: inspection + hypotheses | Quantization (+ optional distillation) |
| Member 2: Krish | Visual XAI: Grad-CAM + LRP | Baseline + pruning |
| Member 3: Muhammad Talha Khan | Quantitative XAI: SHAP + bird/background numbers | Task 2: measurements + trade-off plot + final model |
| Member 4: Areej Anjum | Controlled experiments + Task 3 diagnosis | Task 3: hardware selection |

## Contribution statement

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

## Reproduce Assignment 1, Member 3

```bash
cd assignment1_forensics
python m3_shap_analysis.py   # writes m3_shap_outputs/ (SHAP figures, box check, evidence_shares.csv)
```

## Reproduce Assignment 1, Member 4

```bash
cd assignment1_forensics
python m4_controlled_experiments.py   # writes m4_experiment_outputs/ (about 30 s on CPU)
```

## Reproduce Assignment 2, Member 3

```bash
python assignment2_compression/m3_evaluate_all.py   # measures all models -> m3_results/all_models.csv (10–20 min on CPU)
python assignment2_compression/m3_tradeoff.py       # trade-off plots, Pareto analysis, final model selection
```