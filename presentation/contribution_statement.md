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

- **Member 2, Krish (Task 2, visual XAI):**

**Visual explanations**

I worked on the visual explanations of Task 2. I used Grad-CAM on the last convolutional block (`layer4[-1]`) to show which image regions support the predicted class for all five customer images. Because this map is coarse (7×7), I added a high-resolution gradient×input relevance map, which multiplies the input gradient by the input and sums it over the RGB channels. This is a practical relevance proxy, not exact layer-wise relevance propagation (LRP).

The maps show that the model does not follow a simple bird-versus-no-bird rule. It looks at the bird body in both correct and wrong cases, and for waterbirds the activation also spreads into the surrounding water and background. In the misclassified gull, the strongest activation is on the body and wings while the model still predicts landbird, which shows that bird appearance and context are mixed in the decision.

Files: `assignment1_forensics/visual_xai.py`, `visual_xai_report.md`, `xai_outputs/`.

- **Member 3, Muhammad Talha Khan (Task 2, quantitative XAI):**

**SHAP and bird vs. background evidence**

I worked on the quantitative explanations of Task 2. Grad-CAM shows where the model looks, but not how much each region contributes, so I measured how much of the evidence for each prediction comes from the bird and how much from the background.

I used SHAP with `GradientExplainer` (expected gradients), with our 16 extra images as the reference set and 200 samples per image. DeepExplainer from the course notebook did not work on ResNet-18 because of the in-place addition in its residual blocks. For each customer image, I explained the predicted class, summed the SHAP values over the RGB channels and kept only the positive evidence. I drew a box around each bird and computed the share of the evidence inside and outside the box, and compared it with the bird's share of the image area. I repeated the same measurement on the Grad-CAM maps of Member 2, so that two different methods can be compared.

Both methods agree. For landbird predictions, the background share is about twice as high as for waterbird predictions (SHAP 35–40% vs. 19–20%, Grad-CAM 24–28% vs. 13%). The gull and the albatross, the two misclassified waterbirds, both sit on land, and a large part of the evidence for "landbird" comes from that background. This supports the background-shortcut hypothesis together with the controlled experiments of Member 1 and Member 4.

Files: `assignment1_forensics/m3_shap_analysis.py`, `m3_shap_report.md`, `m3_shap_outputs/`.

- **Member 4, Areej Anjum (Task 2 controlled experiments, Task 3):**

**Controlled experiments and final diagnosis**

I worked on the controlled experiments of Task 2 and wrote the final diagnosis for Task 3. Grad-CAM and SHAP show where the model looks, but not whether the background actually causes the decision. So I changed one thing in the input at a time and kept everything else the same.

I cut each bird out with a GrabCut mask, keeping its pixels unchanged, for 21 images (the 5 customer images and our 16 extra images). Then I ran four tests. With the bird removed, the empty background is still classified as its own type in 19 of 21 images. In the background swap, I placed every bird on 3 land and 3 water backgrounds (126 composites): all 21 birds scored higher on water, by 5.5 logits on average, and the gull and albatross become correct on water. In the dose-response blend, the gull flips to the correct class at 20% water texture and the albatross at 40%. In the grayscale control, 20 of 21 predictions stay the same, so the model relies on texture and not only on colour.

For Task 3, I combined the evidence of all four members. H1 (background shortcut) and H2 (biased training data) are supported, and H3 (bird appearance) is not the main cause. The model uses both the bird and the background, and when a waterbird is on land, the background wins. About 95% of the training images have the matching background, which explains the high internal accuracy.

Files: `assignment1_forensics/m4_controlled_experiments.py`, `m4_report.md`, `task3_diagnosis.md`, `m4_experiment_outputs/`.

### Assignment 2: Efficient Aerial Land-Use Classification

- **Member 1, Muhammad Ismail Raza:** quantization (+ optional distillation).

**(Quantization, Distillation and Hybrid)**

I was responsible for quantization, knowledge distillation and a hybrid of the two, applied to the EuroSAT ResNet-18.

I first reproduced the baseline from the checkpoint (98.44% test accuracy on the fixed 4,050-image test split) and made evaluation on accuracy, per-class accuracy, confusion matrix, parameter count, file size, MMAC and prediction changes against a reference model. I also tested FP16 as a lossless reference point.

For quantization, I implemented simulated INT8 post-training quantization, ran a calibration size sweep (1 to 512 images), and fixed 128 calibration images before looking at test results. The result is 98.15% test accuracy (−0.30 points) at 10.7 MB, about 4× smaller.

For distillation, I built a width-32 ResNet-18-style student for 64×64 input and trained it from the frozen teacher with a temperature of 4 and a loss weighting of 0.7/0.3. A 30-epoch run reached 96.40% and a 60-epoch run reached 97.01% (−1.43 points), with 46× fewer MACs (39 MMAC). I then quantized this student to build the hybrid, which reaches 96.84% at 2.69 MB, about 16× smaller than the base.

I estimated deployment feasibility for the MAX78000, Raspberry Pi 5 and Jetson Orin Nano from the assignment's design values, saved each model with its config in its own folder.

- **Member 2, Krish (baseline evaluation and pruning):**

**Unstructured and structured pruning**

I was responsible for pruning the EuroSAT ResNet-18. I first evaluated the baseline (98.44% test accuracy, 11.2 M parameters).

For unstructured pruning, I applied global L1 pruning to all convolution weights and set the smallest 30% to zero. Accuracy stayed almost the same (98.37%, −0.07 points), but the number of parameters, the file size and the MACs did not change, because the zeros are still stored and computed without sparse hardware support.

For structured pruning, I used the Torch-Pruning MagnitudePruner (L2 magnitude importance) to physically remove whole channels, keeping the final classification layer unchanged, with ratios of 30%, 50% and 70%. After each cut, I fine-tuned the model for 5 epochs (learning rate 1e-4). At 70%, accuracy dropped to 7.5% directly after pruning and recovered to 93.21% after fine-tuning. The results were 97.41% (30%), 96.25% (50%) and 93.21% (70%), with about 50%, 73% and 90% fewer MACs. This shows that structured pruning really makes the model smaller and cheaper, but costs more accuracy the more we cut.

Files: `assignment2_compression/pruning.py`, `structured_pruning.py`, `compressed_models/Pruned_global_30/`, `Pruned_structured_30/`, `Pruned_structured_50/`, `Pruned_structured_70/`.

- **Member 3, Muhammad Talha Khan (Task 2, trade-off analysis and final model):**

**Measurement, trade-off analysis and model selection**

I compared all compressed models of Member 1 and Member 2 with the original ResNet-18 and selected the final model. To make the comparison fair, I wrote one loader for every model type, including the structured-pruned models, whose layer sizes I rebuilt from the saved weights, and measured every model under the same conditions: accuracy on the same 4,050-image test split from the checkpoint, number of parameters, file size, MACs per image counted with ptflops (the tool from the course exercise), and CPU latency with batch size 1, 10 warm-up runs, the mean of 100 timed runs and 4 threads, like the four cores of the Raspberry Pi 5.

I then plotted accuracy against MACs and against model size, with the device limits of the MAX78000 (50 MMAC) and the Raspberry Pi 5 (500 MMAC), and found the Pareto-optimal models. The analysis showed that unstructured pruning saves nothing, that quantization reduces memory but not MACs, and that the input resolution matters as much as the number of parameters: the distilled student has the same 2.80 M parameters as the 50% structured-pruned model but needs 12× fewer MACs, because it works on 64×64 instead of 224×224 images.

To choose the final model, I used a simple rule: at most 500 MMAC per image (Raspberry Pi 5 budget), at most 2 points of accuracy loss compared with the baseline, and then the smallest model. Only two models passed. The final model is the distilled 60-epoch student with INT8 quantization (96.84%, about 2.7 MB, 40 MMAC, 46× fewer MACs and about 16× smaller than the baseline), with the FP32 student (97.01%) as the fallback. I also checked that this choice stays the same for any accuracy limit of 1.6 points or more.

Files: `assignment2_compression/m3_load_models.py`, `m3_metrics.py`, `m3_evaluate_all.py`, `m3_tradeoff.py`, `m3_a2_report.md`, `m3_results/`.

- **Member 4, Areej Anjum (Task 3, edge hardware selection):**

**Edge hardware selection**

I selected the edge device for our final model. The final model (distilled student + INT8) was only simulated INT8, so its speed had never been measured. To show that the deployment really works, I converted the student into a real INT8 model with static post-training quantization and the QNNPACK backend for ARM processors. It reaches 96.74% test accuracy at 2.78 MB.

I then measured storage, runtime memory, MACs and latency and checked them against the three devices. The MAX78000 is not possible, because our weights are 6.4 times larger than its 442 KB memory. The Raspberry Pi 5 meets every requirement: the runtime needs 94 to 550 MB of its 8 GB, and the worst of four latency estimates is 32.7 ms (31 FPS), under the 50 ms limit. The Jetson Orin Nano Super also works, but our model would use less than 0.1% of it while it draws up to 25 W. I therefore recommend the Raspberry Pi 5, the smallest device that meets every requirement.

Files: `assignment2_compression/m4_hardware_selection.py`, `m4_a2_hardware_report.md`, `m4_hw_results/`.