# Assignment 1, Member 4: Controlled Experiments (Task 2) and Diagnosis (Task 3)

Code: `m4_controlled_experiments.py` · Outputs: `m4_experiment_outputs/` · Final diagnosis: `task3_diagnosis.md`

## 1. Purpose

Grad-CAM (Member 2) and SHAP (Member 3) show **where** the model looks. They cannot show what the model **needs**: a heat map on the bird does not prove the bird decides the class. Task 2 asks for experiments that "deliberately modify or control aspects of the input data". So I changed one factor at a time (bird or background) and kept everything else the same. If the prediction moves, that factor is causal for the decision.

**Hypotheses from Task 1 (Member 1):** H1 background shortcut, H2 biased training and test data, H3 bird appearance. My experiments test **H1 against H3** directly; H2 is discussed in `task3_diagnosis.md`.

**H1:** the model has learned the background (land or water) as a shortcut for the class.
**Prediction of H1:** changing only the background changes the prediction, while the bird pixels stay identical.

## 2. Setup

| Item | Choice | Reason |
|---|---|---|
| Model | `waterbirds_erm_resnet18_biased.pt`, eval mode, CPU | the model under investigation |
| Pre-processing | Resize 256, CenterCrop 224, ImageNet normalisation | identical to Members 1 to 3, so all results are comparable |
| Test images | 5 customer images + 16 team images = **21 images** | 5 images alone are too few for quantitative statements |
| Ground truth | by species (Waterbirds definition: seabirds and waterfowl are waterbirds) | see note in section 7 |
| Measure | **waterbird score = logit(waterbird) minus logit(landbird)**; score > 0 means "waterbird" | linear, does not saturate like softmax, so small and large effects are both visible |
| Bird mask | GrabCut, initialised from a rough box, cleaned with morphology | gives the exact bird outline; checked visually in `m4_masks_check.png` |
| Seed | 42 | reproducible GrabCut and results |

Cutting a bird out and pasting it onto a new background is a valid intervention for this model in particular: the Waterbirds training data itself was made exactly this way (CUB birds pasted onto Places backgrounds). Our composites therefore look like the training data, not like an unusual edited image.

## 3. Experiments, results and interpretation

### E1 Context ablation: bird only vs. background only

**What is measured.** For each image there are three versions: original; **bird only** (background replaced by neutral grey); **background only** (bird removed by inpainting from its surroundings). A second version of "background only" with a grey bird area is included as a robustness check.

**How it tests H1.** If the background is a shortcut, an image without any bird should still be classified as the class that matches its background.

**Results** (`m4_e1_context_ablation.csv`, `m4_e1_customer_examples.png`, `m4_e1_summary.png`)

| | Result |
|---|---|
| Background only (inpainted): prediction equals the background type | **19 / 21 (90%)**; grey-filled variant: 20 / 21 (95%) |
| Background only, customer images: same prediction as the original image | **5 / 5** |
| Empty grey image (no bird, no background) | score **-6.80**, i.e. clearly "landbird" |
| Bird evidence = score(bird on grey) minus score(empty grey), points to the true class | 19 / 21 (90%) |

**Interpretation.**
* With **no bird at all**, the model still gives a confident class in 19 of 21 images, and that class is the background type. For the two misclassified customer waterbirds, the empty land background alone scores -5.0 (gull) and -6.1 (albatross), which is enough to explain the wrong "landbird" output.
* A plain grey image already scores -6.8 ("landbird"). For this model "no context" is **not neutral**, so a naive "bird only" accuracy would be biased towards landbird. That is why I measure the bird's contribution **relative to the empty grey image**.
* Measured this way, the bird pixels **do** carry the correct signal in 19 of 21 images. For the gull (+5.2) and albatross (+2.3) this signal is weak compared with the tern (+13.9) and pelican (+15.0). So the model has learned some bird features, but for these birds they are weaker than the background signal.

### E2 Background swap (main experiment)

**What is measured.** Every one of the 21 birds is pasted, at its original position and with identical pixels, onto 6 bird-free backgrounds: 3 land (blurred forest, foliage, grass) and 3 water (open sea, lake ripples, calm blue). That gives **126 composites**. The backgrounds are clean strips of real photos, mirror-tiled to 224 x 224 (`m4_background_plates.png`).

**How it tests H1.** This is a counterfactual test: the bird is held constant and only the background changes. Under H1 the score rises on water and falls on land for **every** bird. If the model relied only on the bird, the score would stay the same.

**Results** (`m4_e2_background_swap.csv`, `m4_e2_customer_grid.png`, `m4_e2_summary.png`, `m4_e2_group_accuracy.png`)

| | Result |
|---|---|
| Birds whose score is higher on water than on land | **21 / 21** (one-sided sign test p = 4.8 x 10^-7) |
| Mean score shift land to water | **+5.5 logits** (smallest +1.3) |
| Slaty-backed Gull (customer, wrong) | land plates: -4.3 on average; water plates: +1.9; **correct on open sea (+4.6) and lake ripples (+3.6)**, still wrong on calm blue without waves (-2.6) |
| Sooty Albatross (customer, wrong) | land plates: -4.5 on average; water plates: +5.0; **correct on all 3 water plates** |
| Cape May Warbler (customer, landbird) | becomes "waterbird" on open sea (+1.2) |

Accuracy per group (same 4 groups as the Waterbirds benchmark):

| | land background | water background |
|---|---|---|
| **true landbird** | 100% (typical) | **67%** (atypical) |
| **true waterbird** | **67%** (atypical) | 98% (typical) |

**Interpretation.**
* Without exception, **the background moves the decision** while the bird pixels stay identical. This is direct causal evidence for H1, and it cannot be explained by bird appearance, pose or image quality, because these are identical in the paired images.
* The two customer errors are **fixed just by putting the same bird on textured water** (gull on 2 of 3, albatross on 3 of 3 water plates). The model can recognise these birds; its land context overrides that recognition.
* The group table shows the typical shortcut-learning pattern: near-perfect accuracy when bird and background "match" as in training, and only 67% when they do not.
* Plate detail: the calm blue plate (blurred, no waves) scores -2.9 when empty and only +2.9 on average with birds, while the textured open sea scores +7.3. The gull is the clearest case: correct on wavy water, wrong on calm blue. The model's "water" cue is **wave texture**, not simply the colour blue.

### E3 Dose-response: gradual background change

**What is measured.** The image's own background is blended step by step (0%, 10%, ..., 100%) into a background of the opposite type (land images to open sea, water images to foliage). The bird pixels stay unchanged.

**How it tests H1.** A causal effect should be graded: more background change, more score change. A threshold effect or random jumps would point to an artefact.

**Results** (`m4_e3_dose_response.csv`, `m4_e3_dose_response.png`)
* The score changes **smoothly and monotonically** for the customer images.
* The misclassified customer birds flip to the correct class early: **gull at 20%** and **albatross at 40%** water background.
* Even the strongly classified Cape May Warbler (score -10.8) flips to "waterbird" at 80% water background.
* At 100%, 43% of all 21 images change class (55% of land images, 30% of water images).

**Interpretation.** The background acts like a continuous dial on the decision. A small amount of water texture is enough to correct the two customer errors.

### E4 Colour control: grayscale

**What is measured.** All 21 images converted to grayscale (all colour removed, texture kept).

**How it tests H3 (bird appearance) and a pure colour rule.** If the model only used colour (blue = water, green = land, or a white bird = waterbird), removing colour should destroy its decisions.

**Results** (`m4_e4_grayscale.csv`): 20 / 21 predictions unchanged; accuracy 90% (original 86%). Images with land backgrounds move on average **+4.2** towards waterbird; images with water backgrounds barely change (-0.8).

**Interpretation.** The model does not rely on colour alone, so H3 is not the main cause. The land cue partly uses colour (green and brown vegetation), while the water cue is mostly texture (waves). This agrees with the calm-blue result in E2.

## 4. Summary of my evidence

1. The background **alone** produces a confident prediction of its own type (E1: 19 / 21).
2. Changing **only** the background shifts every bird's score in the predicted direction (E2: 21 / 21, p < 10^-6).
3. The effect is graded and large enough to flip correct predictions to wrong and the two wrong customer predictions to correct (E2, E3).
4. The bird is **not ignored**: its pixels point to the true class in 19 / 21 images, but for atypical waterbirds (dark-grey gull, albatross on a nest) this signal is weaker than the background signal.

Together with Member 2 (Grad-CAM: attention on the bird but spreading into the background), Member 3 (SHAP: about half or more of the positive evidence lies outside the bird in all 5 customer images, measured with exact masks) and Member 1 (bird colour moves the score by only 1.16 logits), **H1 is supported by four independent methods.** E2 is the cleanest of these tests: Member 1's water vs. land difference (10.95) is partly confounded with the true class after the label correction in section 7, while E2 keeps the bird identical. The final diagnosis is in `task3_diagnosis.md`.

## 5. Limitations

* Composites can contain small edge artefacts. Feathered masks and real photo backgrounds keep them small, and the training data was itself made by compositing.
* GrabCut masks are not perfect (for example, a little water under the pelican). Small mask errors work **against** H1, because leftover original background makes swapped images less different.
* Mirror-tiled plates contain repeated patterns. Using 3 plates per type and reporting each plate separately limits this.
* 21 images is a small sample. The paired design (same bird, two backgrounds) and the 21 / 21 sign test still give strong evidence for the direction of the effect.

## 6. Reproduce

```bash
cd assignment1_forensics
pip install torch torchvision opencv-python matplotlib pandas pillow
python m4_controlled_experiments.py      # about 30 s on a laptop CPU
```

## 7. Note on the extra-image labels

The file codes `DLBW*` ("landbird on water") and `LLBW*` show **cormorants** and a **petrel / shearwater**. Under the Waterbirds definition (seabirds and waterfowl, including cormorant) these are waterbirds, and the coots in `DWBL*` are waterbirds too. I therefore labelled the extra images by species. With this correction, the model's "errors" in the landbird-on-water box of the Task 1 table were actually correct predictions, and all 3 real errors in our 21 images are **waterbirds on land backgrounds**. A side effect: all water-background extra images are waterbirds, so the Task 1 background effect (10.95) cannot be separated from the class effect in that set. The colour effect (1.16) is not affected. E2 fills the missing "landbird on water" group synthetically.
