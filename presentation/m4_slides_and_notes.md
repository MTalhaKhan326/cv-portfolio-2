# Member 4: slide content, speaker notes and defence preparation (Assignment 1)

Suggested time: about 2.5 minutes in the 15-minute presentation (3 slides).

---

## Slide 1: Controlled experiments: does the background cause the decision?

**Figure:** `m4_experiment_outputs/m4_e2_customer_grid.png` (or a cropped version showing the gull and albatross rows)

**On the slide**
* Heat maps show where the model looks, not what it needs, so we changed the input on purpose
* Same bird pixels (GrabCut mask), only the background changes: 21 birds x 6 backgrounds = 126 images
* Measure: waterbird score = logit(water) minus logit(land)

**Speaker notes**
"Grad-CAM and SHAP told us where the model looks. To prove cause and effect, I kept the bird pixels identical and changed only the background. The Waterbirds training data was created by pasting birds onto backgrounds, so these composites look like the training data. Here are the customer's gull and albatross: on their own land background they are classified as landbird. Put the same pixels on textured water and the prediction becomes waterbird, which is correct."

---

## Slide 2: Results: the background is a strong and causal cue

**Figures:** `m4_e2_group_accuracy.png` (left), `m4_e3_dose_response.png` (right)

**On the slide**
* All **21 / 21** birds score higher on water than on land (mean +5.5 logits, sign test p < 10^-6)
* Accuracy: **98 to 100%** when bird and background match, **67%** when they do not
* Background with the bird removed: classified as its own type in **19 / 21** images
* Dose-response: gull flips at **20%** water, albatross at **40%**
* Grayscale: 20 / 21 predictions unchanged; the water cue is wave texture, not the colour blue

**Speaker notes**
"Every one of the 21 birds moves towards waterbird when only the background becomes water. The chance of that by luck is below one in a million. The group table is the classic shortcut pattern: almost perfect on typical images, only two thirds on atypical ones. Even an image with no bird at all gets a confident label that matches its background. The effect is graded: about 20% water texture is enough to fix the gull."

---

## Slide 3: Diagnosis (Task 3)

**On the slide**
* **Diagnosis:** shortcut learning. The model combines bird evidence and background evidence; on atypical images (waterbird on land) the background wins
* H1 background shortcut: **supported** (4 independent methods)
* H2 biased training and test data: **supported** (95% matching backgrounds; 98% vs. 67% group accuracy)
* H3 bird appearance (brightness / colour): **rejected** as main cause
* Extra checks: the bird is not ignored (19 / 21), and the gull / albatross pixels are recognisable (correct on water)
* Why 98 to 99% internally: training and test data are about 95% "typical"; 0.95 x 98% + 0.05 x 67% ≈ 97%
* Fix: evaluate per group / worst-group accuracy; rebalance, Group DRO or last-layer retraining

**Speaker notes**
"Putting all four methods together: the background is a real, causal cue. The model still uses the bird, but for atypical images like a gull over land the background signal is stronger. The internal 98 to 99% is not wrong; it is measured on data with the same 95% correlation, so the weakness hardly shows. The customer photographs many waterbirds on land, exactly the cases the model rarely saw."

---

## Defence questions to prepare

**Why not just trust Grad-CAM / SHAP?**
They show correlation between regions and the output, and can look plausible even when the decision depends on something else. An intervention (changing only one factor) tests cause and effect.

**Aren't the pasted images unrealistic or out of distribution?**
The Waterbirds training set itself was built by pasting CUB birds onto Places backgrounds, so composites are close to the training distribution. I also used feathered masks, real photo backgrounds, 3 plates per type, and a grayscale control.

**Why use the logit difference instead of probability?**
Softmax saturates near 0 and 1, so large changes can look tiny (0.999 vs 0.99). The logit difference is linear and shows the size of the effect; score > 0 means waterbird.

**Why is "bird on grey" not a clean "bird only" test?**
An empty grey image already scores -6.8 (landbird), so grey is not neutral for this model. I therefore measure the bird's contribution relative to the empty grey image (bird evidence).

**Why did the gull stay wrong on the calm blue plate?**
That plate has blue colour but no wave texture; on its own it scores as land (-2.9). This shows the learned water cue is texture. The gull is correct on both textured water plates.

**How significant is 21 / 21?**
If the background had no effect, each bird would be equally likely to move up or down. 21 / 21 in the same direction has probability 0.5^21 ≈ 4.8 x 10^-7 (one-sided sign test).

**Why were some extra images relabelled?**
The DLBW / LLBW files show cormorants and a petrel / shearwater. Under the Waterbirds definition (seabirds and waterfowl) these are waterbirds, so I used species labels.

---

## Contribution statement line

**Member 4 (Areej):** Assignment 1, Task 2 controlled experiments (context ablation, background swap with 126 composites, dose-response, grayscale control; `m4_controlled_experiments.py`) and Task 3 diagnosis and verification (`task3_diagnosis.md`), combining the evidence of all members.
