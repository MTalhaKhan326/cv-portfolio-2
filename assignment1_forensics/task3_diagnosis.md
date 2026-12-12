# Assignment 1, Task 3: Diagnosis and Verification

Prepared by Member 4, using the results of all team members.

## Final diagnosis

> The model has learned a **shortcut**: it uses the **background type (land vs. water) as a strong cue for the class**, in addition to the bird itself. When bird and background "match" (waterbird on water, landbird on land), as in almost all training images, it is nearly always correct. When they do not match, as for the customer's gull and albatross photographed on land, the background signal can override a correct but weaker bird signal, and the model is confidently wrong (about 95% confidence).
>
> The model does not ignore the bird. It **combines** bird and background evidence, and on atypical images the background evidence is too strong.

## 1. Evidence from the team

| Method (member) | Type | Main finding | Supports H1? |
|---|---|---|---|
| Inspection of the 5 customer images (M1) | visual + logits | both errors are waterbirds on land backgrounds (P_water about 0.04 and 0.05); background and brightness vary together in this set, so it cannot separate H1 and H3 alone | yes |
| 16 coded natural images (M1) | controlled comparison | water vs. land moves the mean waterbird score by **10.95** logits, true class by **6.16**, bird colour only by **1.16**. Note: four images coded as landbirds are cormorants / petrels (waterbirds), so all water-background images are waterbirds and the 10.95 mixes background and class; the colour result (1.16) is unaffected | yes, but background and class are confounded; E2 separates them |
| Grad-CAM + gradient x input (M2) | visual XAI | attention is on the bird, but for waterbirds it spreads into the water | partly (shows where, not why) |
| SHAP + box shares (M3) | quantitative XAI | with rough boxes, background share is higher for "landbird" decisions (SHAP 35 to 40%) than for "waterbird" decisions (19 to 20%). Robustness check with exact bird masks: in **all 5** images about half or more of the positive SHAP evidence lies outside the bird (48 to 77%); the landbird / waterbird gap is mostly a box-size effect | yes (background is used in every image) |
| E1 Context ablation (M4) | intervention | background with **no bird** is classified as its own type in **19 / 21** images; customer images: same prediction as the original in **5 / 5** | yes |
| E2 Background swap (M4) | intervention | same bird pixels, different background: score higher on water for **21 / 21** birds (mean +5.5 logits, p = 4.8 x 10^-7); both customer errors become **correct** on textured water (open sea, lake) | yes, causal |
| E3 Dose-response (M4) | intervention | smooth, monotonic effect; gull flips at 20% water background, albatross at 40% | yes, graded |
| E4 Grayscale (M4) | control | 20 / 21 predictions unchanged: the cue is texture more than colour | rules out a pure colour rule |

The XAI methods (M2, M3) show **correlation** between attention and background. The interventions (M1, M4) show **causation**: changing only the background changes the decision. Both kinds of evidence point to the same conclusion.

## 2. Hypotheses: supported or rejected

The three hypotheses are the ones Member 1 (Muhammad Ismail Raza) formulated in Task 1. Two further alternative explanations (A1, A2) were tested to rule out other readings of the evidence.

| Hypothesis (Task 1) | Verdict | Deciding evidence |
|---|---|---|
| **H1 Background shortcut:** the model uses the background (land / water) as a cue for the class | **Supported** | E2: 21 / 21 birds shift towards waterbird on water, with identical bird pixels (p = 4.8 x 10^-7); E1: background alone gives its own class in 19 / 21; SHAP: about half or more of the positive evidence lies outside the bird in all 5 customer images; M1: large score difference between water and land images (10.95, partly confounded with class) |
| **H2 Biased training and test data:** the shortcut was learned because bird type and background are correlated in the data, and the internal test set shares this correlation | **Supported** (indirectly: the internal test split was not available to us) | Waterbirds training split: about 95% of images have the matching background (section 3); E2 group accuracy 98% on typical vs. 67% on atypical images; 0.95 x 98% + 0.05 x 67% ≈ 97%, close to the reported 98 to 99%; the checkpoint was trained with plain ERM on that split |
| **H3 Bird appearance:** the model decides by bird brightness / colour (light bird = waterbird) | **Rejected as main cause** | M1: bird colour moves the score by only 1.16 logits; E2: background alone shifts the same bird by 5.5 logits on average; E4: removing all colour changes 1 of 21 predictions; dark birds on water (cormorants) are classified correctly |

| Alternative explanation (additional check) | Verdict | Deciding evidence |
|---|---|---|
| **A1** The model ignores the bird completely | **Rejected** | E1: bird evidence points to the true class in 19 / 21; Grad-CAM and SHAP put most evidence on the bird; tern and pelican stay "waterbird" on every land plate |
| **A2** The errors come from the bird images themselves (pose, blur, unusual species) | **Rejected** | E2: the **identical** gull and albatross pixels are classified correctly on textured water (gull 2 / 3, albatross 3 / 3 water plates), so the model can recognise them |

Refined conclusion: decision ≈ bird evidence + background evidence. For the gull: bird evidence +5.2, its land background alone -5.0, original image -3.1 (wrong). On open sea the same bird scores +4.6 (correct).

## 3. Why the internal evaluation was so high (H2)

1. **The training data contains the correlation.** The checkpoint was trained with plain ERM on the Waterbirds training split. In that split about **95%** of the birds sit on the "matching" background: 3,498 landbirds on land, 1,057 waterbirds on water, but only 184 landbirds on water and 56 waterbirds on land (Sagawa et al., 2020). A rule like "water background = waterbird" is already 95% correct, and it is easier to learn than fine bird features, so ERM uses it.
2. **The internal test data has the same correlation.** If the test images come from the same distribution, about 95% of them are "typical" images where the shortcut gives the right answer. Per-class accuracy hides this too: most landbirds in the test set are on land and most waterbirds are on water.
3. **The numbers fit our measurements.** E2 gives about 98% accuracy on typical images (62 of 63) and 67% on atypical images. With a 95 / 5 mix this gives 0.95 x 0.98 + 0.05 x 0.67 ≈ **97%** overall, close to the reported 98 to 99%. The weakness is real but almost invisible in an average over a biased test set.
4. **The customer's data does not have the correlation.** Real waterbirds are often photographed on land (nests, beaches, flying over coastal land), like 2 of the customer's 4 waterbirds. These atypical cases are exactly the minority groups that were rare during training and testing.

**Lesson:** average or per-class accuracy on an i.i.d. test set is not enough when a spurious feature is correlated with the label. The model should be evaluated **per group** (class x background), and the **worst-group accuracy** should be reported.

## 4. Recommendation for the colleagues (outlook, not part of the analysis)

* Report worst-group accuracy on a background-balanced test set before deployment.
* Fixes to try: group-balanced resampling or reweighting, Group DRO (Sagawa et al., 2020), retraining only the last layer on balanced data (DFR, Kirichenko et al., 2023), or augmenting the data with background swaps as in E2.

## References

* S. Sagawa, P. W. Koh, T. B. Hashimoto, P. Liang. *Distributionally Robust Neural Networks for Group Shifts.* ICLR 2020 (Waterbirds dataset).
* P. Kirichenko, P. Izmailov, A. G. Wilson. *Last Layer Re-Training is Sufficient for Robustness to Spurious Correlations.* ICLR 2023.
