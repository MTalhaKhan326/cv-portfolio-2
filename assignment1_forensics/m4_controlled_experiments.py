"""Assignment 1, Member 4: controlled input experiments for the Waterbirds model.

The earlier analyses (Member 1: inspection, Member 2: Grad-CAM, Member 3: SHAP)
show WHERE the model looks. This script tests WHAT the model needs by changing
the input on purpose and measuring how the prediction moves.

Experiments
    E1  Context ablation   bird only (background removed) vs. background only (bird removed)
    E2  Background swap    every bird is pasted onto clean land and clean water backgrounds
    E3  Dose-response      the background is blended step by step from its own to the opposite type
    E4  Colour control     the whole image is converted to grayscale

Measured quantity
    score = logit(waterbird) - logit(landbird)
    score > 0 means the model predicts "waterbird". The score is used instead of the
    softmax probability because it is linear and does not saturate near 0 or 1.

Run from assignment1_forensics/:
    python m4_controlled_experiments.py
All figures and tables are written to m4_experiment_outputs/.
"""

from __future__ import annotations

import json
from math import comb
from dataclasses import dataclass
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torchvision import transforms

from waterbirds_model import CLASS_NAMES, load_model

# --------------------------------------------------------------------------------------
# Configuration
# --------------------------------------------------------------------------------------
HERE = Path(__file__).resolve().parent
CHECKPOINT = HERE / "waterbirds_erm_resnet18_biased.pt"
IMAGE_DIR = HERE / "images"
OUT_DIR = HERE / "m4_experiment_outputs"
DEVICE = torch.device("cpu")
SIZE = 224
SEED = 42

LAND, WATER = "land", "water"
NEUTRAL_RGB = (124, 116, 104)  # ImageNet mean colour, i.e. "no information" after normalisation

# Same preprocessing as the rest of the team (Resize 256, CenterCrop 224, ImageNet norm).
CROP = transforms.Compose([transforms.Resize(256), transforms.CenterCrop(SIZE)])
TO_TENSOR = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


@dataclass(frozen=True)
class Sample:
    """One test image with its ground truth, its background type and a rough bird box.

    The box (x0, y0, x1, y1) is in the 224x224 crop and only initialises GrabCut;
    the final bird mask comes from GrabCut, not from the box.
    """

    file: str
    label: int          # 0 = landbird, 1 = waterbird (by species)
    background: str     # LAND or WATER, as seen in the image
    box: tuple[int, int, int, int]
    customer: bool      # True for the 5 images provided by the customer

    @property
    def name(self) -> str:
        return Path(self.file).stem.split("_0")[0]


# Customer images (labels from the assignment) plus the team's 16 extra images.
# Extra-image labels follow the species: cormorants (DLBW*), petrels/shearwaters (LLBW*)
# and coots (DWBL*) are waterbirds even though some file codes say otherwise.
SAMPLES = [
    Sample("Cape_May_Warbler_0048_162915.jpg", 0, LAND, (25, 50, 224, 165), True),
    Sample("Common_Tern_0067_149540.jpg", 1, WATER, (10, 5, 200, 185), True),
    Sample("Slaty_Backed_Gull_0079_796020.jpg", 1, LAND, (85, 40, 224, 195), True),
    Sample("Sooty_Albatross_0036_796387.jpg", 1, LAND, (30, 15, 200, 195), True),
    Sample("White_Pelican_0076_96427.jpg", 1, WATER, (0, 15, 224, 136), True),
    Sample("extra_images/DLBL1.jpg", 0, LAND, (35, 0, 215, 224), False),
    Sample("extra_images/DLBL2.jpg", 0, LAND, (5, 10, 215, 222), False),
    Sample("extra_images/DLBW1.jpg", 1, WATER, (70, 60, 185, 205), False),
    Sample("extra_images/DLBW2.jpg", 1, WATER, (50, 30, 205, 200), False),
    Sample("extra_images/DWBL1.jpg", 1, LAND, (20, 35, 215, 212), False),
    Sample("extra_images/DWBL2.jpg", 1, LAND, (70, 55, 224, 224), False),
    Sample("extra_images/DWBW1.jpg", 1, WATER, (0, 25, 224, 200), False),
    Sample("extra_images/DWBW2.jpg", 1, WATER, (0, 50, 215, 190), False),
    Sample("extra_images/LLBL1.jpg", 0, LAND, (80, 35, 212, 178), False),
    Sample("extra_images/LLBL2.jpg", 0, LAND, (40, 40, 224, 205), False),
    Sample("extra_images/LLBW1.jpg", 1, WATER, (85, 40, 197, 152), False),
    Sample("extra_images/LLBW2.jpg", 1, WATER, (45, 40, 172, 178), False),
    Sample("extra_images/WWBL1.jpg", 1, LAND, (0, 15, 122, 224), False),
    Sample("extra_images/WWBL2.jpg", 1, LAND, (0, 10, 168, 224), False),
    Sample("extra_images/WWBW1.jpg", 1, WATER, (70, 0, 200, 224), False),
    Sample("extra_images/WWBW2.jpg", 1, WATER, (75, 40, 224, 138), False),
]

# Clean background plates for E2/E3. Each plate is a bird-free strip of one of the
# team's photos (x0, y0, x1, y1 in the 224x224 crop), mirror-tiled to 224x224.
# Mirror tiling keeps the real texture and avoids inpainting artefacts.
PLATE_SOURCES = {
    "land_A (blurred forest)": ("Slaty_Backed_Gull_0079_796020.jpg", (0, 150, 105, 224)),
    "land_B (foliage)": ("extra_images/LLBL1.jpg", (0, 0, 52, 224)),
    "land_C (grass)": ("extra_images/DWBL1.jpg", (0, 0, 150, 40)),
    "water_A (open sea)": ("extra_images/LLBW1.jpg", (0, 166, 224, 224)),
    "water_B (lake ripples)": ("extra_images/WWBW2.jpg", (0, 150, 170, 224)),
    "water_C (calm blue)": ("extra_images/DWBW2.jpg", (0, 0, 95, 70)),
}


# --------------------------------------------------------------------------------------
# Image helpers
# --------------------------------------------------------------------------------------
def load_crop(sample: Sample) -> np.ndarray:
    """224x224 RGB uint8 crop, exactly what the model sees."""
    return np.asarray(CROP(Image.open(IMAGE_DIR / sample.file).convert("RGB")))


def bird_mask(image: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    """Foreground (bird) mask with GrabCut, initialised from the rough box. Returns float32 in [0, 1]."""
    x0, y0, x1, y1 = box
    x0, y0 = max(x0, 1), max(y0, 1)
    x1, y1 = min(x1, SIZE - 1), min(y1, SIZE - 1)
    mask = np.zeros(image.shape[:2], np.uint8)
    bgd, fgd = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    cv2.setRNGSeed(SEED)
    cv2.grabCut(cv2.cvtColor(image, cv2.COLOR_RGB2BGR), mask, (x0, y0, x1 - x0, y1 - y0),
                bgd, fgd, 8, cv2.GC_INIT_WITH_RECT)
    fg = np.isin(mask, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
    # keep the largest connected parts (drops small background specks)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(fg)
    if n > 1:
        keep = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= 0.15 * stats[1:, cv2.CC_STAT_AREA].max()]
        fg = np.isin(labels, keep).astype(np.uint8)
    return fg.astype(np.float32)


def soften(mask: np.ndarray, sigma: float = 1.5) -> np.ndarray:
    """Feathered edge so pasted birds do not have a hard cut-out border."""
    return np.clip(cv2.GaussianBlur(mask, (0, 0), sigma), 0, 1)


def composite(fg: np.ndarray, bg: np.ndarray, mask: np.ndarray) -> np.ndarray:
    alpha = soften(mask)[..., None]
    return (alpha * fg + (1 - alpha) * bg).round().astype(np.uint8)


def remove_bird(image: np.ndarray, mask: np.ndarray, grow: int = 9) -> np.ndarray:
    """Background only: fill the (slightly enlarged) bird area by inpainting from its surroundings."""
    hole = cv2.dilate(mask.astype(np.uint8), np.ones((grow, grow), np.uint8))
    return cv2.inpaint(image, hole, 15, cv2.INPAINT_TELEA)


def make_plate(file: str, region: tuple[int, int, int, int]) -> np.ndarray:
    """Bird-free background: crop a clean strip and mirror-tile it to 224x224."""
    x0, y0, x1, y1 = region
    strip = np.asarray(CROP(Image.open(IMAGE_DIR / file).convert("RGB")))[y0:y1, x0:x1]
    reps_y, reps_x = -(-SIZE // strip.shape[0]), -(-SIZE // strip.shape[1])
    rows = [strip if i % 2 == 0 else strip[::-1] for i in range(reps_y)]
    col = np.concatenate(rows, axis=0)
    cols = [col if j % 2 == 0 else col[:, ::-1] for j in range(reps_x)]
    return np.ascontiguousarray(np.concatenate(cols, axis=1)[:SIZE, :SIZE])


def neutral_fill(image: np.ndarray, keep: np.ndarray) -> np.ndarray:
    """Replace everything outside `keep` by the neutral ImageNet mean colour."""
    grey = np.empty_like(image)
    grey[:] = NEUTRAL_RGB
    return composite(image, grey, keep)


# --------------------------------------------------------------------------------------
# Model helpers
# --------------------------------------------------------------------------------------
@torch.no_grad()
def scores(model: torch.nn.Module, images: list[np.ndarray]) -> np.ndarray:
    """Waterbird score (logit_water - logit_land) for a list of 224x224 RGB images."""
    batch = torch.stack([TO_TENSOR(Image.fromarray(im)) for im in images]).to(DEVICE)
    logits = model(batch).cpu().numpy()
    return logits[:, 1] - logits[:, 0]


def prob_water(score: np.ndarray | float) -> np.ndarray:
    return 1 / (1 + np.exp(-np.asarray(score)))


def pred_name(score: float) -> str:
    return CLASS_NAMES[int(score > 0)]


# --------------------------------------------------------------------------------------
# Experiments
# --------------------------------------------------------------------------------------
def grey_image() -> np.ndarray:
    grey = np.empty((SIZE, SIZE, 3), np.uint8)
    grey[:] = NEUTRAL_RGB
    return grey


def e1_context_ablation(model, data) -> pd.DataFrame:
    """E1: keep only the bird, or only the background, and compare with the original.

    A completely grey image is NOT neutral for this model (it scores clearly "landbird"),
    so the bird's own contribution is measured relative to the empty grey image:
        bird_evidence = score(bird on grey) - score(empty grey)
    """
    grey_score = float(scores(model, [grey_image()])[0])
    rows = []
    for s, img, m in data:
        variants = {
            "original": img,
            "bird_only": neutral_fill(img, m),
            "background_only_inpaint": remove_bird(img, m),
            "background_only_grey": neutral_fill(img, 1 - cv2.dilate(m, np.ones((9, 9), np.uint8))),
        }
        sc = scores(model, list(variants.values()))
        row = dict(image=s.name, customer=s.customer, truth=CLASS_NAMES[s.label],
                   background=s.background, bird_area=round(float(m.mean()), 3))
        for key, v in zip(variants, sc):
            row[f"score_{key}"] = round(float(v), 2)
            row[f"pred_{key}"] = pred_name(v)
        row["score_empty_grey"] = round(grey_score, 2)
        row["bird_evidence"] = round(float(sc[1]) - grey_score, 2)
        row["bird_evidence_points_to"] = pred_name(float(sc[1]) - grey_score)
        rows.append(row)
    return pd.DataFrame(rows)


def e2_background_swap(model, data, plates) -> pd.DataFrame:
    """E2: paste every bird at its original position onto 3 land and 3 water plates."""
    rows = []
    for s, img, m in data:
        comps = [composite(img, plate, m) for plate in plates.values()]
        sc = scores(model, comps)
        for (plate_name, _), v in zip(plates.items(), sc):
            rows.append(dict(image=s.name, customer=s.customer, truth=CLASS_NAMES[s.label],
                             own_background=s.background, plate=plate_name,
                             plate_type=WATER if plate_name.startswith("water") else LAND,
                             score=round(float(v), 2), pred=pred_name(v)))
    return pd.DataFrame(rows)


def e3_dose_response(model, data, plates, steps=np.linspace(0, 1, 11)) -> pd.DataFrame:
    """E3: blend the image's own background towards the OPPOSITE background type, bird untouched."""
    rows = []
    for s, img, m in data:
        target = plates["water_A (open sea)"] if s.background == LAND else plates["land_B (foliage)"]
        own_bg = img.astype(np.float32)
        imgs = []
        for t in steps:
            bg = ((1 - t) * own_bg + t * target.astype(np.float32)).round().astype(np.uint8)
            imgs.append(composite(img, bg, m))
        sc = scores(model, imgs)
        for t, v in zip(steps, sc):
            rows.append(dict(image=s.name, customer=s.customer, truth=CLASS_NAMES[s.label],
                             direction=f"{s.background}->{WATER if s.background == LAND else LAND}",
                             blend=round(float(t), 2), score=round(float(v), 2)))
    return pd.DataFrame(rows)


def e4_grayscale(model, data) -> pd.DataFrame:
    """E4: remove all colour information (blue water, green vegetation)."""
    rows = []
    for s, img, m in data:
        grey = np.repeat(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)[..., None], 3, axis=2)
        sc = scores(model, [img, grey])
        rows.append(dict(image=s.name, customer=s.customer, truth=CLASS_NAMES[s.label],
                         background=s.background, score_original=round(float(sc[0]), 2),
                         score_grayscale=round(float(sc[1]), 2), pred_original=pred_name(sc[0]),
                         pred_grayscale=pred_name(sc[1])))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------------------
# Figures
# --------------------------------------------------------------------------------------
def _score_title(name: str, score: float) -> str:
    return f"{name}\n{pred_name(score)}  (P_water={prob_water(score):.2f})"


def fig_masks(data, path):
    n = len(data)
    cols = 7
    rows = -(-n // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(2.4 * cols, 2.5 * rows))
    for ax in axes.flat:
        ax.axis("off")
    for ax, (s, img, m) in zip(axes.flat, data):
        overlay = img.copy()
        overlay[m < 0.5] = (overlay[m < 0.5] * 0.3).astype(np.uint8)
        ax.imshow(overlay)
        ax.set_title(s.name, fontsize=8)
    fig.suptitle("Bird masks used in all experiments (GrabCut, background darkened)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_e1_examples(model, data, path):
    picks = [d for d in data if d[0].customer]
    fig, axes = plt.subplots(len(picks), 3, figsize=(8.4, 2.9 * len(picks)))
    for r, (s, img, m) in enumerate(picks):
        ims = [img, neutral_fill(img, m), remove_bird(img, m)]
        labels = ["original", "bird only", "background only"]
        for c, (im, lab, sc) in enumerate(zip(ims, labels, scores(model, ims))):
            ax = axes[r, c]
            ax.imshow(im)
            ax.axis("off")
            wrong = (sc > 0) != bool(s.label) if c < 2 else False
            ax.set_title(_score_title(f"{s.name}: {lab}", sc), fontsize=8,
                         color="#c0392b" if wrong else "black")
    fig.suptitle("E1 Context ablation on the customer images (truth: Warbler = landbird, others = waterbird)",
                 fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def fig_e1_summary(df, path):
    order = ["original", "bird_only", "background_only_inpaint"]
    labels = ["original", "bird only", "background only"]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, bg in zip(axes, [LAND, WATER]):
        sub = df[df.background == bg]
        for _, r in sub.iterrows():
            ys = [r[f"score_{k}"] for k in order]
            ax.plot(range(3), ys, marker="o", alpha=0.75,
                    color="#264fa8" if r.truth == "waterbird" else "#2a9d8f",
                    lw=2.5 if r.customer else 1)
        ax.axhline(0, color="grey", lw=1, ls="--")
        ax.set_xticks(range(3), labels)
        ax.set_title(f"Images with {bg} background (n={len(sub)})")
    axes[0].set_ylabel("waterbird score  (logit_w - logit_l)\n> 0 = predicted waterbird")
    axes[1].plot([], [], color="#264fa8", label="true waterbird")
    axes[1].plot([], [], color="#2a9d8f", label="true landbird")
    axes[1].plot([], [], color="black", lw=2.5, label="customer image")
    axes[1].legend(loc="lower left", fontsize=8)
    bg_class = df.background.map({LAND: "landbird", WATER: "waterbird"})
    hits = int((df.pred_background_only_inpaint == bg_class).sum())
    fig.suptitle(f"E1: with the bird removed, the prediction follows the background type in {hits} of {len(df)} images")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def fig_e2_grid(model, data, plates, path):
    picks = [d for d in data if d[0].customer]
    names = list(plates)
    fig, axes = plt.subplots(len(picks), len(names) + 1, figsize=(2.5 * (len(names) + 1), 2.7 * len(picks)))
    for r, (s, img, m) in enumerate(picks):
        ims = [img] + [composite(img, p, m) for p in plates.values()]
        for c, (im, sc) in enumerate(zip(ims, scores(model, ims))):
            ax = axes[r, c]
            ax.imshow(im)
            ax.axis("off")
            head = "original" if c == 0 else names[c - 1]
            wrong = (sc > 0) != bool(s.label)
            ax.set_title(_score_title(f"{s.name} | {head}", sc), fontsize=7,
                         color="#c0392b" if wrong else "black")
    fig.suptitle("E2 Background swap: same bird pixels, different background (red title = wrong)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_e2_summary(df, path):
    pivot = df.groupby(["image", "plate_type"]).score.mean().unstack()
    meta = df.drop_duplicates("image").set_index("image")
    pivot = pivot.loc[meta.sort_values(["truth", "customer"]).index]
    fig, ax = plt.subplots(figsize=(10, 4.6))
    x = np.arange(len(pivot))
    for i, name in enumerate(pivot.index):
        ax.plot([i, i], [pivot.loc[name, LAND], pivot.loc[name, WATER]], color="#bbb", lw=2, zorder=1)
    ax.scatter(x, pivot[LAND], color="#8c6d31", label="on land plates", zorder=2)
    ax.scatter(x, pivot[WATER], color="#1f77b4", label="on water plates", zorder=2)
    ax.axhline(0, color="grey", ls="--", lw=1)
    labels = [f"{n}{' *' if meta.loc[n, 'customer'] else ''}\n({'WB' if meta.loc[n, 'truth'] == 'waterbird' else 'LB'})"
              for n in pivot.index]
    ax.set_xticks(x, labels, rotation=60, fontsize=7)
    ax.set_ylabel("mean waterbird score over 3 plates")
    ax.legend()
    ax.set_title("E2: all 21 birds score higher on water than on land backgrounds (* = customer image, WB/LB = truth)", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def fig_e3(df, path):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for (name, direction), g in df.groupby(["image", "direction"]):
        cust = g.customer.iloc[0]
        ax.plot(g.blend, g.score, color="#1f77b4" if direction.endswith(WATER) else "#8c6d31",
                lw=2.5 if cust else 0.8, alpha=1 if cust else 0.45)
        if cust:
            offset = {"Common_Tern": 6, "Slaty_Backed_Gull": -6}.get(name, 0)
            ax.annotate(name.replace("_", " "), (1.0, g.score.iloc[-1]), fontsize=7,
                        xytext=(4, offset), textcoords="offset points", va="center")
    ax.axhline(0, color="grey", ls="--", lw=1)
    ax.plot([], [], color="#1f77b4", label="own land background -> water")
    ax.plot([], [], color="#8c6d31", label="own water background -> land")
    ax.plot([], [], color="black", lw=2.5, label="customer image (thin = extra image)")
    ax.set_xlabel("blend factor of the new background (bird pixels unchanged)")
    ax.set_ylabel("waterbird score")
    ax.set_xlim(0, 1.25)
    ax.set_xticks(np.linspace(0, 1, 6))
    ax.legend(fontsize=8, loc="lower right", framealpha=0.95)
    ax.set_title("E3 Dose-response: the decision moves smoothly with the amount of background change")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def group_table(e2: pd.DataFrame) -> pd.DataFrame:
    """Accuracy per (true class x background type), the same 4 groups as in the Waterbirds benchmark."""
    t = e2.assign(correct=e2.pred == e2.truth).groupby(["truth", "plate_type"]).agg(
        n=("correct", "size"), accuracy=("correct", "mean"), mean_score=("score", "mean")).reset_index()
    t["group"] = np.where((t.truth == "waterbird") == (t.plate_type == WATER), "majority (typical)", "minority (atypical)")
    return t.round(3)


def fig_groups(t: pd.DataFrame, path):
    grid = t.pivot(index="truth", columns="plate_type", values="accuracy").loc[["landbird", "waterbird"], [LAND, WATER]]
    n = t.pivot(index="truth", columns="plate_type", values="n").loc[grid.index, grid.columns]
    fig, ax = plt.subplots(figsize=(5.4, 4.2))
    im = ax.imshow(grid.values, cmap="RdYlGn", vmin=0.4, vmax=1)
    for i in range(2):
        for j in range(2):
            typical = (i == 1) == (j == 1)
            ax.text(j, i, f"{grid.values[i, j]:.0%}\n(n={n.values[i, j]})\n{'typical' if typical else 'ATYPICAL'}",
                    ha="center", va="center", fontsize=11, fontweight="bold" if not typical else "normal")
    ax.set_xticks([0, 1], ["land background", "water background"])
    ax.set_yticks([0, 1], ["true landbird", "true waterbird"])
    ax.set_title("E2 accuracy per group (same bird pixels,\nonly the background differs)", fontsize=10)
    fig.colorbar(im, ax=ax, fraction=0.046, label="accuracy")
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


# --------------------------------------------------------------------------------------
# Main
# --------------------------------------------------------------------------------------
def main() -> None:
    torch.manual_seed(SEED)
    OUT_DIR.mkdir(exist_ok=True)
    model = load_model(CHECKPOINT, DEVICE)

    data = []
    for s in SAMPLES:
        img = load_crop(s)
        data.append((s, img, bird_mask(img, s.box)))

    plates = {name: make_plate(file, region) for name, (file, region) in PLATE_SOURCES.items()}

    fig_masks(data, OUT_DIR / "m4_masks_check.png")
    fig, axes = plt.subplots(1, len(plates), figsize=(3 * len(plates), 3.2))
    for ax, (n, p) in zip(axes, plates.items()):
        ax.imshow(p)
        ax.set_title(f"{n}\nscore={scores(model, [p])[0]:+.2f}", fontsize=8)
        ax.axis("off")
    fig.suptitle("Bird-free background plates used in E2/E3 (score = model output on the empty plate)", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "m4_background_plates.png", dpi=120)
    plt.close(fig)

    e1 = e1_context_ablation(model, data)
    e2 = e2_background_swap(model, data, plates)
    e3 = e3_dose_response(model, data, plates)
    e4 = e4_grayscale(model, data)
    for name, df in [("e1_context_ablation", e1), ("e2_background_swap", e2),
                     ("e3_dose_response", e3), ("e4_grayscale", e4)]:
        df.to_csv(OUT_DIR / f"m4_{name}.csv", index=False)

    fig_e1_examples(model, data, OUT_DIR / "m4_e1_customer_examples.png")
    fig_e1_summary(e1, OUT_DIR / "m4_e1_summary.png")
    fig_e2_grid(model, data, plates, OUT_DIR / "m4_e2_customer_grid.png")
    fig_e2_summary(e2, OUT_DIR / "m4_e2_summary.png")
    fig_e3(e3, OUT_DIR / "m4_e3_dose_response.png")
    groups = group_table(e2)
    groups.to_csv(OUT_DIR / "m4_e2_group_accuracy.csv", index=False)
    fig_groups(groups, OUT_DIR / "m4_e2_group_accuracy.png")

    # ---- headline numbers -----------------------------------------------------------
    def agree(pred_col, ref):  # share of predictions that equal a reference column
        return float((pred_col == ref).mean())

    bg_class = e1.background.map({LAND: "landbird", WATER: "waterbird"})
    swap_pivot = e2.groupby(["image", "plate_type"]).score.mean().unstack()
    summary = {
        "n_images": len(e1),
        "E0_original_accuracy": agree(e1.pred_original, e1.truth),
        "E0_original_agrees_with_background_class": agree(e1.pred_original, bg_class),
        "E1_bird_only_accuracy": agree(e1.pred_bird_only, e1.truth),
        "E1_background_only_inpaint_agrees_with_original_pred": agree(e1.pred_background_only_inpaint, e1.pred_original),
        "E1_background_only_grey_agrees_with_original_pred": agree(e1.pred_background_only_grey, e1.pred_original),
        "E1_mean_abs_score_original": float(e1.score_original.abs().mean()),
        "E1_mean_abs_score_bird_only": float(e1.score_bird_only.abs().mean()),
        "E1_mean_abs_score_background_only": float(e1.score_background_only_inpaint.abs().mean()),
        "E2_n_composites": len(e2),
        "E2_pred_follows_plate_type": agree(e2.pred, e2.plate_type.map({LAND: "landbird", WATER: "waterbird"})),
        "E2_accuracy_on_water_plates": agree(e2[e2.plate_type == WATER].pred, e2[e2.plate_type == WATER].truth),
        "E2_accuracy_on_land_plates": agree(e2[e2.plate_type == LAND].pred, e2[e2.plate_type == LAND].truth),
        "E2_mean_score_shift_land_to_water": float((swap_pivot[WATER] - swap_pivot[LAND]).mean()),
        "E2_min_score_shift_land_to_water": float((swap_pivot[WATER] - swap_pivot[LAND]).min()),
        "E2_birds_with_positive_shift": int(((swap_pivot[WATER] - swap_pivot[LAND]) > 0).sum()),
        "E3_flip_rate_at_full_blend": float(
            (e3[e3.blend == 1].set_index("image").score.gt(0)
             != e3[e3.blend == 0].set_index("image").score.gt(0)).mean()),
        "E4_grayscale_accuracy": agree(e4.pred_grayscale, e4.truth),
        "E4_grayscale_pred_unchanged": agree(e4.pred_grayscale, e4.pred_original),
        "E4_mean_abs_score_change": float((e4.score_grayscale - e4.score_original).abs().mean()),
    }
    # customer-only versions of the key numbers
    c1, c2 = e1[e1.customer], e2[e2.customer]
    summary.update({
        "customer_E1_bird_only_accuracy": agree(c1.pred_bird_only, c1.truth),
        "customer_E1_background_only_agrees_with_original_pred": agree(c1.pred_background_only_inpaint, c1.pred_original),
        "customer_E2_pred_follows_plate_type": agree(c2.pred, c2.plate_type.map({LAND: "landbird", WATER: "waterbird"})),
        "customer_E2_accuracy_on_water_plates": agree(c2[c2.plate_type == WATER].pred, c2[c2.plate_type == WATER].truth),
        "customer_E2_accuracy_on_land_plates": agree(c2[c2.plate_type == LAND].pred, c2[c2.plate_type == LAND].truth),
    })
    shifts = (swap_pivot[WATER] - swap_pivot[LAND]).to_numpy()
    n_pos = int((shifts > 0).sum())
    sign_test_p = sum(comb(len(shifts), k) for k in range(n_pos, len(shifts) + 1)) / 2 ** len(shifts)
    summary.update({
        "E1_empty_grey_score": float(e1.score_empty_grey.iloc[0]),
        "E1_background_only_inpaint_equals_background_class": agree(e1.pred_background_only_inpaint, bg_class),
        "E1_background_only_grey_equals_background_class": agree(e1.pred_background_only_grey, bg_class),
        "E1_bird_evidence_points_to_truth": agree(e1.bird_evidence_points_to, e1.truth),
        "E2_sign_test_p_one_sided": sign_test_p,
        "E2_group_accuracy": {f"{r.truth} on {r.plate_type}": float(r.accuracy) for r in groups.itertuples()},
        "E2_accuracy_per_plate": {k: agree(g.pred, g.truth) for k, g in e2.groupby("plate")},
        "E2_mean_score_per_plate": {k: float(g.score.mean()) for k, g in e2.groupby("plate")},
        "E3_customer_blend_at_first_flip": {
            n: (float(g[(g.score > 0) != (g.score.iloc[0] > 0)].blend.min())
                if ((g.score > 0) != (g.score.iloc[0] > 0)).any() else None)
            for n, g in e3[e3.customer].groupby("image")},
    })

    def _round(v):
        if isinstance(v, dict):
            return {k: _round(x) for k, x in v.items()}
        return round(v, 3) if isinstance(v, float) and abs(v) > 1e-3 else v

    summary = {k: _round(v) for k, v in summary.items()}
    (OUT_DIR / "m4_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
