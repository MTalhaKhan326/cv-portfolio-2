import json

import pandas as pd

from m3_load_models import BASE_DIR, MODELS_DIR

import matplotlib.pyplot as plt

RESULTS_DIR = BASE_DIR / "m3_results"

# Models we could not run on CPU -> take accuracy from Ismail's metrics.json.
# "same_as" = the model with the SAME architecture, whose measured MACs and params we reuse,
# so every model is counted with the same tool (ptflops).
ISMAIL_MODELS = {
    "FP16":                {"same_as": "Baseline",           "bytes_per_param": 2},
    "INT8_PTQ_sim_cal32":  {"same_as": "Baseline",           "bytes_per_param": 1},
    "INT8_PTQ_sim_cal128": {"same_as": "Baseline",           "bytes_per_param": 1},
    "Hybrid_w32_INT8":     {"same_as": "Distilled_w32_60ep", "bytes_per_param": 1},
}


def load_results():
    """Read the table from m3_evaluate_all.py and add Ismail's 4 models that we could not run."""
    df = pd.read_csv(RESULTS_DIR / "all_models.csv")
    df["precision"] = "FP32"
    df["source"] = "measured"

    extra_rows = []
    for name, info in ISMAIL_MODELS.items():
        metrics = json.loads((MODELS_DIR / name / "metrics.json").read_text())
        twin = df[df["name"] == info["same_as"]].iloc[0]          # same architecture, measured by us
        extra_rows.append({
            "name": name,
            "input_size": twin["input_size"],
            "accuracy": round(metrics["test_accuracy"] * 100, 2),
            "params": twin["params"],
            "size_kb": round(twin["params"] * info["bytes_per_param"] / 1024, 1),  # theoretical size
            "int8_size_kb": twin["int8_size_kb"],
            "macs_m": twin["macs_m"],                               # same architecture = same MACs
            "latency_ms": None,                                     # not measurable on our CPU
            "latency_std_ms": None,
            "fps": None,
            "precision": "FP16" if info["bytes_per_param"] == 2 else "INT8 (simulated)",
            "source": "accuracy from Ismail's metrics.json",
        })
    return pd.concat([df, pd.DataFrame(extra_rows)], ignore_index=True)

def method_of(name):
    """Which compression method a model belongs to (used for the colors)."""
    if name == "Baseline":
        return "Baseline"
    if "Pruned" in name:
        return "Pruning"
    if "Distilled" in name or "Hybrid" in name:
        return "Distillation"
    return "Quantization"


METHOD_COLORS = {"Baseline": "black", "Pruning": "tab:orange", "Distillation": "tab:green", "Quantization": "tab:blue"}
PRECISION_MARKERS = {"FP32": "o", "FP16": "s", "INT8 (simulated)": "^"}


def plot_tradeoff(df, out_path):
    """Two plots side by side: accuracy vs. MACs (compute) and accuracy vs. size (memory),
    with the device limits from the assignment as dashed lines."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    panels = [
        ("macs_m", "MACs per image (millions, log scale)",
         {"MAX78000 limit (50 MMAC)": 50, "Raspberry Pi 5 limit (500 MMAC)": 500}),
        ("size_kb", "Model size (KB, log scale)",
         {"MAX78000 weight memory (442 KB)": 442}),
    ]
    for ax, (x_col, x_label, limits) in zip(axes, panels):
        for _, row in df.iterrows():
            ax.scatter(row[x_col], row["accuracy"], s=70,
                       color=METHOD_COLORS[method_of(row["name"])],
                       marker=PRECISION_MARKERS[row["precision"]], edgecolor="white", zorder=3)
            ax.annotate(row["name"], (row[x_col], row["accuracy"]),
                        textcoords="offset points", xytext=(6, 4), fontsize=7)
        for label, value in limits.items():
            ax.axvline(value, color="grey", linestyle="--", linewidth=1)
            ax.text(value, 92.6, " " + label, rotation=90, fontsize=7, color="grey", va="bottom")
        ax.set_xscale("log")
        ax.set_xlabel(x_label)
        ax.set_ylabel("Test accuracy (%)")
        ax.set_ylim(92.5, 99)
        ax.grid(alpha=0.3)

    legend = [plt.Line2D([], [], marker="o", linestyle="", color=c, label=m) for m, c in METHOD_COLORS.items()]
    legend += [plt.Line2D([], [], marker=mk, linestyle="", color="grey", label=p) for p, mk in PRECISION_MARKERS.items()]
    axes[1].legend(handles=legend, fontsize=8, loc="lower right")
    fig.suptitle("Accuracy vs. efficiency of all compressed models (EuroSAT)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)

def pareto_models(df, cost_col):
    """Models that no other model beats: none is at least as accurate AND at least as cheap
    (and strictly better in one of the two)."""
    best = []
    for _, row in df.iterrows():
        beaten = (
            (df["accuracy"] >= row["accuracy"]) & (df[cost_col] <= row[cost_col])
            & ((df["accuracy"] > row["accuracy"]) | (df[cost_col] < row[cost_col]))
        ).any()
        if not beaten:
            best.append(row["name"])
    return best


def select_final_model(df, max_accuracy_drop=2.0, max_macs_m=500):
    """Selection rule: fits the compute budget, loses at most `max_accuracy_drop` points,
    and among those the smallest model."""
    baseline_acc = df.loc[df["name"] == "Baseline", "accuracy"].iloc[0]
    candidates = df[(df["macs_m"] <= max_macs_m) & (df["accuracy"] >= baseline_acc - max_accuracy_drop)]
    return candidates.sort_values(["size_kb", "accuracy"], ascending=[True, False])

if __name__ == "__main__":
    df = load_results()
    pd.set_option("display.width", 200)
    print(df[["name", "precision", "accuracy", "params", "size_kb", "macs_m", "latency_ms", "source"]])
    plot_tradeoff(df, RESULTS_DIR / "tradeoff.png")
    print("Saved plot to", RESULTS_DIR / "tradeoff.png")
    print("\nPareto-optimal (accuracy vs. MACs):", pareto_models(df, "macs_m"))
    print("Pareto-optimal (accuracy vs. size):", pareto_models(df, "size_kb"))

    candidates = select_final_model(df)
    print("\nCandidates (<= 500 MMAC, max 2 points accuracy loss), smallest first:")
    print(candidates[["name", "precision", "accuracy", "size_kb", "macs_m", "latency_ms"]].to_string(index=False))