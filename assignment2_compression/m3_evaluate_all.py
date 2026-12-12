import csv

from m3_load_models import BASE_DIR, MODELS_DIR, get_test_loader, load_baseline, load_compressed_model
from m3_metrics import measure_model

RESULTS_FILE = BASE_DIR / "m3_results" / "all_models.csv"


def main():
    baseline, checkpoint = load_baseline()
    rows = []

    # 1. The original model
    print("Measuring Baseline ...")
    rows.append(measure_model("Baseline", baseline, 224, get_test_loader(checkpoint, 224)))

    # 2. Every model in compressed_models/ (Ismail's + Krish's)
    for folder in sorted(p for p in MODELS_DIR.iterdir() if p.is_dir()):
        if folder.name == "FP16":
            print("Skipping FP16: far too slow on CPU (no FP16 hardware support)")
            continue
        result = load_compressed_model(folder)
        if result is None:          # e.g. simulated INT8 models
            continue
        model, input_size, _ = result
        print(f"Measuring {folder.name} ...")
        rows.append(measure_model(folder.name, model, input_size, get_test_loader(checkpoint, input_size)))

    # 3. Save all rows as one table
    RESULTS_FILE.parent.mkdir(exist_ok=True)
    with open(RESULTS_FILE, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    for r in rows:
        print(r)
    print("\nSaved", RESULTS_FILE)


if __name__ == "__main__":
    main()