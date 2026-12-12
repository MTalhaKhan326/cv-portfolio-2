import io

import torch

import time
import statistics

from m3_load_models import MODELS_DIR, load_baseline, load_compressed_model

from ptflops import get_model_complexity_info

from m3_load_models import quick_accuracy

torch.set_num_threads(4)   # fixed CPU threads for fair, repeatable timing (Raspberry Pi 5 has 4 cores)

def count_params(model):
    """Total number of parameters (weights) in the model."""
    return sum(p.numel() for p in model.parameters())


def model_size_kb(model):
    """Real size of the model in KB: save the weights into memory and count the bytes."""
    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    return buffer.getbuffer().nbytes / 1024


def analytic_size_kb(params, bytes_per_param):
    """Theoretical size in KB: 4 bytes per weight for FP32, 2 for FP16, 1 for INT8."""
    return params * bytes_per_param / 1024

def count_macs(model, input_size):
    """MACs per image (multiply-accumulate operations), counted with ptflops like in the course exercise."""
    macs, _ = get_model_complexity_info(
        model, (3, input_size, input_size),
        as_strings=False, print_per_layer_stat=False, verbose=False,
    )
    return macs

@torch.no_grad()
def measure_latency(model, input_size, warmup=10, runs=100):
    """Time for ONE image (batch size 1) in milliseconds: returns (mean, standard deviation)."""
    model.eval()
    dtype = next(model.parameters()).dtype
    x = torch.randn(1, 3, input_size, input_size, dtype=dtype)

    for _ in range(warmup):            # warm-up: first runs are always slower
        model(x)

    times = []
    for _ in range(runs):
        start = time.perf_counter()
        model(x)
        times.append((time.perf_counter() - start) * 1000)
    return statistics.mean(times), statistics.stdev(times)


def measure_model(name, model, input_size, test_loader):
    """All metrics for one model, returned as one dictionary (= one row of the final table)."""
    params = count_params(model)
    mean_ms, std_ms = measure_latency(model, input_size)
    return {
        "name": name,
        "input_size": input_size,
        "accuracy": round(quick_accuracy(model, test_loader), 2),
        "params": params,
        "size_kb": round(model_size_kb(model), 1),
        "int8_size_kb": round(analytic_size_kb(params, 1), 1),
        "macs_m": round(count_macs(model, input_size) / 1e6, 1),
        "latency_ms": round(mean_ms, 2),
        "latency_std_ms": round(std_ms, 2),
        "fps": round(1000 / mean_ms, 1),
    }


if __name__ == "__main__":
    baseline, _ = load_baseline()
    pruned, _, _ = load_compressed_model(MODELS_DIR / "Pruned_structured_50")
    student, student_size, _ = load_compressed_model(MODELS_DIR / "Distilled_w32_60ep")

    for name, model, size in [("Baseline", baseline, 224),
                              ("Pruned_structured_50", pruned, 224),
                              ("Distilled_w32_60ep", student, student_size)]:
        mean_ms, std_ms = measure_latency(model, size)
        print(f"{name}: params={count_params(model):,}  MACs={count_macs(model, size) / 1e6:,.0f} M  "
              f"latency={mean_ms:.2f} ± {std_ms:.2f} ms  ({1000 / mean_ms:.0f} FPS)")