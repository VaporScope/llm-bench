"""Compare speed and VRAM use of FP16 vs 4-bit Mistral 7B with llama.cpp."""
import json
import subprocess
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # save charts to a file, no window needed
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
BENCH = Path.home() / "llama.cpp/build/bin/llama-bench"
MODELS = {
    "FP16": HERE / "models/Mistral-7B-Instruct-v0.3.fp16.gguf",
    "4-bit (Q4_K_M)": HERE / "models/Mistral-7B-Instruct-v0.3.Q4_K_M.gguf",
}


def vram_used_mib():
    """Ask the NVIDIA driver how much GPU memory is in use right now (first GPU)."""
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
        text=True,
    )
    return int(out.splitlines()[0])


def run(model):
    """Benchmark one model while recording the highest VRAM use."""
    baseline = vram_used_mib()  # memory Windows and other apps already use
    peak = baseline
    output = HERE / "raw_output.json"
    command = [str(BENCH), "-m", str(model), "-ngl", "99",
               "-p", "512", "-n", "128", "-r", "5", "-o", "json"]
    with output.open("w") as f:
        process = subprocess.Popen(command, stdout=f)
        while process.poll() is None:
            peak = max(peak, vram_used_mib())
            time.sleep(0.2)
    if process.returncode != 0:
        raise SystemExit("llama-bench failed. Read the messages above.")

    result = {"vram_gib": (peak - baseline) / 1024, "file_gb": model.stat().st_size / 1e9}
    for test in json.loads(output.read_text()):
        if test["n_gen"] == 0:   # reading the prompt
            result["prompt_tps"] = test["avg_ts"]
        else:                    # writing the answer
            result["generation_tps"] = test["avg_ts"]
    output.unlink()
    return result


def main():
    for path in [BENCH, *MODELS.values()]:
        if not path.exists():
            raise SystemExit(f"Missing file: {path}")

    results = {}
    for name, model in MODELS.items():
        print(f"\nTesting {name}...")
        results[name] = run(model)
        print(results[name])
        time.sleep(5)  # let the GPU memory free up

    (HERE / "results.json").write_text(json.dumps(results, indent=2))

    charts = [("generation_tps", "Generation speed (tokens/s)"),
              ("prompt_tps", "Prompt speed (tokens/s)"),
              ("vram_gib", "Extra VRAM used (GiB)")]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    for ax, (key, title) in zip(axes, charts):
        bars = ax.bar(list(results), [r[key] for r in results.values()],
                      color=["#4C72B0", "#DD8452"])
        ax.bar_label(bars, fmt="%.1f")
        ax.set_title(title)
        ax.margins(y=0.15)
    fig.tight_layout()
    fig.savefig(HERE / "results.png", dpi=150)
    print("\nDone: results.json and results.png")


if __name__ == "__main__":
    main()
