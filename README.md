# Mistral 7B: FP16 vs 4-bit on an RTX 5060 Ti (16 GB)

Benchmarked with llama.cpp (CUDA 13.3) on WSL2, Ryzen 7 7800X3D.

![Results](results.png)

| Metric | FP16 | Q4_K_M |
|---|---|---|
| Generation (tokens/s) | 28.5 | 88.6 |
| Prompt processing (tokens/s) | 3326 | 3049 |
| Extra VRAM (GiB) | 13.7 | 4.3 |

4-bit generated text 3.1x faster and used 69% less VRAM.
Prompt processing was about 9% slower than FP16.
Answer quality was not measured.

## Run it
Build llama.cpp with CUDA, put both GGUF files in `models/`,
then run `python3 benchmark.py`.
Settings: 512 prompt tokens, 128 generated tokens, 5 runs.

