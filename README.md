# Qwen4-35B-A3B NVFP4 + DFlash2 on RTX 5090 (32 GB)

> **21.5K tok/s prefill, 577 tok/s avg decode (910 tok/s peak), 262K context, vision + built-in /dashboard**
>
> Powered by [**amperegen**](https://github.com/sunjeewa/amperegen) `v0.5.3` (bare-metal C++20 + CUDA single binary). Built by [@sunjeewa](https://github.com/sunjeewa).

A self-contained, zero-dependency serving kit for [`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) + [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2).

No CUDA Toolkit, no Python venv, no PyTorch, no Node.js, and no compiler required. The launcher downloads the prebuilt CUDA-bundled `amperegen` binary and resumes Hugging Face weight downloads automatically, starts an OpenAI-compatible HTTP/SSE server, and opens the built-in live telemetry dashboard at `/dashboard`.

---

## Requirements

| | |
|---|---|
| **Target GPU** | NVIDIA GeForce RTX 5090 (32 GB, sm_120) |
| **VRAM** | >= 32 GB (23.8 GB weights in VRAM (PLE offloaded to 20.5 GB pinned host RAM) + 4 GB paged KV pool (~262K context)) |
| **System RAM** | >= 32 GB |
| **Disk** | ~50 GB free |
| **Driver** | Latest NVIDIA Driver (580+ on Windows / 570+ on Linux; CUDA + MSVC runtime bundled) |
| **Speculative decoding** | DFlash2 (b=8) |
| **Vision** | 27-layer native ViT (--vision on) |

Everything stays inside this folder (`runtime/` and `models/`). Nothing is installed system-wide unless you opt into `linux/install-systemd.sh`.

---

## Quick Start (Windows)

1. Clone this repo or click **Code -> Download ZIP** and extract it.
2. Double-click **`windows\START-HERE.bat`**.
   - Downloads the prebuilt `amperegen v0.5.3` Windows full ZIP (cuBLAS + cuBLASLt bundled).
   - Downloads the model + drafter safetensors from Hugging Face with automatic resume (closing the window or rebooting picks up where it left off).
   - Starts the OpenAI API server on `http://127.0.0.1:8000/v1` and opens **`http://127.0.0.1:8000/dashboard`** in your browser.
3. Every day after that, double-click **`windows\start.bat`** (starts immediately with no downloads). Stop with `Ctrl+C` or **`windows\stop.bat`**.

*(Optional: set `HF_TOKEN` in your environment for faster Hugging Face downloads.)*

---

## Quick Start (Linux)

```bash
git clone https://github.com/sunjeewa/Qwen4-35B-NVFP4-RTX-5090-amperegen.git
cd Qwen4-35B-NVFP4-RTX-5090-amperegen
./linux/start.sh
```

- Daily restart (skip download checks): `./linux/start.sh --no-download`
- Run in background: `./linux/start.sh --bg` (stop with `./linux/stop.sh`)
- Install as a systemd service: `./linux/install-systemd.sh`
- Live telemetry dashboard: `http://127.0.0.1:8000/dashboard`

---

## Test the OpenAI API

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen4-35B-A3B-NVFP4",
    "messages": [{"role": "user", "content": "Explain paged KV caching in 3 bullet points."}],
    "stream": true
  }'
```

Point any OpenAI-compatible client (Open WebUI, Cline, Roo Code, Continue, OpenCode, Cherry Studio) to `http://127.0.0.1:8000/v1` with model `Qwen4-35B-A3B-NVFP4`.

---

## Verified Benchmarks

Measured with `bench_standard.py --preset standard --fixed-prompts --temperature 0.0` (thinking: `default`, raw receipt in [`benchmarks/bench_standard.json`](benchmarks/bench_standard.json)).

### Context-Depth Sweep (Cold Prefill + Decode)

| Case | Prompt Toks | TTFT (ms) | Prefill (tok/s) | Decode (tok/s) | Mean tau |
|---|---:|---:|---:|---:|---:|
| `pp512_tg128` | 476 | 30.6 | **15,582.2** | **832.58** | 5.63 |
| `pp4K_tg128` | 4,148 | 205.8 | **20,155.7** | **440.90** | 3.09 |
| `pp8K_tg128` | 8,164 | 378.7 | **21,556.7** | **436.85** | 3.00 |
| `pp16K_tg128` | 16,404 | 784.7 | **20,905.1** | **376.46** | 2.67 |
| `pp32K_tg128` | 32,916 | 1,591.6 | **20,681.1** | **460.89** | 3.23 |

### Domain Mix (tg=256, greedy)

| Domain | Prompt | TTFT (ms) | Decode (tok/s) | TPOT (ms) | Mean tau |
|---|---:|---:|---:|---:|---:|
| `code` | 92 | 17.6 | **495.38** | 2.02 | 3.19 |
| `math` | 142 | 20.6 | **910.20** | 1.10 | 5.71 |
| `json` | 124 | 18.4 | **456.43** | 2.19 | 2.88 |
| `reasoning` | 107 | 18.3 | **474.84** | 2.11 | 3.08 |
| `prose` | 100 | 17.5 | **330.00** | 3.03 | 2.09 |
| `rag_qa_4k` | 4,152 | 205.8 | **796.42** | 1.26 | 5.61 |
| **Mean / Geomean** | - | 49.7 | **577.21** / 543.18 | - | **3.76** |

### Concurrency Sweep (ISL~1024, OSL=256)

| Concurrency | OK | TTFT p50 / p95 (ms) | User TG p50 (tok/s) | Agg Output (tok/s) |
|---:|---:|---:|---:|---:|
| `C=1` | 1/1 | 49.2 / 49.2 | 618.14 | **550.47** |
| `C=2` | 2/2 | 72.9 / 94.0 | 442.57 | **768.74** |
| `C=4` | 4/4 | 145.3 / 305.9 | 300.03 | **908.44** |
| `C=8` | 8/8 | 395.0 / 917.4 | 240.69 | **1,051.79** |

### Hybrid Prefix Cache (8K Shared Multi-Turn)

| Turn | Prompt Toks | TTFT (ms) | Effective PP (tok/s) | Decode (tok/s) | Speedup |
|---|---:|---:|---:|---:|---:|
| Cold Turn 1 | 8,373 | 419.4 | 19,962.8 | 657.42 | 1.00x |
| Warm Turn 2 | 8,975 | **41.2** | **217,953.3** | 444.20 | **10.19x** |

---

## Exact Launch Configuration (`kit.json`)

```bash
amperegen \
  --model-path ./models/Qwen4-35B-A3B-NVFP4 \
  --draft-path ./models/Qwen4-35B-A3B-Dflash2 \
  --served-model-name Qwen4-35B-A3B-NVFP4 \
  --host 0.0.0.0 \
  --port 8000 \
  --ple-offload cpu \
  --dense-fp8 on \
  --vision on \
  --kv-pool-gb 4 \
  --prefix-cache-slots 8 \
  --chunked-prefill-size 4096 \
  --context-length 262144 \
  --block-size 8
```

### Notes

- Requires >= 32 GB system RAM for CPU PLE offload (`--ple-offload cpu`, 20.5 GB pinned host memory).
- No CUDA Toolkit, Python, Node.js, or compiler required on Windows (all CUDA runtime libraries ship inside the amperegen full ZIP).

---

## Engine & Credits

- Inference engine: [**sunjeewa/amperegen**](https://github.com/sunjeewa/amperegen) (Apache-2.0)
- Target weights: [`RadixArk/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4)
- Drafter weights: [`RadixArk/Qwen4-35B-A3B-Dflash2`](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)
