# Run DeepSeek-V4-Flash locally on a Mac (Ollama, 128 GB Apple Silicon)

**TL;DR — one command, no cloning, no merging:**

```bash
ollama run bluehawana/deepseek-v4-flash:iq2_m
```

Also available straight from Hugging Face:

```bash
ollama run hf.co/bluehawana/DeepSeek-V4-Flash-0731-IQ2_M-GGUF
```

Either pulls a single-file IQ2_M quant (~104 GB) and runs it. Tested on a
MacBook Pro M5 Max with 128 GB unified memory: loads in ~25 s, answers
immediately.

## Why this repo exists

DeepSeek-V4-Flash GGUF quants (e.g.
[AtomicChat/DeepSeek-V4-Flash-0731-GGUF](https://huggingface.co/AtomicChat/DeepSeek-V4-Flash-0731-GGUF))
are published as **sharded** GGUF files. Ollama can't pull sharded GGUFs from
the Hugging Face registry, and as of Ollama 0.32.12 `ollama create` fails on
them locally too:

```
Error: split GGUF "...-00001-of-00004.gguf" has 1 shards, expected 4
```

The fix is to merge the shards with llama.cpp's `llama-gguf-split --merge` and
import the single file. We did that once, re-hosted the merged file, and wrote
this repo so you don't have to repeat it.

## Requirements

- Apple Silicon Mac with **128 GB unified memory** (the model alone is 103 GB)
- **~110 GB free disk** for the one-command path
  (~320 GB temporarily for the do-it-yourself path)
- [Ollama](https://ollama.com) installed

## Do-it-yourself path (works for any sharded GGUF repo)

If you want a different quant, or the same recipe for another sharded model:

```bash
./setup.sh                                   # this model, IQ2_M
REPO=AtomicChat/DeepSeek-V4-Flash-0731-GGUF QUANT=AD-IQ2_S \
  MODEL_NAME=deepseek-v4-flash:iq2_s ./setup.sh   # smaller quant
```

The script checks your tools (installs llama.cpp via Homebrew if needed),
downloads only the chosen quant's shards, merges them, imports into Ollama,
smoke-tests the model, and offers to delete the ~200 GB of intermediate files.

## Benchmark (MacBook Pro M5 Max, 128 GB)

![Benchmark: ~33 tok/s generation, 545 tok/s prefill, 3.9 s warm load](benchmark.svg)

Measured via Ollama's `/api/generate` (its own `eval_count`/`eval_duration`
fields), one pass per row:

| Run                 | Prompt tok | Gen tok | Prefill tok/s | Gen tok/s | Total  |
|---------------------|-----------:|--------:|--------------:|----------:|-------:|
| Short answer        |         15 |     128 |          51.9 |  **33.9** |  4.2 s |
| Short story         |         18 |     256 |          59.4 |  **33.6** |  8.0 s |
| Essay               |         25 |     512 |          64.8 |  **33.3** | 15.8 s |
| Long-prompt summary |      2,774 |      64 |     **544.9** |  **32.4** |  7.2 s |

**~33 tokens/s generation** regardless of output length, **~545 tokens/s
prompt processing** on a 2.7k-token prompt, ~4 s model load when warm
(~25 s cold). Prefill on the tiny-prompt rows is timing noise; the 2,774-token
run is the meaningful prefill figure.

## Tips

- It's a reasoning model — you'll see `<think>…</think>` before answers.
- 103 GB of weights in 128 GB RAM leaves little KV-cache headroom. If long
  chats get sluggish: `/set parameter num_ctx 8192` inside `ollama run`.
- Smaller quants in the source repo (`AD-IQ2_S`, `AD-IQ2_XS`, `AD-IQ1_M_XL`)
  trade quality for headroom; same recipe, change `QUANT=`.

## Why a 284B model runs on a laptop at all

Three things line up:

1. **Mixture of Experts.** DeepSeek-V4-Flash has 284B total parameters but only
   **13B active per token** (6 of 256 routed experts + 1 shared). Each token
   touches ~5% of the weights, so it generates like a 13B model (~33 tok/s here)
   while carrying 284B worth of knowledge.
2. **Quantization-aware training.** The official checkpoint already stores its
   experts in 4-bit MXFP4 — the model was *trained* to live at low precision.
   That's why IQ2_M (2.79 bits/expert, 104 GB) still matches the full model's
   top-1 token choice 83.6% of the time (per AtomicChat's KL-divergence
   measurements on their model card).
3. **Apple unified memory.** No consumer GPU has 104 GB of VRAM, but a Mac's
   GPU addresses all 128 GB of system RAM at full bandwidth. A single laptop
   replaces a multi-GPU server for memory-bound inference.

## Known caveat: embedded chat template

The upstream GGUFs embed an outdated chat template that silently degrades
multi-turn agentic reasoning under llama.cpp (reasoning is dropped when tool
results arrive, and `reasoning_effort` never reaches the model). Plain
single-turn chat via Ollama works fine. If you use `llama-server`, pass the
corrected template — mirrored in this project's HF repo as
[`chat_template.jinja`](https://huggingface.co/bluehawana/DeepSeek-V4-Flash-0731-IQ2_M-GGUF/blob/main/chat_template.jinja):

```bash
llama-server -m DeepSeek-V4-Flash-0731-IQ2_M.gguf --jinja \
  --chat-template-file ./chat_template.jinja \
  --chat-template-kwargs '{"reasoning_effort":"max"}' \
  --reasoning-format deepseek
```

## Credits & license

**We did not create, train, or quantize this model.** Our contribution is
merging AtomicChat's shards into one file (a byte-preserving
`llama-gguf-split --merge`), re-hosting it for Ollama, and writing down the
steps. All quality numbers quoted here are AtomicChat's measurements.

- Discovery: [@rohanpaul_ai's post on X](https://x.com/rohanpaul_ai/status/2084458010307629118) — this whole project started from it
- Base model: [deepseek-ai/DeepSeek-V4-Flash-0731](https://huggingface.co/deepseek-ai/DeepSeek-V4-Flash-0731) (MIT)
- Quantization + imatrix: [AtomicChat](https://huggingface.co/AtomicChat/DeepSeek-V4-Flash-0731-GGUF) (MIT)
- Merge tooling: [llama.cpp](https://github.com/ggml-org/llama.cpp) `llama-gguf-split`
- This repo (scripts/docs): MIT
