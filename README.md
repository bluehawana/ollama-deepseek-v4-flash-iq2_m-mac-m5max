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

## Bonus: Qwen3.8-27B on the same Mac (the numbers nobody posts)

Qwen3.8-27B benchmarks on X are all RTX 5090 / DGX Spark (~40 tok/s). On a
128 GB M5 Max it does **59 tok/s — faster than the 5090 posts** — via Ollama's
MLX backend:

```bash
ollama pull qwen3.8:27b-mlx
ollama create qwen3.8:m5max-mlx -f qwen3.8-m5max-mlx.Modelfile
```

Measured sustained over a 7.7k-token generation (coding test, 10/10 pass):
59.2 tok/s generation, ~745 tok/s prefill. The GGUF build (`qwen3.8`) does
~33 tok/s on the same machine — MLX is ~1.6× faster on Apple Silicon.

Whichever backend you use, two defaults sabotage Macs:

1. **Cap the context.** The library model allocates its full 262K-token
   context (~43 GB); decode drops to ~6 tok/s. `qwen3.8-m5max.Modelfile` in
   this repo caps it at 32K:
   `ollama create qwen3.8:m5max -f qwen3.8-m5max.Modelfile`
2. **Dial the reasoning.** Default `xhigh` effort can spend 8K+ tokens
   thinking before answering. Pass `"think": "low"` via the API (or
   `reasoning_effort` in clients that support it) for interactive work.
3. Prefer the official `qwen3.8` quant: Unsloth's `UD-Q6_K_XL` decoded at
   ~6 tok/s on Metal in our runs, and its strict chat template errors under
   Claude Code.

### Running Claude Code on local Qwen (the "system message" fix)

Pointing Claude Code at Ollama (`ANTHROPIC_BASE_URL=http://localhost:11434`)
fails with `500 system message must be at the beginning` — Claude Code injects
system-role messages mid-conversation (agent roster and context updates), and
Ollama's Anthropic-compatible endpoint only accepts a system message in first
position. `ollama launch claude` does not fix it either.

[`claude-ollama-shim.py`](claude-ollama-shim.py) (stdlib-only) rewrites those
messages into tagged user-role context and streams everything else through:

```bash
python3 claude-ollama-shim.py &   # listens on :8901, forwards to :11434
ANTHROPIC_BASE_URL=http://localhost:8901 ANTHROPIC_AUTH_TOKEN=ollama \
    claude --model qwen3.8:m5max
```

Verified working with Claude Code v2.1.233 and Ollama 0.32.12.

Head-to-head on this machine, same coding task (TTL-LRU cache, 10 assertions),
single pass each:

| | Qwen3.8 `m5max-mlx` | Qwen3.8 `m5max` (GGUF) | DeepSeek-V4-Flash IQ2_M |
|---|---|---|---|
| Coding test | 10/10 pass | 10/10 pass | 10/10 pass |
| Generation | **59.2 tok/s** | 32.9 tok/s | 31.7 tok/s |
| Wall time | 134 s | 109 s | 102 s |
| RAM while loaded | ~20 GB | ~20 GB | ~104 GB |
| Extras | vision, Claude Code | vision, Claude Code | deeper knowledge (284B) |

Same speed, both correct: the 284B MoE reasons more efficiently; the 27B
dense leaves 100 GB of RAM free and plugs into coding agents.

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
