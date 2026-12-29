# zev-rs

A Rust server for Kev decision models, on [Candle](https://github.com/huggingface/candle) with its own packed CUDA kernels.
It also serves decider and JevK5 checkpoints, and last-token embedding models such as Qwen3-Embedding.

This fork no longer contains upstream's keyword engine: every answer comes from a model.

## Build

```bash
cargo build --release                    # CPU
cargo build --release --features cuda    # NVIDIA: needs nvcc (CUDA_HOME) and a CUTLASS v3.9 checkout (CUTLASS_DIR)
```

## Serve

```bash
KEV_W8=int8 zev serve --port 8080 --model kev-4b=jaredpalmer/kev-4b
```

`--model` takes a checkpoint directory or a Hugging Face id (`org/name[@revision]`), optionally named with `NAME=`.
Repeat it to serve several models; Kev adapters on the same base share one copy of it. `zev serve --help` lists the rest.

| Endpoint | |
|---|---|
| `/v1/systemone` | decisions |
| `/v1/embeddings` | embeddings |
| `/v1/models` | the models served |
| `/health`, `/metrics` | health, Prometheus metrics |

| Variable | |
|---|---|
| `KEV_W8=int8` | int8 layer projections (CUDA only) |
| `KEV_API_KEY` | require this API key |
| `KEV_EMBED_OPEN=1` | `/v1/embeddings` skips the key |
| `KEV_PROF=1` | time each block of the forward pass |

## Test

```bash
cargo test
```

`convert_head` converts a PyTorch `head.pt`; `fast_parity` compares a re-merged backbone with a fresh one.

## License

MIT, see [LICENSE](LICENSE) and [NOTICE](NOTICE). Forked from [bhubbard/zev-rs](https://github.com/bhubbard/zev-rs).
