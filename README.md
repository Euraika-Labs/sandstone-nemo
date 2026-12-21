# Sandstone Nemo

**Run Mistral 5 Nano (NemoChonk 95B A7B) on NVIDIA Turing GPUs.** This experimental fork of [Sandstone](https://github.com/Wixely/Basalt-Turing) adds text inference and batched multi-token prediction (MTP) on SM75. It uses both GPUs for experts and keeps the remaining experts in system RAM.

[Measurements](#measurements) · [Linux quick start](#linux-quick-start) · [Validation](#validation-and-limitations) · [Contributing](CONTRIBUTING.md) · [Support](SUPPORT.md)

On two **Quadro RTX 6000** cards, the SM75 engine averaged **74.7 decode tokens/s** on a single conversation, up from 57.6 with the previous FP8 conversion. This measures generation after prompt processing, not HTTP throughput or sustained service capacity.

## Measurements

### SM75 paired FP8 conversion

The new kernel converts two E4M3 values to FP16 together. We compared it with the preceding SM75 build, which already selects the required pair before conversion. Both used the same MXFP4 Nano Preview pack, fixed expert placement, MTP (`--spec 3`) and two Turing Quadro RTX 6000 cards at **250 W per card** on Linux (CUDA 13.0.88, driver 620.70.06).

Each `basalt-bench` run used the `conv` fixture, seed 31415 and 1,200 output tokens. The four runs below are in execution order. Each took 654 decode windows and accepted 547 of 997 draft tokens.

| Run | Conversion | Decode tok/s | ms/window | Passes/s |
|:--|:--|--:|--:|--:|
| A1 | Previous | 58.26 | 31.49 | 31.75 |
| B1 | Paired | 73.81 | 24.86 | 40.23 |
| B2 | Paired | 75.60 | 24.27 | 41.20 |
| A2 | Previous | 56.85 | 32.27 | 30.99 |

The mean decode rate increased **29.8%** on this fixture. In a separate engine test with 3,072 input tokens, the paired build read 228.8 and 241.0 input tok/s and generated 65.4 and 66.6 output tok/s. CPU load varied between runs. Neither result predicts four-client throughput or latency at 256K.

### Earlier builds

Euraika Labs, 20 December 2026. The historical tables below use the MXFP4 Nano Preview pack. The RTX tests used the original Turing Quadro RTX 6000, not RTX 6000 Ada. The two 24 GB cards exposed 45 GiB combined. We used Linux, CUDA 13, driver 580.159.03 and peer mode. Power limits were not recorded. These measurements describe the tested binaries, not guaranteed performance or a controlled comparison with other engines.

### Four concurrent chats · two Quadro RTX 6000s

Each client asked for a Dutch article about a different river at temperature zero. All four started together and produced 256 tokens each. The server allowed 262,144 tokens per slot; the prompts were short. Throughput is 1,024 output tokens divided by the slowest request time, including prompt processing and HTTP overhead.

| Setting | Slowest request | Combined output tok/s |
|:--|--:|--:|
| `--spec 0` · earlier observation | 9.49 s | 107.9 |
| `--spec 3` · run 1 | 8.149 s | 125.7 |
| `--spec 3` · run 2 | 8.008 s | 127.9 |
| `--spec 3` · run 3 | 7.973 s | 128.4 |

The three MTP runs averaged 127.3 tok/s across the batch. The earlier baseline was a separate run, not an interleaved comparison. All 12 MTP requests completed. Here is the last batch, measured **inside the engine**. Decode rates exclude time to first token and should not be added to estimate client throughput.

| Slot | Decode tok/s | First token | Drafts accepted |
|---:|---:|---:|---:|
| 1 | 34.8 | 0.2 s | 49% |
| 2 | 34.9 | 0.4 s | 45% |
| 3 | 34.5 | 0.4 s | 66% |
| 4 | 33.0 | 0.5 s | 38% |

### One stream · two Quadro RTX 6000s

Earlier greedy runs with an 8,192-token context and 512 generated tokens per prompt. All rates are decode tokens/s. The last column divides 1,536 tokens by total decode time, not by end-to-end request time.

| Speculation | Dutch prose | Code | Reasoning | Overall |
|:--|--:|--:|--:|--:|
| Off (`0`) | 40.6 | 41.2 | 41.7 | 41.2 |
| `2` | 55.8 | 58.1 | 64.4 | 59.2 |
| **`3`** | **58.7** | **67.7** | **75.5** | **66.6** |
| `4` | 58.1 | 69.4 | 75.3 | 66.8 |

We use `--spec 3`: the target verifies the anchor plus up to two draft tokens. Allowing a third draft changed the overall result by only 0.2 tok/s in this sample. Expert placement varied between settings, so these runs were not token-identity tests.

### Long prompts · one stream

An earlier RTX build with MTP read a synthetic archive, then returned a label placed at the start. All five answers contained the correct label. The short replies were only 29–41 tokens, so the decode column is indicative, not a sustained rate.

| Context limit | Actual input | Prefill | Input tok/s | Decode tok/s |
|---:|---:|---:|---:|---:|
| 8,192 | 7,936 | 27.4 s | 290 | 75.9 |
| 32,768 | 32,512 | 2 min 04 s | 263 | 80.1 |
| 65,536 | 65,280 | 4 min 37 s | 236 | 76.9 |
| 131,072 | 130,816 | 11 min 07 s | 196 | 58.2 |
| 262,144 | 261,888 | 29 min 43 s | 147 | 46.8 |

**Four fully occupied 256K contexts have not been tested.** This is a retrieval check, not a general long-context quality evaluation. SM75 currently processes long prompts through the slower window path.

### Four concurrent chats · two Tesla T4s

We also ran four synthetic tasks (code, Dutch prose, explanation and mathematics) over loopback HTTP. Each model start had a 4 × 128-token warm-up followed by three 4 × 512-token batches. The order and times below let you recompute aggregate throughput. Do not compare these numbers directly with the RTX results: prompts, request lengths and transport differ.

| Start | Setting | Batch durations (seconds) |
|---:|:--|:--|
| 1 | `--spec 0` | 36.73, 38.76, 38.83 |
| 2 | `--spec 3` | 32.76, 33.44, 34.26 |
| 3 | `--spec 3` | 32.68, 33.56, 34.22 |
| 4 | `--spec 0` | 38.54, 40.05, 39.22 |

Each setting generated 12,288 tokens: **52.9 tok/s without MTP** and **61.2 tok/s with MTP**. Expert placement was not pinned for these timings. This is not a controlled kernel benchmark.

## Linux quick start

Obtain the [Basalt pack](https://huggingface.co/jesdga/Mistral-5-Nano-Basalt) separately and review the [original model terms](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview). The pack is about 59 GB. Plan for host memory as well as VRAM. Our RTX process had a 128 GiB host memory limit; this is not a minimum requirement.

Linux x86-64, CUDA 13.0.2 development toolkit, Ubuntu 24.04, CMake 3.24+, Ninja, Git, Python 3.12+, [uv](https://docs.astral.sh/uv/) and a compatible C++ compiler. From the repository root:

```sh
git clone https://github.com/Euraika-Labs/sandstone-nemo.git
cd sandstone-nemo
uv sync --locked
cmake -S . -B build-nemo -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_CUDA_ARCHITECTURES=75 -DBASALT_MODELS=mistral5 \
  -DSANDSTONE_TURING_VISION_FP16=ON -DBASALT_PYTHON_ENV=OFF -DBUILD_TESTING=OFF
ninja -C build-nemo -j6 basalt turing_e4m3_pair turing_mtp_top_prob turing_mistral5_sdsa
build-nemo/turing_e4m3_pair
build-nemo/turing_mtp_top_prob
build-nemo/turing_mistral5_sdsa
```

Keep `bin/basalt` next to the repository's `data/` tree (including `profiles/mistral5-72x512.prof` and `draft-vocab/mistral5-mtp.txt`). Use a CUDA 13 runtime with cuBLAS and cuBLASLt. Replace `/path/to/nano.basalt` with your local pack and start a loopback-only server:

```sh
uv run --locked python -m serve.server --engine-bin "$PWD/bin/basalt" --model /path/to/nano.basalt \
  --host 127.0.0.1 --port 8000 --web-host 127.0.0.1 --web-port 8001 \
  --gpu 1,0 --gpu-mode peer --spec 3 --max-context 262144 --max-running 4
```

Select GPU order for your cooling and peer topology. Use `--spec 0` to disable drafting. SM75 uses one block per row for the mapped draft sampler instead of CUDA thread-block clusters. Long prompts use the slower window path. Model weights are **not included**. See [LICENSE](LICENSE), [third-party notices](THIRD_PARTY_LICENSES) and the original model terms before use. Tested pack: `jesdga/Mistral-5-Nano-Basalt` revision `3a5683425369909fd2b9cb48fb8793567c6e156b`, `Mistral-5-Nano-Preview-MXFP4.basalt`, SHA-256 `a4112e8130f4ac34979a4e3b41ef93327786e5cb85a8ccc64d8a25a653fcc200`.

Check the local API from a second terminal:

```sh
curl -fsS http://127.0.0.1:8000/v1/models
```

Keep this example on loopback. Configure authentication before allowing remote access. The Turing port uses FP16 tensor operations with FP32 accumulation and retains quantized expert weights. Its [draft sampler](src/kernels/cuda/sampler_greedy.cuh) uses one block per row because Turing lacks thread-block clusters. It maps the winning draft index back to the model vocabulary after computing its probability.

## Validation and limitations

- **Sampler:** 60 CPU-reference cases passed on each T4, including ties and mapped IDs. The sparse attention parity test passed on both RTX cards.
- **Single stream:** 1,536/1,536 greedy tokens matched a one-token reference with the drafter loaded and expert placement frozen. Plain `--spec 0` may change placement and rounding.
- **Four streams:** all four raw completion texts and all 1,023 captured batch token IDs matched the reference. Chat with automatic thinking limits sometimes differed. Full BF16 quality parity has not been established.
- **Paired conversion:** all 65,536 E4M3 byte pairs matched the CPU and CUDA references bit for bit on each RTX card. All 30 indexer hashes matched the previous build. Separate greedy checks matched across the tested short, 3,072-token and four-request workloads.
- **Serving:** long prompts can yield to a shorter request or a reply resuming after its thinking budget. [Queue limits](docs/configuration/models.md) also apply when all generation slots are busy. Earlier stress tests hit a temperature guard, queue timeouts and a long streaming pause. A targeted resume test passed after the scheduler change; sustained stability remains unverified.
- **Python server:** on macOS with Python 3.13, `uv run --locked --group test python -m pytest -q serve/tests tools/test_tools_fixes.py` reported 2,677 passed and 28 skipped, with 5,687 passing subtests. This suite does not establish GPU vision compatibility. Treat this as a text inference preview.

<details>
<summary>Tested executable SHA-256 fingerprints</summary>

The builds predate the public snapshot. These identify measured binaries, not reproducible builds from this checkout.

```text
9f7ac47340f1d5b0b2663a3464a8d812dc7180e0eeb795742149276f88ed0992  earlier build
cf8e4dbdcf4a866bed547ab68f0a65692b18b570775f694613a3a190a59d7f3d  batched SM75 sampler
```

</details>

## Community

[Report a bug or share a benchmark](https://github.com/Euraika-Labs/sandstone-nemo/issues/new/choose) · [Contributing](CONTRIBUTING.md) · [Code of Conduct](CODE_OF_CONDUCT.md) · [Report a security issue privately](SECURITY.md)

## Credits and licensing

Based on [Wixely’s Sandstone](https://github.com/Wixely/Basalt-Turing/tree/ecdb90b52e5e62bff1601e4f12c5fd6ee70cb424) and the [Mistral 5 implementation in Basalt](https://github.com/jesdga95/basalt/tree/b8a7e0c9942e92527cbb1e30663ac82726f2a56d). See [model notes](docs/models/mistral5.md) and [precision notes](docs/precision/mistral5.md) for upstream details. Other upstream hardware and model results do not establish support in this fork.

The engine is [MIT licensed](LICENSE). See [third-party notices](THIRD_PARTY_LICENSES). The model weights have separate terms.
