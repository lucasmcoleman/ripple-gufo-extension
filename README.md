# ripple-gufo-extension

An out-of-tree [gufo](https://github.com/gufo-org/gufo) extension, `ricursive`, that runs
[Ripple-65B-Preview](https://huggingface.co/ricursiveAI/Ripple-65B-Preview) GGUF files (architecture
`ricursive`), including drafted decoding with the published DFlash2 drafter.

Status: preview. Built and tested on one machine only: AMD Strix Halo (gfx1151), ROCm 7.2.2, with `Ripple-65B-Preview-AD-Q4_K_M.gguf` and the DFlash2 `Q4_K_M` drafter.

## Pinned gufo version

Pinned to gufo (gufo-org/gufo) main at commit `0e2de43ec01540079fbec30492b06704796d725e` (`0e2de43`), extension API
0.2.25 (the vendored gufo files are listed in `THIRD_PARTY.md`, `src/text/VENDOR.md` and `hip/ggml/VENDOR.md`).
`extension.json` declares `api_version >= 0.2.0`, but gufo requires the extension API minor to match exactly, so any
other gufo commit with a different API minor needs a rebuild and recheck. Nothing newer has been tested.

## Build

Configure gufo with this directory as an extension directory and add `ricursive` to the extension list. The
tested configuration (gufo's core extensions plus this one):

```sh
cmake -S gufo -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DENGINE_ENABLE_HIP=ON \
  -DCMAKE_HIP_ARCHITECTURES=gfx1151 -DGPU_TARGETS=gfx1151 \
  -DGUFO_EXTENSION_DIRS=/path/to/ripple-gufo-extension \
  "-DGUFO_EXTENSIONS=deepseek_v4_flash;embedding_gemma2;minimax_h3;qwen;qwen38_flash_next;qwen3_asr;qwen3_tts;qwen_image_21;ricursive"
ninja -C build gufo
```

Build the `gufo` target (or named `ricursive_*` targets). The extension's `api_version` is `>= 0.2.0`; gufo
requires the minor version to match the host exactly, so a gufo with a new extension API minor needs a rebuild
and recheck.

## Run

```sh
RICURSIVE_BACKEND=gpu gufo serve llm -m Ripple-65B-Preview-AD-Q4_K_M.gguf -c 32768 -j 1 \
  --speculative dflash2 --dflash-model Ripple-65B-Preview-DFlash2-Q4_K_M.gguf
```

OpenAI-compatible `/v1/completions` and `/v1/chat/completions`. Without `--speculative dflash2` it decodes
one token at a time.

## Configuration

Nothing is hard-coded to one machine. Tests, scripts and tools read these (all optional unless marked):

| Variable | Used by | Meaning |
|---|---|---|
| `RICURSIVE_STAGE` | CMake tests, `tests/*`, `tools/*` | directory holding `fixtures/`, `oracle/`, `perf/`, `ref/` (default `./ricursive-stage`; required by `tests/gate-logits.sh`, `tools/drafter_stage1_fixtures.sh`) |
| `RICURSIVE_FIXTURES`, `RICURSIVE_ORACLE_OUT`, `RICURSIVE_S1_DIR`, `RICURSIVE_HEAD_PLAIN`, `RICURSIVE_HEAD_AD` | tests | override single locations under the stage directory |
| `RICURSIVE_REAL_GGUF`, `RICURSIVE_REAL_MODEL` | `embed_test`, `weights_test` | path to the real `Ripple-65B-Preview-AD-Q4_K_M.gguf`; unset skips the real-model checks |
| `LLAMA_TOKENIZE` | `chat_e2e_test` | `llama-tokenize` binary (default: on `PATH`) |
| `BUILD_DIR` | `tests/run-gpu-gates.sh`, `tests/project/run-gpu-tests.sh` | test build directory (required) |
| `GUFO_BIN` | `tests/run-gpu-gates.sh` | gufo binary built with this extension (default `gufo` on `PATH`) |
| `GPU_LOCK_EXEC`, `GPU_ADMISSION_LOCK` | GPU test scripts | optional lock wrapper (default `gpu-lock-exec` on `PATH`) and its lock file (default `$TMPDIR/gpu-admission.lock`) |
| `GATES_OUT` | `tests/run-gpu-gates.sh` | log root (default `./gpu-gates`) |
| `ORACLE_VENV` | `tools/drafter_oracle.sh` | python venv with CPU torch (required) |
| `GGUF_PY` | `tests/fixtures_text/make_chat_fixture.py` | llama.cpp's `gguf-py` directory (required) |
| `LLAMA`, `STAGE` (make variables) | `tests/text/Makefile` | llama.cpp checkout; stage directory (defaults from `RICURSIVE_STAGE`) |

`tests/project` and `tests/kernels` are standalone CMake builds: pass `-DGUFO_SRC=` and `-DGUFO_BUILD=` (required for
`tests/project`).

## What was checked

- Logits on the real weights match llama.cpp within llama.cpp's own batch-size noise (`docs/S3-RESULTS.md`).
- GPU gate tests on small fixtures: `tests/run-gpu-gates.sh`; CPU tests through ctest.
- Speed on the machine above (2026-11-17; 16 prompts, 128 tokens, greedy, three alternating runs): 10.5 tokens/s
  with the drafter, against 9.6 for llama.cpp with the same drafter; prompt processing about equal.

Measurement data in the repo: `docs/S3-RESULTS.md` (logits vs llama.cpp on the real weights, smoke and speed
figures), `docs/PERF-PROFILE.md` and `docs/PERF-KERNELS.md` (per-stage timing and kernel benchmarks),
`docs/DRAFTER-S3.md` and `docs/DRAFTER-S4.md` (drafter results). There are no raw data files; the tables in these
documents are the record. `tools/kernel_bench.cpp`, `tools/decode_bench.cpp` and `tools/drafter_bench.cpp` are the benchmark drivers.
## Notes

`docs/` holds the design and stage notes as written during development. They refer to paths on the original
machine, and their commit ids predate a metadata-only rewrite before publication: `docs/COMMIT-MAP.txt` maps them.

## Licence

MIT (`LICENSE`). Portions adapted from the Gemma 4 gufo extension and from gufo itself are listed in
`THIRD_PARTY.md`, with the Gemma 4 extension's licence in `LICENSES/`.
