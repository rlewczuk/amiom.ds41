# amiom-golden

Offline ROCm PyTorch capture and verification tool for `DeepSeek-V4.1-Flash-1214` 40-layer golden dumps (`refdata/model/real-1214/`) and `1214` Teacher logits (`teacher-1214/`).

Zero runtime or build dependency from `CMakeLists.txt`, C++ binaries, or `scripts/quickcheck`.

## Usage on `gpu4`

Always place the `uv` virtual environment outside the repository mirror (so `scripts/check-style` does not scan venv headers) and wrap every GPU/RAM invocation in `scripts/device-run --gpus 1 --ram`:

```sh
export UV_PROJECT_ENVIRONMENT=/v/data1/tmp/amiom-golden-venv

# Mandatory pre-capture self-checks against REFDATA-1017
scripts/device-run --gpus 1 --ram --timeout 1800 -- \
  env UV_PROJECT_ENVIRONMENT="$UV_PROJECT_ENVIRONMENT" \
  uv run --project python/golden amiom-golden selfcheck \
    --data-dir /v/data1/amiom \
    --checkpoint-dir /nfs/s02/deepseek-v41-flash/deepseek-ai/DeepSeek-V4.1-Flash-1214 \
    --json /v/data1/tmp/selfcheck-1214.json

# Generate prompts.json (CPU only)
uv run --project python/golden amiom-golden prompts \
  --data-dir /v/data1/amiom \
  --checkpoint-dir /nfs/s02/deepseek-v41-flash/deepseek-ai/DeepSeek-V4.1-Flash-1214

# Capture 40-layer golden dumps (s1, s2, c1, cs1, l1)
scripts/device-run --gpus 1 --ram --timeout 7200 -- \
  env UV_PROJECT_ENVIRONMENT="$UV_PROJECT_ENVIRONMENT" \
  uv run --project python/golden amiom-golden model \
    --data-dir /v/data1/amiom \
    --checkpoint-dir /nfs/s02/deepseek-v41-flash/deepseek-ai/DeepSeek-V4.1-Flash-1214 \
    --prompts s1,s2,c1,cs1,l1 \
    --selfcheck-json /v/data1/tmp/selfcheck-1214.json

# Capture 1214 Teacher logits (~5K 5-segment + 256K coding sample)
scripts/device-run --gpus 1 --ram --timeout 7200 -- \
  env UV_PROJECT_ENVIRONMENT="$UV_PROJECT_ENVIRONMENT" \
  uv run --project python/golden amiom-golden teacher \
    --data-dir /v/data1/amiom \
    --checkpoint-dir /nfs/s02/deepseek-v41-flash/deepseek-ai/DeepSeek-V4.1-Flash-1214 \
    --source-repo . \
    --selfcheck-json /v/data1/tmp/selfcheck-1214.json

# Offline integrity & 13-gram disjointness verification (no torch/GPU required; runs on gpu4 and gpu3)
PYTHONPATH=python/golden/src python3 -m amiom_golden.cli verify /v/data1/amiom
PYTHONPATH=python/golden/src python3 -m amiom_golden.cli verify /nfs/data1/amiom
```
