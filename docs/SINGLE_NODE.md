# Single-GPU reproduction

## 1. Install the locked environment

Use Ubuntu 22.04 and Python 3.10. Install CUDA 11.5 for exact SM70 artifact
construction. A compatible newer driver may load the emitted cubins.

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install --index-url https://download.pytorch.org/whl/cu121 \
  torch==2.5.1 torchvision==0.20.1
python -m pip install -r requirements/runtime.txt -r requirements/plot.txt
python tools/check_environment.py --mode v100 --strict
```

## 2. Prepare TVM 0.20.0

Provide the audited source archive as
`.cache/costm_tvm/apache-tvm-src-v0.20.0.tar.gz`. Its SHA-256 must be:

```text
12d43dd28ee2723dbbc4e5273e3e4871c6075165f8a9e54412e3df36eca4f313
```

The archive is not committed because it is large. The bootstrap validates the
archive, rejects unsafe members, verifies the build toolchain, and prints a
shell environment instead of mutating the repository:

```bash
python tools/bootstrap_tvm.py \
  --archive .cache/costm_tvm/apache-tvm-src-v0.20.0.tar.gz \
  --python .venv/bin/python --nvcc /usr/bin/nvcc --print-env \
  > .cache/costm_tvm/env.sh
source .cache/costm_tvm/env.sh
```

The archive is a fixed artifact input, not a pretrained model asset. A
reviewer may instead provide a separately built TVM 0.20.0 tree and library
directory that satisfy the same toolchain checks.

## 3. Build native artifacts

Build the seven paper models for V100. The included tuned schedules are SM70
only and are automatically selected where available.

```bash
python tools/build_model_assets.py \
  --target sm_70 --artifact-root data/local/v100/artifacts \
  --use-tuned-sm70-schedules \
  --model mobilenet_v2_bs4 --model resnet101_bs4 --model resnet50_bs4 \
  --model bert_base_qa_bs4_seq384 --model densenet121_bs4 \
  --model vgg16_bs4 --model yolov5s_bs4_640
```

The builder writes deterministic random inputs, reference outputs, constants,
the cubin, a binary launch plan, and a hash-bound manifest. It downloads no
weights.

## 4. Build runtime and profile artifacts

```bash
mkdir -p build
./scripts/build_costm_runtime.sh build/costm-native
./scripts/build_costm_profiler.sh build/costm-kernel-profiler
```

Run the profiler once per model under an isolated MPS daemon. The seven-model
paper pool uses `8,16,32,64` restricted contexts plus unrestricted. The
following example shows R50; repeat for each model ID.

```bash
mkdir -p data/local/v100/profiles/resnet50_bs4
./scripts/mps/start_mps.sh
build/costm-kernel-profiler \
  --artifact data/local/v100/artifacts/resnet50_bs4 \
  --restricted-sm 8,16,32,64 --device 0 --warmups 10 --repeats 50 \
  --json data/local/v100/profiles/resnet50_bs4/profile.json \
  --csv data/local/v100/profiles/resnet50_bs4/kernels.csv
./scripts/mps/stop_mps.sh
```

Use a fresh MPS evidence directory for formal runs. Do not reuse a profile
from another GPU architecture or physical SM count.

## 5. Generate and execute N=3/5/7

N=3, N=5, and N=7 are frozen in `configs/single-node/`. Every model receives
the same per-model RPS unless the configuration is intentionally changed.

```bash
for size in 3 5 7; do
  python tools/generate_single_node_arrivals.py \
    --n "${size}" --rps 1 --duration-seconds 60 \
    --output "results/n${size}/arrival.csv"
  python tools/run_single_node.py \
    --n "${size}" --mechanism costm --binary build/costm-native \
    --arrival "results/n${size}/arrival.csv" \
    --artifact-root data/local/v100/artifacts \
    --profile-root data/local/v100/profiles \
    --result-dir "results/n${size}/costm"
done
```

The runtime performs ten warmups per model, starts an open-loop producer, and
drains for 30 seconds after the measurement window. Report service latency and
E2E latency separately; the paper's request latency is arrival-to-completion.

Print and independently cross-check the request-level result with:

```bash
python tools/demo.py --summary results/n7/costm
```

For the shortest real-GPU N=3 path, use `scripts/run_demo.sh`; it manages an
isolated MPS daemon, generates the arrival trace, runs CoSTM, and prints the
same table. It never substitutes cached aggregate plotting data for a native
run.

## DDL-aware mode

```bash
python tools/run_single_node.py \
  --n 7 --mechanism costm --hp-policy auto --ddl-aware --ddl-multiplier 2 \
  --binary build/costm-native --arrival results/n7/arrival.csv \
  --artifact-root data/local/v100/artifacts \
  --profile-root data/local/v100/profiles \
  --result-dir results/n7/costm-ddl
```

For each model, the runtime derives the DDL from the unrestricted solo P99. It
uses remaining time, predicted interference, batch/queue pressure, and the
effect on co-runners when choosing restricted squads or a temporary
unrestricted suffix. `--hp-policy MODEL_ID` fixes the selected HP, but does not
give it a permanent unrestricted context.

## Optional comparison reproduction

The following sections retain the comparison-specific runners, adapters, and
external runtime setup. They are not required to build or run CoSTM itself.

### Mechanism ablation

```bash
python tools/run_single_node.py \
  --n 7 --mechanism bless --binary build/costm-native \
  --arrival results/n7/arrival.csv \
  --artifact-root data/local/v100/artifacts \
  --profile-root data/local/v100/profiles \
  --result-dir results/n7/bless
```

This path keeps the shared native substrate but disables HP selection, DDL
awareness, completion reservation, and CoSTM's per-model slowdown guard. It
uses host-ordered handoff and the BLESS-style squad objective.

### Five-algorithm matrix

The matrix runner needs the CoSTM artifacts/profiles above, external Orion
profiles, a built Orion snapshot, and PyTorch/MPS support. First create portable
case files:

```bash
python tools/prepare_five_baseline_cases.py \
  --artifact-root data/local/v100/artifacts \
  --profile-root data/local/v100/profiles \
  --output-root results/five_baseline/inputs \
  --physical-sm 80 --rps 1 --duration-seconds 60
```

Import an external Orion tree at the fixed commit, stage the immutable snapshot,
and build the adapter:

```bash
python scripts/bootstrap/import_orion.py \
  --source-repo /path/to/licensed/orion-source \
  --target third_party/orion
python tools/stage_orion_runtime.py
python tools/build_orion_runtime.py --clean
```

Do not patch `third_party/orion` in place: its manifest is verified before each
build, and staging applies `patches/orion-v100-runtime.patch` to a disposable
copy under `build/orion_runtime/staged`. The import CLI's `--help` documents its
non-overwrite behavior. Stage one
`MODEL_ID_orion.profile` per model under
`results/five_baseline/orion_profiles/MODEL_ID/`, then run:

```bash
python tools/run_five_baseline.py prepare \
  --case-root results/five_baseline/inputs \
  --profile-root results/five_baseline/orion_profiles \
  --staged-root build/orion_runtime/staged \
  --result-root results/five_baseline/run --physical-sm 80

python tools/run_five_baseline.py run \
  --case-root results/five_baseline/inputs \
  --profile-root results/five_baseline/orion_profiles \
  --staged-root build/orion_runtime/staged \
  --result-root results/five_baseline/run \
  --binary build/costm-native --python .venv/bin/python \
  --physical-sm 80 --context-handoff-us 2.704

python tools/run_five_baseline.py report \
  --case-root results/five_baseline/inputs \
  --profile-root results/five_baseline/orion_profiles \
  --staged-root build/orion_runtime/staged \
  --result-root results/five_baseline/run \
  --python .venv/bin/python --physical-sm 80
```

The runner uses three repeats and rotates mechanism order. MPS uses an equal
bounded quota; iGniter uses demand-weighted static quotas; Orion uses its own
scheduler; CoSTM and BLESS use the same native artifacts and arrivals. Always
verify requested versus actual MPS SM counts with the runner's `probe` action.
