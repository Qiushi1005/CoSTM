# CoSTM

CoSTM is a kernel-granular spatiotemporal GPU-sharing system for single-GPU
inference and distributed edge serving. It combines restricted CUDA contexts,
short kernel squads, deadline-aware resource changes, directional interference
profiles, batch-aware placement, and online request offloading.

This anonymous artifact contains the complete CoSTM runtime, model builders,
profilers, single- and multi-GPU experiment controllers, tests, aggregate plot
data, and plotting scripts. Model weights, build products, raw request traces,
and machine-specific paths are intentionally not distributed; all inference
graphs are regenerated locally with deterministic random initialization.

## Highlights

- **Real GPU execution.** The native C++17 runtime launches compiled CUDA
  kernels through the CUDA Driver API; reported native measurements are not
  simulator output.
- **Fine-grained control.** CoSTM changes restricted-SM contexts at kernel
  boundaries and may temporarily accelerate an urgent request without granting
  one model an unrestricted permanent lane.
- **Request-aware scheduling.** Queueing, batch wait, predicted interference,
  remaining work, DDL risk, and co-runner slowdown are evaluated together.
- **Eight-server emulation.** Eight physical GPUs act as eight logical edge
  servers with partial state exchange, bounded placement, causal routing, and
  explicit network delay.
- **Auditable evidence.** Every run records immutable configuration, artifact,
  profile, arrival, binary, GPU, request, and timing identities.

## Project Structure
```text
> tree .
├── costm                         # Python control plane and experiment library
│   ├── native                    # Deterministic model and native artifact construction
│   ├── edge                      # Placement, routing, batching, and policy modules
│   ├── online                    # Online controller, worker protocol, and MPS lifecycle
│   ├── experiments               # Arrival, metric, and comparison experiment utilities
│   └── runtime                   # Runtime adapters and process-isolation helpers
├── native                        # Native C++ and CUDA runtime sources
│   ├── costm                     # Kernel-level scheduler, profilers, and online worker
│   └── runtime                   # Shared native runtime support
├── models
│   └── catalog.json              # Canonical contract for all 16 DNN workloads
├── configs                       # Frozen experiment configurations
│   ├── single-node               # N=3, N=5, and N=7 V100 configurations
│   └── multi-node                # Eight-logical-server RTX 4090 configuration
├── data
│   └── tuned_schedules           # Audited SM70 kernel schedule bundles
├── tools                         # Build, profile, execute, report, and audit commands
├── scripts                       # One-command entry points
│   ├── bootstrap                 # Optional external-runtime import helper
│   └── mps                       # Isolated NVIDIA MPS lifecycle scripts
├── figures                       # EXP1-EXP8 aggregate data and plotting programs
│   ├── exp1_five_baseline
│   ├── exp2_sm_hp
│   ├── exp3_exp4
│   └── exp5_exp8
├── patches                       # Optional external-runtime compatibility patch
├── requirements                  # Locked runtime, plotting, and test dependencies
├── tests                         # Unit and contract tests
├── docs                          # Reproduction, provenance, and release guides
├── results
│   └── README.md                 # Result-directory contract; generated results are ignored
├── pyproject.toml                # Python package metadata
├── THIRD_PARTY.md                # Third-party attribution and implementation boundaries
└── README.md
```

Baseline-specific runners, adapters, and the external runtime patch remain in
the artifact so that the comparison experiments can be repeated. They are
optional integrations rather than CoSTM runtime components; their exact
implementation boundary is documented in
[`docs/BASELINES.md`](docs/BASELINES.md) and [`THIRD_PARTY.md`](THIRD_PARTY.md).

## Quick start

### 1. Install and validate

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install --index-url https://download.pytorch.org/whl/cu121 \
  torch==2.5.1 torchvision==0.20.1
python -m pip install -r requirements/runtime.txt -r requirements/test.txt
./scripts/smoke_test.sh
```

The smoke test checks the release layout and anonymity, runs all unit tests,
generates a deterministic N=3 arrival trace, and validates the native command
without requiring a GPU.

### 2. Build V100 artifacts, profiles, and runtime

Install the full locked runtime environment and bootstrap TVM as described in
[`docs/SINGLE_NODE.md`](docs/SINGLE_NODE.md), then run:

```bash
python tools/build_model_assets.py \
  --target sm_70 --artifact-root data/local/v100/artifacts \
  --use-tuned-sm70-schedules \
  --model mobilenet_v2_bs4 --model resnet101_bs4 --model resnet50_bs4

./scripts/build_costm_runtime.sh build/costm-native
./scripts/build_costm_profiler.sh build/costm-kernel-profiler
```

Profile each selected model with the SM candidates from its N=3/5/7
configuration. The complete seven-model loop is given in the single-GPU guide.

### 3. Run the real-GPU demo

The default demo starts an isolated MPS daemon, generates equal-RPS Poisson
arrivals for N=3, enables CoSTM's deadline-aware scheduler, executes real
native kernels, stops the daemon, and prints one table:

```bash
./scripts/run_demo.sh \
  --binary build/costm-native \
  --artifact-root data/local/v100/artifacts \
  --profile-root data/local/v100/profiles \
  --output results/demo
```

The table reports each model and the aggregate row:

```text
+------------------+---------+------+---------+--------+--------+--------+------------+----------+
| Model            | Offered | Done | Mean ms | P50 ms | P95 ms | P99 ms | Throughput | Complete |
+==================+=========+======+=========+========+========+========+============+==========+
| ...              |     ... |  ... |     ... |    ... |    ... |    ... |  ... rps   |     ...% |
| Overall          |     ... |  ... |     ... |    ... |    ... |    ... |  ... rps   |     ...% |
+------------------+---------+------+---------+--------+--------+--------+------------+----------+
```

Numbers depend on the GPU and generated trace. To validate or reprint an
existing native result without launching a GPU:

```bash
./scripts/run_demo.sh --summary results/demo
```

The reporter recomputes mean/P50/P95/P99 from `request_latency.csv` and rejects
the result if those samples disagree with `summary.json`.

## Hardware and software

The paper evaluates the following systems:

| Scope | GPU configuration | Architecture | Experiments |
|---|---:|---:|---|
| Single GPU | 1 × NVIDIA V100 16 GB, 80 SM | SM70 | N=3/5/7, EXP1-EXP4 |
| Edge cluster | 8 × NVIDIA RTX 4090 24 GB, 128 SM each | SM89 | eight logical servers, EXP5-EXP8 |

The reference software stack is Ubuntu 22.04 x86-64, Python 3.10, `g++` 11,
PyTorch 2.5.1, torchvision 0.20.1, transformers 4.46.3, and TVM 0.20.0.
A recent NVIDIA driver compatible with CUDA 12.1 user-space libraries is used
for experiments. Native cubin construction has a separate compiler contract:

- **V100/SM70:** CUDA Toolkit 11.5.119.
- **RTX 4090/SM89:** CUDA Toolkit 11.8.89.
- **Python wheels:** PyTorch/torchvision cu121 builds are recommended.

Exact Python versions are pinned in `requirements/`. The CUDA version embedded
in a PyTorch wheel does not replace the `nvcc` version used to emit cubins.
Check a prepared host with:

```bash
python tools/check_environment.py --mode v100 --strict
# or
python tools/check_environment.py --mode ada4090 --strict
```

## Models

The canonical catalog contains all 16 inference workloads. Inputs and weights
are deterministic; no pretrained checkpoint or private dataset is required.
Image models use FP32 NCHW tensors. QA token inputs are `int64` and their logits
are FP32.

| Model ID | Batch | Input | Output | Parameters |
|---|---:|---|---|---:|
| `mobilenet_v2_bs4` | 4 | `4×3×224×224` | logits `4×1000` | 3,504,872 |
| `resnet101_bs4` | 4 | `4×3×224×224` | logits `4×1000` | 44,549,160 |
| `resnet50_bs4` | 4 | `4×3×224×224` | logits `4×1000` | 25,557,032 |
| `efficientnet_b0_bs4` | 4 | `4×3×224×224` | logits `4×1000` | 5,288,548 |
| `densenet121_bs4` | 4 | `4×3×224×224` | logits `4×1000` | 7,978,856 |
| `squeezenet1_1_bs4` | 4 | `4×3×224×224` | logits `4×1000` | 1,235,496 |
| `shufflenet_v2_x1_0_bs4` | 4 | `4×3×224×224` | logits `4×1000` | 2,278,604 |
| `bert_base_qa_bs4_seq384` | 4 | IDs/types/mask `4×384` | start/end `4×384` | 108,897,794 |
| `vgg16_bs4` | 4 | `4×3×224×224` | logits `4×1000` | 138,357,544 |
| `yolov5s_bs4_640` | 4 | `4×3×640×640` | raw `4×25200×85` + P3/P4/P5 | 7,235,389 |
| `resnet18_bs4` | 4 | `4×3×224×224` | logits `4×1000` | 11,689,512 |
| `resnet34_bs4` | 4 | `4×3×224×224` | logits `4×1000` | 21,797,672 |
| `convnext_tiny_bs2` | 2 | `2×3×224×224` | logits `2×1000` | 28,589,128 |
| `vit_b_16_bs1` | 1 | `1×3×224×224` | logits `1×1000` | 86,567,656 |
| `distilbert_qa_bs2_seq256` | 2 | IDs/mask `2×256` | start/end `2×256` | 66,364,418 |
| `roberta_base_qa_bs1_seq256` | 1 | IDs/mask `1×256` | start/end `1×256` | 124,056,578 |

YOLOv5s exposes its original detection head and does **not** run NMS. The main
single-GPU sets are:

- **N=3:** ResNet50, ResNet101, MobileNetV2.
- **N=5:** N=3 plus BERT-base QA and DenseNet121.
- **N=7:** N=5 plus VGG16 and YOLOv5s.

The remaining nine workloads extend the distributed placement catalog. Exact
tensor names, shapes, dtypes, seeds, and parameter counts are available in
[`docs/model_catalog.json`](docs/model_catalog.json) and can be regenerated:

```bash
python tools/report_models.py --include-parameters \
  --output docs/model_catalog.json
```

## Reproducing CoSTM experiments

### Single-GPU N=3/5/7

```bash
for size in 3 5 7; do
  python tools/generate_single_node_arrivals.py \
    --n "${size}" --rps 1 --duration-seconds 60 \
    --output "results/n${size}/arrival.csv"
  python tools/run_single_node.py \
    --n "${size}" --mechanism costm --ddl-aware --hp-policy auto \
    --binary build/costm-native \
    --arrival "results/n${size}/arrival.csv" \
    --artifact-root data/local/v100/artifacts \
    --profile-root data/local/v100/profiles \
    --result-dir "results/n${size}/costm"
  python tools/demo.py --summary "results/n${size}/costm"
done
```

The configurations in `configs/single-node/` freeze model order, batch, SM
candidates, kernel quantum, HP policy, slowdown guards, and arrival defaults.
Use `--hp-policy MODEL_ID` for a fixed HP or omit `--ddl-aware` for the standard
latency scheduler. See [`docs/SINGLE_NODE.md`](docs/SINGLE_NODE.md) for artifact
construction, profile collection, DDL runs, and optional comparison runners.

### Eight logical servers

On an eight-GPU RTX 4090 host, each worker is pinned to exactly one CUDA device.
The controller observes delayed summaries rather than global instantaneous
state. The default trace lasts 60 seconds, uses per-ingress/model Poisson
arrivals, and evaluates load tiers 0.05-1.0; unless stated otherwise, the paper
uses load 0.6 and 5 ms round-trip network cost.

The end-to-end workflow is:

1. Build all 16 SM89 artifacts and the native online worker.
2. Profile model-specific context levels and directional pair interference.
3. Build capacity/interference catalogs and bounded model placements.
4. Generate one immutable arrival trace per experimental cell.
5. Execute online native workers, then report request-level E2E/SLO metrics.

Exact commands, output contracts, pilot runs, publication runs, and resume
semantics are in [`docs/MULTI_NODE.md`](docs/MULTI_NODE.md).

### Paper experiment map

| Experiment | CoSTM mechanism exercised | Native reproduction entry point |
|---|---|---|
| EXP1 | N=3/5/7 latency and throughput | `tools/run_single_node.py` |
| EXP2 | context activation and dynamic DDL response | `scripts/build_costm_profiler.sh`, native runtime |
| EXP3 | SM prediction and batch scaling | `tools/build_model_assets.py`, native profiler/runtime |
| EXP4 | per-model HP speedup | `tools/run_single_node.py --hp-policy MODEL_ID` |
| EXP5 | load-dependent edge SLO and E2E latency | `tools/run_edge_exp5_exp8.py --experiment load` |
| EXP6 | sharing/interference 2×2 ablations | `tools/run_edge_exp5_exp8.py --experiment ablation` |
| EXP7 | network delay and ingress imbalance | `tools/run_edge_exp5_exp8.py --experiment network-absolute` / `imbalance` |
| EXP8 | GPU activity and same-quota interference | native worker logs and `tools/report_edge_exp5_exp8.py` |

The CoSTM paths above run native kernels. The event simulator under
`costm/edge/` is used only for deterministic policy validation and explicitly
labeled simulation studies; it is never silently mixed with native results.
See [`docs/RESULT_PROVENANCE.md`](docs/RESULT_PROVENANCE.md).

## Plotting

The included aggregate data and plotting scripts reproduce the paper figures
without exposing raw request traces or private machine paths:

```bash
python -m pip install -r requirements/plot.txt
./scripts/reproduce_figures.sh results/figures
```

`figures/exp1_exp8_metrics.json` contains rounded aggregate statistics, not raw
native evidence. Independent performance reproduction should rerun the native
pipelines and calculate fresh statistics from their result directories.

## Optional comparison reproduction

Comparison runners, process adapters, MPS controls, and the external-runtime
compatibility patch are intentionally retained. They consume the same model,
batch, arrival, artifact/profile identity, and metric contracts as CoSTM.
Because some comparison sources are not redistributed, setup and provenance
requirements differ; follow [`docs/BASELINES.md`](docs/BASELINES.md) and
[`THIRD_PARTY.md`](THIRD_PARTY.md) rather than treating those integrations as
part of the CoSTM core.

## Reproducibility

Before publishing or reporting results, run:

```bash
./scripts/smoke_test.sh --with-figures
python tools/audit_anonymity.py
python tools/check_release.py
```

Native result directories are append-free and hash-bound. Warmups are excluded;
timeouts remain in offered counts; P50/P95/P99 are computed from per-request
samples. The full evidence and statistical contract is in
[`docs/REPRODUCIBILITY.md`](docs/REPRODUCIBILITY.md).

## License and attribution

CoSTM code is released under the MIT License. Optional integrations and
third-party dependencies retain their upstream licenses. The implementation
was informed by prior GPU-sharing systems; the release includes only our own
runtime plus clearly bounded adapters and compatibility material. See
[`THIRD_PARTY.md`](THIRD_PARTY.md) for precise attribution.
