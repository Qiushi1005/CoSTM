# Eight-GPU / eight-logical-server reproduction

## Execution model

The experiment uses one host with eight physical RTX 4090 GPUs. GPU `i` is
treated as logical server `serveri`; this is process/device isolation, not
virtualization. Every server owns one persistent native worker and exports a
compact delayed state record. The controller may know queue depth, resident
models, available context tiers, predicted finish time, batching deadline,
and interference confidence, but it never reads another server's private CUDA
state directly.

Requests are generated before execution as per-ingress, per-model Poisson
events with timestamps. A request may execute locally, wait for a batch, cause
a bounded local resource adjustment, or be offloaded. E2E latency is measured
from the original arrival timestamp through queueing, batch wait, network,
native GPU execution, and completion.

## Frozen experiment contract

- 8 physical GPUs / 8 logical servers; 128 SM and 24,564 MiB declared per GPU.
- 16 models: the seven core models have demand weight 2, the nine extended
  models weight 1.
- 5 replicas per core model and 3 replicas per extended model (62 replicas).
- 7–8 resident models per server; each ingress receives 9–12 model types.
- 60-second workload; load tiers `0.05,0.1,0.2,0.4,0.6,0.8,1.0`.
- Default experiment point: rho 0.6, 5 ms total network delay, ingress CV 0.5.
- DDL: `max(10 ms, 2 × isolated-full-GPU P99)`.
- Offload cost is included in the E2E deadline calculation.

The machine-readable summary is `configs/multi-node/paper.json`.

## 1. Build SM89 artifacts and native tools

Install the Python environment from the main README and CUDA 11.8.89 under
`/usr/local/cuda-11.8`, or set `COSTM_ADA_CUDA_ROOT` to the exact toolkit.

```bash
export COSTM_ADA_CUDA_ROOT=/usr/local/cuda-11.8
python tools/build_model_assets.py \
  --target sm_89 --artifact-root data/local/ada4090/artifacts

mkdir -p build/ada4090
./scripts/build_costm_profiler.sh \
  build/ada4090/costm-kernel-profiler
./scripts/build_costm_worker.sh \
  build/ada4090/costm-online-worker
./scripts/build_edge_pair_profiler.sh \
  build/ada4090/costm-pair-profiler
```

`build_ada4090_model16_assets.py` is retained as a resumable convenience
wrapper; `build_model_assets.py` is the portable from-scratch builder.

## 2. Profile the broad context grid

The broad grid is profiled in bounded groups so one model never creates all 13
contexts at once. Eight models can be profiled concurrently, one per GPU.

```bash
python tools/profile_edge_contexts.py \
  --catalog models/catalog.json \
  --asset-root data/local/ada4090 \
  --profiler build/ada4090/costm-kernel-profiler \
  --output-root data/local/ada4090/candidate_profiles \
  --sm 4,8,12,16,24,32,48,54,64,72,80,96,128 \
  --gpus 0,1,2,3,4,5,6,7 \
  --maximum-contexts-per-run 5 --warmups 5 --repeats 20 --resume
```

Selection retains 3–5 contexts per model. It removes tiers that cannot leave
the configured DDL service budget, keeps a concurrency fallback where
possible, preserves curve endpoints, and compresses latency plateaus. This
prevents both unusably low SM tiers and excessive resident-context memory.

## 3. Prepare the suite and select resident contexts

```bash
python tools/prepare_ada4090x8_edge_demo.py \
  --catalog models/catalog.json \
  --asset-root data/local/ada4090 \
  --profile-root data/local/ada4090/candidate_profiles \
  --output-root results/edge-suite \
  --duration-seconds 60 --ddl-floor-ms 10 --replace
```

This produces the contract, capacity curves, context selections, demand
matrix, four placement variants, and all load-tier traces. Without a measured
CSV, the initial interference catalog is an explicitly modeled bootstrap and
must not be reported as measured interference.

## 4. Collect directional interference

```bash
python tools/collect_edge_interference.py \
  --contract results/edge-suite/edge_contract.json \
  --capacity results/edge-suite/capacity_catalog.json \
  --binary build/ada4090/costm-pair-profiler \
  --result-dir results/interference-raw \
  --gpus 0,1,2,3,4,5,6,7 --max-sm-pairs 8 \
  --warmups 5 --repeats 20 --resume
```

The collector measures both victim directions for representative legal SM
pairs and writes a measured CSV. Rebuild the completed interference catalog
and regenerate the suite/placement with that CSV:

```bash
python tools/profile_edge_interference.py \
  --contract results/edge-suite/edge_contract.json \
  --capacity results/edge-suite/capacity_catalog.json \
  --measured-csv results/interference-raw/measured_interference.csv \
  --output results/edge-suite/interference_catalog.json --replace

python tools/prepare_ada4090x8_edge_demo.py \
  --catalog models/catalog.json \
  --asset-root data/local/ada4090 \
  --profile-root data/local/ada4090/candidate_profiles \
  --output-root results/edge-suite-final \
  --duration-seconds 60 --ddl-floor-ms 10 \
  --measured-csv results/interference-raw/measured_interference.csv --replace
```

## 5. Fast native acceptance

Run a 15-second pilot first. This catches wrong placements, missing contexts,
protocol errors, MPS quota mismatches, and insufficient request capacity before
the full matrix.

```bash
commit=$(git rev-parse HEAD)
python tools/run_edge_exp5_exp8.py \
  --suite-root results/edge-suite-final \
  --result-root results/edge-pilot \
  --worker-binary build/ada4090/costm-online-worker \
  --source-commit "${commit}" --run-stage pilot \
  --experiment canonical --algorithm costm --load-tier 0.6 --warmup 2 --resume
```

Inspect `summary.json`, `manifest.json`, `request_events.csv`,
`batch_events.csv`, and all eight worker audit directories before continuing.

## 6. Full direct-native matrix

```bash
commit=$(git rev-parse HEAD)
python tools/run_edge_exp5_exp8.py \
  --suite-root results/edge-suite-final \
  --result-root results/edge-publication \
  --worker-binary build/ada4090/costm-online-worker \
  --source-commit "${commit}" --run-stage publication \
  --experiment all --warmup 2 --resume

python tools/report_edge_exp5_exp8.py \
  --result-root results/edge-publication \
  --output-root results/edge-publication/tables
```

Use `--algorithm`, `--load-tier`, `--network-total-ms`, `--ingress-cv`, or
`--ablation-cell` to run one cell during debugging. Do not aggregate pilot and
publication stages.

## Algorithm presets and ablations

| Preset | Placement / routing | Local GPU control |
|---|---|---|
| `costm` | directional confidence-aware interference + marginal cost | risk-aware spatiotemporal context switching |
| `inss_adapted` | interference-aware placement + symmetric finish prediction | coarse time/space sharing |
| `jellyfish_adapted` | load/SLO/network placement and dispatch | exclusive full-GPU execution |
| `jsas_mtmgs_adapted` | load/resource finish prediction | static/demand-weighted MPS quotas |

The 2×2 ablation toggles (G) fine-grained GPU sharing and (I) cooperative
interference awareness: G0I0, G1I0, G0I1, and full CoSTM G1I1. Policy families
are independent modules in `costm/edge/policies.py`, `presets.py`,
`placement.py`, and `resources.py`.

## Evidence rules

- A native cell is valid only when all eight workers start, execute real
  batches, stop cleanly, and bind their binary/profile/placement/trace hashes.
- `nvidia-smi dmon` utilization is sampled only inside the formal window.
- Network delay is applied per offloaded request; increasing the configured
  delay cannot regenerate an easier workload or change request identities.
- Simulation output from `tools/run_edge_experiment.py` is diagnostic and must
  carry a simulation label. It is not interchangeable with online native
  evidence.
