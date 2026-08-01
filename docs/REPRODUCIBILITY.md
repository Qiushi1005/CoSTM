# Reproducibility checklist

## Scope

This release supports two reproducibility levels:

1. **Artifact validation:** CPU-only tests, anonymity audit, configuration
   validation, deterministic arrival generation, and reproduction of included
   figures from the compact aggregate summary.
2. **Performance reproduction:** rebuilding native artifacts/profiles and
   executing the single-GPU or eight-GPU matrices on matching hardware.

Performance numbers are not expected to match across V100 and RTX 4090. Never
reuse an artifact/profile across SM70 and SM89.

## Before a run

1. Record the Git commit and confirm `git status --short` is empty.
2. Run `python tools/check_environment.py --mode MODE --strict`.
3. Record `nvidia-smi -q`, GPU persistence/clock settings, driver, CUDA toolkit,
   Python package versions, and visible devices.
4. Confirm the GPU is idle and no unrelated MPS server or CUDA process exists.
5. Build artifacts and profiles in new directories; validate every manifest.
6. Generate one immutable arrival trace and reuse its hash across algorithms.
7. Use identical model order, batch, tensor shapes, RPS, duration, DDL rule,
   network cost, and statistical reducer for a comparison.

## Measurement definitions

- **Queue time:** arrival until a request becomes eligible for its native batch.
- **Batch wait:** eligibility until batch submission; partial batches may launch
  at the deadline/hold limit.
- **Service latency:** native batch/request GPU execution interval.
- **Network latency:** configured offload request/response cost only.
- **E2E latency:** original request arrival to completion, including every term.
- **SLO attainment:** completed by the request DDL divided by offered requests.
- **Goodput:** DDL-met completions per measurement second.
- **P50/P95/P99:** linearly interpolated quantiles of per-request samples, never
  averages of model percentiles unless the table explicitly says so.

Warmups are excluded. Timed-out or incomplete requests remain in offered counts
and are not silently dropped from SLO attainment.

## Model identity

`models/catalog.json` is the source of truth. Each artifact
records model ID, architecture, batch, named input/output tensors, seed,
framework versions, graph/weights hashes, cubin hash, and launch-plan hash.
All weights are deterministic random weights. BERT/RoBERTa/DistilBERT use
explicit local configs; YOLOv5s pins package 7.0.14 and source hashes; VGG16
uses a fixed-input avgpool and pre-transposed export-only classifier adapter.

## Native evidence

A single-GPU result directory must contain at least:

- `summary.json` and `request_latency.csv`;
- artifact/profile/arrival SHA-256 identities;
- model context mappings and actual physical SM count;
- warmup and measurement creation counters;
- context handoff and launch-overhead calibration source;
- memory contract and output-correctness results;
- `run_command.json` written by the portable runner.

An edge online result additionally contains controller/worker manifests,
request and batch events, state snapshots, per-worker audit logs, placement,
capacity/interference catalogs, and workload identity.

## Randomness and repeats

- Catalog seeds are fixed per model.
- Arrival and placement seeds are recorded in configuration/manifests.
- The five-baseline runner uses three repeats and rotates mechanism order.
- The full edge run should use independent repeat seeds while preserving the
  same per-cell trace across algorithms.
- Report per-repeat samples and the stated reducer; do not replace raw repeats
  with a visually convenient value.

## Fast acceptance before a long run

1. `python tools/check_release.py`
2. In the locked environment, run `python -m unittest discover -s tests -p 'test_*.py'`.
3. Build native binaries and run their `--help` commands.
4. Validate one artifact and one profile per architecture.
5. Run a short N=3 cell.
6. On eight GPUs, run a 15-second CoSTM rho-0.6 pilot.
7. Check monotonic invariants: added network delay never lowers an unchanged
   request's E2E latency; offered counts match; all eight workers report; no
   profile is from another device.

Only then start the full matrix.

## Figure reproduction

`scripts/reproduce_figures.sh OUTPUT_DIR` reads the single immutable
`figures/exp1_exp8_metrics.json` file and writes only to `OUTPUT_DIR`. The JSON
contains rounded figure statistics, not raw evidence. Independent performance
reproduction must run the native experiment pipeline and calculate new
statistics from its own result tree.

## Release audit

Before publication run:

```bash
python tools/audit_anonymity.py --deny PRIVATE_TOKEN_1 --deny PRIVATE_TOKEN_2
python tools/check_release.py
git grep -nE '/(home|root)/|ssh-|GPU-[0-9a-f-]{16,}' -- . ':!patches/orion-v100-runtime.patch'
```

Supply private names and project-specific tokens via repeated `--deny`; do not
commit a denylist containing those values.
