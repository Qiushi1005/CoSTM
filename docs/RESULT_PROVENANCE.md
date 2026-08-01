# Result provenance

This document prevents aggregate plotting inputs, simulations, fitted curves,
and direct-native measurements from being conflated.

| Asset | Hardware / mode | Evidence class | Suitable claim |
|---|---|---|---|
| `figures/exp1_exp8_metrics.json` | V100 and eight RTX 4090 GPUs | three-significant-digit paper aggregates | replot EXP1–EXP8 only; not a raw-evidence audit |
| `tools/run_edge_experiment.py` | no native worker required | deterministic event simulation | debugging, placement validation, controlled simulation only |
| `tools/run_edge_native_replay.py` | native worker replay | hardware-in-the-loop replay of simulated batch events | diagnostic replay, not causal online routing |
| `tools/run_edge_exp5_exp8.py` | eight native workers | causal direct-native online execution | final edge performance when run with publication stage |

## Included aggregate boundary

The one retained JSON contains only values needed by the plots. It excludes
request samples, repeat-level results, source paths, evidence hashes, GPU
identifiers, process maps, and timestamps. EXP6 has no distributed CDF sample;
the figure therefore uses the available offload-rate and control-overhead
statistics. EXP8 GPU activity remains an aggregate of the formal sampling
window, and its profile-tail metric remains relative to isolated same-profile
P95 rather than unrestricted execution.

## Simulation boundary

The edge simulator uses the same contract, workload, placement, capacity, and
policy interfaces as the online controller. It is useful for deterministic
logic tests and for policies that cannot be mapped exactly onto the native
worker. Simulation outputs must retain their own evidence label. A table must
not combine simulated InSS values with direct-native values without marking
each row.

The current EXP5–EXP8 runner maps all four named algorithms to explicit native
worker modes and records them as direct-native evidence. The older generic
`run_four_algorithm_load_sweep.py` includes a causal simulation path for InSS;
its results must remain labeled simulation and should not replace the native
EXP5–EXP8 matrix.

## Fitted data boundary

EXP3(b) stores rounded measured batch points. Its plotted latency and throughput
lines are visual regressions over those points. No fitted point may be
presented as a GPU request sample or included in quantile computation.

## Sanitization

`tools/sanitize_evidence.py` remains available for a reproducer's own evidence
tree. The anonymous release excludes original raw trees because they contain
machine paths, GPU UUIDs, process maps, and large files. The bundled aggregate
is sufficient for deterministic replotting but not for an independent audit of
every request. A full performance reproduction must rerun the documented
native matrix and regenerate statistics from that new evidence tree.

To prepare locally reproduced aggregate data:

1. Generate tables from raw evidence using a reporting tool.
2. Verify row counts and source hashes.
3. Run `tools/sanitize_evidence.py` on a copy of the aggregate files.
4. Compute the required figure statistics from that sanitized copy.
5. Keep those new results outside this repository unless intentionally
   publishing a replacement aggregate.
