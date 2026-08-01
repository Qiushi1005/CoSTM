# Comparison-method implementation boundary

This artifact distinguishes an original external implementation from a
mechanism-equivalent preset built on the common CoSTM experiment substrate.
That distinction must remain visible in papers, tables, and artifact reports.

## Single-GPU comparison

| Display name | Implementation in this artifact | Boundary |
|---|---|---|
| CoSTM | native kernel-squad runtime | proposed system |
| BLESS | common native substrate with HP, DDL rescue, completion reservation, and CoSTM slowdown guards disabled | BLESS-inspired mechanism ablation; not an official source release |
| iGniter | demand-weighted static SM quotas and interference-derived demand ranking | mechanism-level reproduction; not an official source release |
| Orion | externally supplied snapshot at the fixed commit plus the included compatibility patch | original external runtime code is not redistributed |
| MPS | NVIDIA MPS processes with equal bounded quotas | platform baseline |

All five mechanisms consume the same model identities, arrival trace, batch
shapes, duration, and reducer. The runner rotates execution order and records
the requested and observed MPS allocation.

## Eight-server comparison

The names `Jellyfish`, `InSS-MEC`, and `JSAS-MEC` in figures refer to adapted
policy presets, not vendored official repositories:

| Display name | Placement / routing | GPU control |
|---|---|---|
| CoSTM | directional, confidence-aware interference and marginal E2E/SLO cost | fine-grained spatiotemporal switching and deadline rescue |
| InSS-MEC | interference-aware placement with symmetric finish prediction | coarse time/space sharing |
| Jellyfish | load, SLO, batch wait, and network-aware dispatch | exclusive full-GPU execution |
| JSAS-MEC | load/resource finish prediction | static demand-weighted MPS quotas |

The adapted presets share the same online controller and native worker so that
request generation, network accounting, evidence collection, and model kernels
remain identical. Only the policy axes stated above differ. Do not describe
these presets as byte-for-byte reproductions of unavailable implementations.

`tools/run_edge_exp5_exp8.py` executes all four presets against native workers.
`tools/run_four_algorithm_load_sweep.py` also contains a simulation-only InSS
path for deterministic validation; its output must retain a simulation label.
See `RESULT_PROVENANCE.md` for the evidence boundary.
