# Technical Specification

## Data Contracts

### PlatenReading
| Field | Type | Description |
|---|---|---|
| `press_bay` | `str` | Hot-press bay identifier (e.g., `BAY-A`) |
| `daylight_tier` | `int` | Multi-daylight platen tier (`1..32`) |
| `billet_id` | `str` | Unique bamboo billet identifier |
| `cycle_ts_ms` | `int` | Press cycle timestamp in Unix milliseconds |
| `resin_formula_rev` | `int` | Phenolic resin formulation revision |
| `platen_temp_c` | `float` | Platen temperature in °C |
| `hydraulic_mpa` | `float` | Hydraulic pressure in MPa |
| `resin_solids_pct` | `float` | Phenolic resin solids content (%) |
| `strip_moisture_pct` | `float` | Bamboo strip moisture content (%) |
| `target_shear_mpa` | `float` | Reference shear bond strength in MPa |
| `is_spacer_pad` | `bool` | Mask flag for dummy spacer plates (default `false`) |

### Fixed-Point Scale
- Scale factor: `10^11` (`FIXED_SCALE = 100_000_000_000`)
- Quantization rounding mode: `ROUND_HALF_EVEN` via 34-digit `Decimal` context.
- Parity digest: SHA-256 over canonical JSON of integer micro-unit accumulators and sorted per-bay residual accumulators.

## SQLite WAL Schema

- `ledger_head`: Single-row head pointer tracking `current_revision` and strictly monotonic `max_revision_id`.
- `lamination_revisions`: Immutable revision checkpoints containing serialized `weight_state_json`, `norm_snapshot_json`, `fence_state_json`, `aggregate_json`, `parity_digest`, `event_type`, and `is_active`.
- `platen_commits`: Idempotency registry keyed by `batch_key` storing `revision_id`, `payload_digest`, `parity_digest`, `sample_count`, `aggregate_json`, and `status` (`committed`, `revoked`, `rolled_back`). Formal `commit` revisions register a batch_key; `stage`/`hold` revisions do not.
- `revoked_presses`: Audit table recording revoked batches, `revoked_at_revision`, `reason`, and retracted integer micro-unit aggregates.
- `press_dispositions`: Append-only (never deleted/rewritten) audit table recording per-batch `action` (`update`/`stage`/`hold`), `drift_status`, `quarantined_bays_json`, `excluded_sample_count`, `clean_sample_count`, `staged_sample_count`, `gate_reasons_json`, and the human-readable `rationale`. Rows survive rollback for post-rollback reconciliation.
- `lamination_revisions.staged_buffer_json`: Checkpoint of uncommitted staged fixed-point accumulators (gradient/feature/target/squared-error totals, per-bay counts and residual stats) plus the frozen normalization snapshot, enabling exact staged-buffer recovery after rollback or database reopen.

## Sufficiency Gate Contract

`sample_gate.SampleSufficiencyGate.evaluate(GateInput) -> GateDecision` is a pure function of clean counts:

| Input condition | Action | Reason code | Weight effect |
|---|---|---|---|
| `clean_sample_count == 0` | `hold` | `no_clean_samples` | none |
| `staged + clean < min_update_samples` | `stage` | `below_min_update_samples` | none; totals buffered |
| dominant bay fraction (over combined pool) `> max_single_bay_fraction` | `stage` | `single_bay_dominated` | none; totals buffered |
| sufficient and multi-bay | `update` | `sufficient_clean_samples`, `multi_bay_representation` | one fixed-point step |

Isolation invariant: a batch with quarantined bays yields bit-identical weights, normalization, and parity digest to a run where those bays never existed. Parity invariant: micro-batch staged-flush and single full-batch training over the same clean readings produce bit-identical `parity_digest` and `weight_digest`, including under ~1e9 temperature offsets and constant (zero-variance) moisture.

## HTTP API Specification

| Method | Path | Request Body | Success Status | Error Statuses |
|---|---|---|---|---|
| `GET` | `/healthz` | None | `200 OK` | — |
| `GET` | `/routes` | None | `200 OK` | — |
| `GET` | `/api/v1/platen/state` | None | `200 OK` | — |
| `GET` | `/api/v1/platen/dispositions` | None (query: `batch_key?`, `revision_id?`) | `200 OK` | `400` |
| `POST` | `/api/v1/platen/batches` | `{batch_key, readings, expected_revision?, causal_cutoff_ts_ms?}` | `200 OK` | `400`, `409` |
| `POST` | `/api/v1/platen/rollback` | `{target_revision, reason?}` | `200 OK` | `400`, `409` |
| `POST` | `/api/v1/platen/audit` | `{count?, seed?}` | `200 OK` | `400` |

Conflict responses (`409 Conflict`) return `{"error": "...", "error_type": "OptimisticLockError" | "LedgerConflictError" | "RevisionFenceError" | "FenceRevisionError"}`.

## CLI Specification

- `python3 -m bamboo_press_align demo [--db PATH]`: Ingests two synthetic hot-press batches and emits JSON state summary.
- `python3 -m bamboo_press_align bench [--items N] [--batches B] [--shards S]`: Runs `tracemalloc` benchmark reporting throughput, P95 batch latency in ms, and peak memory in KiB.
- `python3 -m bamboo_press_align fault-replay [--shards S]`: Executes six-mode parity, late revocation, rollback fencing, idempotency, and optimistic lock checks; exits `0` on full pass, `1` otherwise.
- `python3 -m bamboo_press_align perf-guard [--items N] [--batches B] [--shards S]`: Runs the benchmark and enforces per-1,000-billet elapsed-time and tracemalloc peak-memory ceilings from `config/performance_baseline.json`; exits non-zero with structured violations on regression.
- `python3 -m bamboo_press_align serve [--host H] [--port P] [--db PATH] [--shards S]`: Launches standard-library `ThreadingHTTPServer`.

### Batch Response Decision Fields

`POST /api/v1/platen/batches` returns, alongside the revision and parity digests:
`event_type` (`commit`/`stage`/`hold`), `weights_updated`, `clean_samples`,
`quarantined_excluded_samples`, `full_batch_parity_digest` (evidence-only),
`clean_batch_parity_digest` (formal path), `flushed_sample_count`, `staged_buffer`,
`quarantined_bays`, and a `gate_decision` object containing `action`, `reasons`,
`dominant_bay`, sample counts, and the explainable `rationale`.

## Phase-2 Extension Targets

- Binary snapshot compaction for long-running WAL databases exceeding 100k revisions.
- Multi-target outputs adding thickness-swell percentage alongside shear bond strength.
- Authenticated webhook notifications on `quarantine_triggered` drift decisions.
