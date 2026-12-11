# Architecture & Design

## System Overview

`bamboo_press_align` aligns hot-press telemetry and shear bond-strength estimation across multi-daylight bamboo scrimber presses. Hot-press batches arrive in arbitrary chunks—single billets from manual QA pull-tests, micro-batches from PLC scan cycles, full shift dumps, out-of-order network replays, multi-bay sharded streams, or fixed-width frames containing dummy spacer plates. Naive floating-point aggregation produces order-dependent rounding drift, cancellation on high-offset temperature channels, exponential overflow on reliability weights, and stale in-memory buffers after revision rollback.

## Module Dependency Graph

The package enforces a strict acyclic import graph where each subpackage exposes only `contracts.py`, `service.py`, and `__init__.py`:

```text
platen_batch_intake
        │
        ▼
  glue_bond_norm
        │
        ▼
press_shard_combine
     │       │
     ▼       ▼
char_grad_scheduler   void_outlier_fence
     │       │
     └───┬───┘
         ▼
     sample_gate   (clean-sample sufficiency: update / stage / hold)
         │
         ▼
  lamination_wal_db
         │
         ▼
 press_replay_audit   (and top-level pipeline.py -> http_api.py -> cli.py)
```

No circular imports or shared grab-bag helper files exist.

## Press-Loss Quarantine & Sufficiency Decision Policy

When a hot-press loses pressure and the affected bay alarms, the pipeline must keep the
faulty bay from ever touching the formal glue-bond weights while healthy production keeps
flowing. `BambooPressPipeline.ingest_batch` enforces this as an ordered, auditable sequence:

1. **Evidence reduction (full view).** All valid readings are reduced against the head
   normalization baseline solely to feed `void_outlier_fence` drift detection. This aggregate
   is retained for the audit trail but never enters the gradient step.
2. **Quarantine before normalization.** Every bay named in the fence's active quarantine set
   is removed *before* statistics are fitted, so a high-offset faulty channel cannot
   contaminate the shift-anchored mean/variance used to standardize healthy rows.
3. **Clean reduction (formal view).** Only surviving readings are normalized and reduced.
   This clean fixed-point aggregate is the single path into the scheduler and the cumulative
   ledger. A batch containing a quarantined bay therefore converges to the bit-identical
   weights, normalization snapshot, and parity digest of a run where that bay never existed
   (asserted in `test_quarantine_gate_pipeline.py`).
4. **Sufficiency gate (`sample_gate`).** A pure, deterministic policy decides one of three
   explainable actions from the clean sample counts:
   - `update` — the pooled clean samples meet `min_update_samples` and no single bay exceeds
     `max_single_bay_fraction`; the formal weights step once.
   - `stage` — clean data exists but the pool is too small or single-bay dominated. The exact
     fixed-point totals are buffered (scheduler staged buffer) and weights stay untouched, so
     production is not blocked and a high-variance over-fit step is avoided.
   - `hold` — no clean samples survived; nothing is staged or stepped.
   Every verdict carries stable reason codes and a human-readable rationale.
5. **Frozen gradient baseline.** The first micro-batch of a staging sequence freezes the
   normalization snapshot; every later micro-batch in the sequence reduces against the same
   snapshot. Because integer micro-unit addition is associative, flushing the staged pool
   produces the exact aggregate, weights, and parity digest of one full-batch ingestion,
   satisfying the requirement that micro-batch and full-batch training agree even under large
   temperature offsets or constant (zero-variance) moisture channels.
6. **Durable, append-only disposition audit.** Each revision writes a `press_dispositions`
   row in the same `BEGIN IMMEDIATE` transaction, recording the action, drift status,
   quarantined bays, excluded/clean/staged counts, reason codes, and rationale. Rows are never
   deleted, so post-rollback reconciliation can always recover what was decided and why.
   Staged gradient accumulators and the frozen baseline are checkpointed inside
   `lamination_revisions.staged_buffer_json`, restoring exactly after rollback or DB reopen.

## Numerical & Persistence Design

### 1. Canonical Sharding, Masking, and Causal Cutoff
`platen_batch_intake` drops spacer plates (`is_spacer_pad=True`), rejects any non-finite sensor reading (`NaN`, `+Inf`, `-Inf`), enforces `cycle_ts_ms <= causal_cutoff_ts_ms` so future press cycles never leak into current statistics, sorts valid records canonically by `(press_bay, daylight_tier, billet_id, cycle_ts_ms, resin_formula_rev)` prior to deduplication, and assigns deterministic SHA-256 shards.

### 2. High-Offset Shift-Anchored Central Moments
`glue_bond_norm` anchors each feature channel at the first valid platen reading in canonical order using 34-digit `Decimal` arithmetic before forming centered sums of squares. Subtracting the first-valid-platen anchor removes large baseline offsets (such as `1e9 + delta`) prior to squaring, eliminating cancellation loss. Associative cross-tier merging preserves identical mean and variance across arbitrary partition boundaries. Constant channels and empty daylight tiers trigger explicit zero-variance and empty-tier guards instead of dividing by zero.

### 3. Fixed-Point Integer (`10^11`) Associative Reduction & Retraction
`press_shard_combine` quantizes each billet's normalized features, residual, squared error, and 5-element shear gradient into exact `10^11` scaled integers (`ROUND_HALF_EVEN`). Because arbitrary-precision Python integer addition is strictly associative and commutative, single-item, micro-batch, full-batch, shuffled, sharded, and padded reductions produce bit-for-bit identical integer accumulators, float means, weight updates, and SHA-256 parity digests. Late-billet revocation subtracts the exact persisted integer micro-unit aggregate of the revoked batch so the remaining state matches a run that never ingested the revoked batch.

### 4. Lookahead Gradient Scheduling & Rollback Buffer Reset
`char_grad_scheduler` evaluates gradients at lookahead probe weights `w - momentum * v`, applies curing-stage inverse-time learning-rate decay and L2 gradient norm clipping, and enforces active revision checks (`RevisionFenceError`). On rollback, any staged uncommitted micro-batch buffer is atomically cleared while weights and momentum velocity are restored to the target checkpoint.

### 5. Delamination Void Drift Gating & Outlier Quarantine
`void_outlier_fence` normalizes per-bay reliability scores by shifting exponents by the maximum score before exponentiation, avoiding overflow on huge positive scores and all-zero underflow on huge negative scores. Press bays whose robust RMS residual Z-score exceeds the quarantine threshold are registered in a revision-fenced quarantine map. Rolling back to an earlier revision restores the prior drift baseline and clears quarantined bays introduced by superseded revisions.

### 6. SQLite WAL Persistence & Optimistic Locking
`lamination_wal_db` enables `PRAGMA journal_mode=WAL`, `PRAGMA synchronous=NORMAL`, and `PRAGMA foreign_keys=ON`, wrapping all state transitions in `BEGIN IMMEDIATE` transactions. Every commit verifies `batch_key` idempotency (identical payload digest replays cleanly without double-stepping; mismatched payload digest raises `LedgerConflictError`) and checks `expected_revision` against `ledger_head.current_revision` (`OptimisticLockError`). The append-only `press_dispositions` table records the gate/quarantine disposition inside the same transaction and survives rollback; a forward `ALTER TABLE` migration adds `staged_buffer_json` to ledgers created before the staging feature.

### 7. Bounded-Memory Performance Guard
`press_replay_audit.run_performance_guard` normalizes the benchmark to milliseconds per 1,000 billets and compares tracemalloc peak memory against the frozen reference in `config/performance_baseline.json`. Breaches of either the time or memory ceiling return structured violations (and a non-zero CLI exit) instead of silently regressing. Reduction stays single-pass over bounded shard lists, so peak memory grows linearly with item count rather than batch count.

## Phase-2 Evolution Hooks

1. **Multi-Plant WAL Replication**: `lamination_revisions` stores self-contained JSON checkpoints and deterministic `parity_digest` hashes per revision, enabling future primary-replica log shipping without changing core reduction contracts.
2. **Per-Species Resin Stratification**: `PlatenReading` and `NormConfig` can be extended with a `bamboo_species` partition key so separate normalization baselines and curing-decay schedules coexist under one WAL ledger.
3. **Edge PLC Frame Streaming**: `PlatenBatchIntakeService.ingest` accepts any iterable of readings, allowing future binary PLC frame decoders to stream micro-batches with bounded memory.
