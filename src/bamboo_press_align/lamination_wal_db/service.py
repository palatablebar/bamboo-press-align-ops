"""SQLite WAL revision ledger with BEGIN IMMEDIATE locking, idempotency, and rollback."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
from typing import Mapping

from bamboo_press_align.char_grad_scheduler.contracts import WeightState
from bamboo_press_align.glue_bond_norm.contracts import NormalizationSnapshot
from bamboo_press_align.lamination_wal_db.contracts import (
    CommitReceipt,
    DispositionRecord,
    LedgerConfig,
    LedgerConflictError,
    OptimisticLockError,
    RevisionRecord,
    RevocationReceipt,
    RollbackReceipt,
)
from bamboo_press_align.press_shard_combine.contracts import PlatenShardAggregate
from bamboo_press_align.void_outlier_fence.contracts import VoidFenceState


SCHEMA_STMTS: tuple[str, ...] = (
    "CREATE TABLE IF NOT EXISTS ledger_head ("
    "id INTEGER PRIMARY KEY CHECK (id = 1), current_revision INTEGER NOT NULL, max_revision_id INTEGER NOT NULL);",
    "CREATE TABLE IF NOT EXISTS lamination_revisions ("
    "revision_id INTEGER PRIMARY KEY, parent_revision INTEGER, event_type TEXT NOT NULL, batch_key TEXT,"
    " weight_state_json TEXT NOT NULL, norm_snapshot_json TEXT NOT NULL, fence_state_json TEXT NOT NULL,"
    " aggregate_json TEXT NOT NULL, parity_digest TEXT NOT NULL, is_active INTEGER NOT NULL DEFAULT 1,"
    " created_at_ms INTEGER NOT NULL, staged_buffer_json TEXT NOT NULL DEFAULT '{}');",
    "CREATE TABLE IF NOT EXISTS platen_commits ("
    "batch_key TEXT PRIMARY KEY, revision_id INTEGER NOT NULL, payload_digest TEXT NOT NULL,"
    " parity_digest TEXT NOT NULL, sample_count INTEGER NOT NULL, aggregate_json TEXT NOT NULL,"
    " status TEXT NOT NULL DEFAULT 'committed', created_at_ms INTEGER NOT NULL);",
    "CREATE TABLE IF NOT EXISTS revoked_presses ("
    "revocation_id INTEGER PRIMARY KEY AUTOINCREMENT, batch_key TEXT NOT NULL UNIQUE,"
    " revoked_at_revision INTEGER NOT NULL, reason TEXT NOT NULL,"
    " retracted_aggregate_json TEXT NOT NULL, created_at_ms INTEGER NOT NULL);",
    # Append-only disposition audit: never deleted or rewritten, survives rollback.
    "CREATE TABLE IF NOT EXISTS press_dispositions ("
    "disposition_id INTEGER PRIMARY KEY AUTOINCREMENT, batch_key TEXT NOT NULL,"
    " revision_id INTEGER NOT NULL, event_type TEXT NOT NULL, action TEXT NOT NULL,"
    " drift_status TEXT NOT NULL, quarantined_bays_json TEXT NOT NULL,"
    " excluded_sample_count INTEGER NOT NULL, clean_sample_count INTEGER NOT NULL,"
    " staged_sample_count INTEGER NOT NULL, gate_reasons_json TEXT NOT NULL,"
    " rationale TEXT NOT NULL, payload_digest TEXT NOT NULL, created_at_ms INTEGER NOT NULL);",
    "CREATE INDEX IF NOT EXISTS idx_press_dispositions_revision ON press_dispositions(revision_id);",
    "CREATE INDEX IF NOT EXISTS idx_press_dispositions_batch ON press_dispositions(batch_key);",
)

INSERT_REV_SQL = (
    "INSERT INTO lamination_revisions (revision_id, parent_revision, event_type, batch_key,"
    " weight_state_json, norm_snapshot_json, fence_state_json, aggregate_json,"
    " parity_digest, is_active, created_at_ms, staged_buffer_json)"
    " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?);"
)


def _now_ms() -> int:
    return int(time.time() * 1000)


def _dump(obj: dict[str, object]) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


class LaminationWalDbService:
    """Durable SQLite WAL ledger for hot-press revisions, commits, revocations, and rollbacks."""

    def __init__(self, config: LedgerConfig | None = None) -> None:
        self._config = config or LedgerConfig()
        self._lock = threading.RLock()
        timeout_sec = max(0.5, float(self._config.busy_timeout_ms) / 1000.0)
        self._conn = sqlite3.connect(
            self._config.db_path, timeout=timeout_sec, isolation_level=None, check_same_thread=False
        )
        self._conn.row_factory = sqlite3.Row
        for pragma in (
            "PRAGMA journal_mode=WAL;",
            "PRAGMA synchronous=NORMAL;",
            "PRAGMA foreign_keys=ON;",
            f"PRAGMA busy_timeout={int(self._config.busy_timeout_ms)};",
        ):
            self._conn.execute(pragma)
        with self._lock:
            for stmt in SCHEMA_STMTS:
                self._conn.execute(stmt)
            # Forward migration for ledgers created before staged buffers were checkpointed.
            rev_cols = {row[1] for row in self._conn.execute("PRAGMA table_info(lamination_revisions);").fetchall()}
            if "staged_buffer_json" not in rev_cols:
                self._conn.execute(
                    "ALTER TABLE lamination_revisions ADD COLUMN staged_buffer_json TEXT NOT NULL DEFAULT '{}';"
                )

    def journal_mode(self) -> str:
        with self._lock:
            row = self._conn.execute("PRAGMA journal_mode;").fetchone()
            return str(row[0]).lower() if row else ""

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _insert_revision(
        self,
        rev_id: int,
        parent_rev: int | None,
        event_type: str,
        batch_key: str | None,
        weight_state: WeightState,
        norm_snapshot: NormalizationSnapshot,
        fence_state: VoidFenceState,
        aggregate: PlatenShardAggregate,
        parity_digest: str,
        now_ms: int,
        staged_buffer_json: str = "{}",
    ) -> None:
        self._conn.execute(
            INSERT_REV_SQL,
            (
                rev_id, parent_rev, event_type, batch_key,
                _dump(weight_state.to_dict()), _dump(norm_snapshot.to_dict()),
                _dump(fence_state.to_dict()), _dump(aggregate.to_dict()),
                parity_digest, now_ms, staged_buffer_json,
            ),
        )

    def _row_to_revision(self, row: sqlite3.Row) -> RevisionRecord:
        return RevisionRecord(
            revision_id=int(row["revision_id"]),
            parent_revision=int(row["parent_revision"]) if row["parent_revision"] is not None else None,
            event_type=str(row["event_type"]),
            batch_key=str(row["batch_key"]) if row["batch_key"] is not None else None,
            weight_state=WeightState.from_dict(json.loads(str(row["weight_state_json"]))),
            norm_snapshot=NormalizationSnapshot.from_dict(json.loads(str(row["norm_snapshot_json"]))),
            fence_state=VoidFenceState.from_dict(json.loads(str(row["fence_state_json"]))),
            cumulative_aggregate=PlatenShardAggregate.from_dict(json.loads(str(row["aggregate_json"]))),
            parity_digest=str(row["parity_digest"]),
            is_active=bool(int(row["is_active"])),
            created_at_ms=int(row["created_at_ms"]),
            staged_buffer_json=str(row["staged_buffer_json"]) if "staged_buffer_json" in row.keys() else "{}",
        )

    def initialize_genesis(
        self,
        weight_state: WeightState,
        norm_snapshot: NormalizationSnapshot,
        fence_state: VoidFenceState,
        empty_aggregate: PlatenShardAggregate,
        parity_digest: str,
    ) -> RevisionRecord:
        """Idempotently initialize revision 0 checkpoint in the WAL ledger."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                head = self._conn.execute("SELECT current_revision FROM ledger_head WHERE id = 1;").fetchone()
                if head is not None:
                    self._conn.execute("COMMIT;")
                    return self.get_revision(int(head["current_revision"]))
                self._insert_revision(
                    0, None, "init", None, weight_state, norm_snapshot, fence_state,
                    empty_aggregate, parity_digest, _now_ms(),
                )
                self._conn.execute("INSERT INTO ledger_head (id, current_revision, max_revision_id) VALUES (1, 0, 0);")
                self._conn.execute("COMMIT;")
                return self.get_revision(0)
            except Exception:
                self._conn.execute("ROLLBACK;")
                raise

    def current_revision(self) -> int:
        with self._lock:
            row = self._conn.execute("SELECT current_revision FROM ledger_head WHERE id = 1;").fetchone()
            return int(row["current_revision"]) if row is not None else 0

    def get_revision(self, revision_id: int) -> RevisionRecord:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM lamination_revisions WHERE revision_id = ?;", (revision_id,)
            ).fetchone()
            if row is None:
                raise KeyError(f"Revision {revision_id} not found")
            return self._row_to_revision(row)

    def get_commit_aggregate(self, batch_key: str) -> tuple[PlatenShardAggregate, str, int]:
        """Return persisted batch aggregate, status, and revision for a committed batch_key."""
        with self._lock:
            row = self._conn.execute(
                "SELECT aggregate_json, status, revision_id FROM platen_commits WHERE batch_key = ?;", (batch_key,)
            ).fetchone()
            if row is None:
                raise KeyError(f"Batch key {batch_key!r} not found")
            return PlatenShardAggregate.from_dict(json.loads(str(row["aggregate_json"]))), str(row["status"]), int(row["revision_id"])

    def _require_head(self, expected_revision: int, action: str) -> tuple[int, int]:
        head = self._conn.execute("SELECT current_revision, max_revision_id FROM ledger_head WHERE id = 1;").fetchone()
        if head is None:
            raise RuntimeError("Ledger genesis revision not initialized")
        cur_rev, max_rev = int(head["current_revision"]), int(head["max_revision_id"])
        if cur_rev != expected_revision:
            raise OptimisticLockError(f"{action} lock mismatch: expected {expected_revision}, head is {cur_rev}")
        return cur_rev, max_rev

    def _insert_disposition(
        self,
        batch_key: str,
        revision_id: int,
        event_type: str,
        disposition: Mapping[str, object],
        payload_digest: str,
        now_ms: int,
    ) -> None:
        self._conn.execute(
            "INSERT INTO press_dispositions (batch_key, revision_id, event_type, action,"
            " drift_status, quarantined_bays_json, excluded_sample_count, clean_sample_count,"
            " staged_sample_count, gate_reasons_json, rationale, payload_digest, created_at_ms)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);",
            (
                batch_key,
                revision_id,
                event_type,
                str(disposition["action"]),
                str(disposition["drift_status"]),
                json.dumps(sorted(disposition.get("quarantined_bays", [])), separators=(",", ":")),
                int(disposition.get("excluded_sample_count", 0)),
                int(disposition.get("clean_sample_count", 0)),
                int(disposition.get("staged_sample_count", 0)),
                json.dumps(list(disposition.get("gate_reasons", [])), separators=(",", ":")),
                str(disposition.get("rationale", "")),
                payload_digest,
                now_ms,
            ),
        )

    def commit_batch(
        self, batch_key: str, expected_revision: int, payload_digest: str,
        batch_aggregate: PlatenShardAggregate, cumulative_aggregate: PlatenShardAggregate,
        parity_digest: str, weight_state: WeightState,
        norm_snapshot: NormalizationSnapshot, fence_state: VoidFenceState,
        event_type: str = "commit",
        disposition: Mapping[str, object] | None = None,
        register_batch_key: bool = True,
        staged_buffer_json: str = "{}",
    ) -> CommitReceipt:
        """Atomically persist a batch with idempotency, optimistic locking, and audit disposition.

        ``event_type`` distinguishes formal weight commits (``commit``) from batches that were
        ingested and audited but did not step the weights (``stage`` / ``hold``). The optional
        disposition row is written inside the same ``BEGIN IMMEDIATE`` transaction.
        """
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                existing = self._conn.execute("SELECT * FROM platen_commits WHERE batch_key = ?;", (batch_key,)).fetchone()
                if existing is not None and str(existing["status"]) == "committed":
                    if str(existing["payload_digest"]) == payload_digest:
                        self._conn.execute("COMMIT;")
                        return CommitReceipt(
                            batch_key, int(existing["revision_id"]), payload_digest,
                            str(existing["parity_digest"]), int(existing["sample_count"]), True,
                        )
                    raise LedgerConflictError(f"Batch key {batch_key!r} already committed with different payload")

                cur_rev, max_rev = self._require_head(expected_revision, "Commit")
                new_rev, now_ms = max_rev + 1, _now_ms()
                w_fixed = WeightState(weight_state.weights, weight_state.velocity, weight_state.step_index, new_rev)
                f_fixed = VoidFenceState(
                    new_rev, fence_state.observed_batches, fence_state.baseline_mse,
                    fence_state.baseline_mse_var, fence_state.quarantined_bays,
                )
                self._insert_revision(
                    new_rev, cur_rev, event_type, batch_key, w_fixed, norm_snapshot,
                    f_fixed, cumulative_aggregate, parity_digest, now_ms,
                    staged_buffer_json=staged_buffer_json,
                )
                if register_batch_key:
                    self._conn.execute(
                        "INSERT OR REPLACE INTO platen_commits (batch_key, revision_id, payload_digest,"
                        " parity_digest, sample_count, aggregate_json, status, created_at_ms)"
                        " VALUES (?, ?, ?, ?, ?, ?, 'committed', ?);",
                        (batch_key, new_rev, payload_digest, parity_digest, batch_aggregate.sample_count, _dump(batch_aggregate.to_dict()), now_ms),
                    )
                if disposition is not None:
                    self._insert_disposition(
                        batch_key, new_rev, event_type, disposition, payload_digest, now_ms
                    )
                self._conn.execute("UPDATE ledger_head SET current_revision = ?, max_revision_id = ? WHERE id = 1;", (new_rev, new_rev))
                self._conn.execute("COMMIT;")
                return CommitReceipt(batch_key, new_rev, payload_digest, parity_digest, batch_aggregate.sample_count, False)
            except Exception:
                self._conn.execute("ROLLBACK;")
                raise

    def record_revocation(
        self, batch_key: str, expected_revision: int, reason: str,
        updated_cumulative: PlatenShardAggregate, updated_parity_digest: str,
        weight_state: WeightState, norm_snapshot: NormalizationSnapshot, fence_state: VoidFenceState,
    ) -> RevocationReceipt:
        """Revoke a previously committed batch and advance revision atomically."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                cur_rev, max_rev = self._require_head(expected_revision, "Revocation")
                row = self._conn.execute("SELECT * FROM platen_commits WHERE batch_key = ?;", (batch_key,)).fetchone()
                if row is None or str(row["status"]) != "committed":
                    raise LedgerConflictError(f"Batch key {batch_key!r} is not currently committed")
                new_rev, now_ms = max_rev + 1, _now_ms()
                self._conn.execute("UPDATE platen_commits SET status = 'revoked' WHERE batch_key = ?;", (batch_key,))
                self._conn.execute(
                    "INSERT INTO revoked_presses (batch_key, revoked_at_revision, reason,"
                    " retracted_aggregate_json, created_at_ms) VALUES (?, ?, ?, ?, ?);",
                    (batch_key, new_rev, reason, str(row["aggregate_json"]), now_ms),
                )
                self._insert_revision(
                    new_rev, cur_rev, "revocation", batch_key, weight_state, norm_snapshot,
                    fence_state, updated_cumulative, updated_parity_digest, now_ms,
                )
                self._conn.execute("UPDATE ledger_head SET current_revision = ?, max_revision_id = ? WHERE id = 1;", (new_rev, new_rev))
                self._conn.execute("COMMIT;")
                return RevocationReceipt(batch_key, new_rev, reason, int(row["sample_count"]), updated_parity_digest)
            except Exception:
                self._conn.execute("ROLLBACK;")
                raise

    def rollback_to_revision(self, target_revision: int, reason: str = "operator_rollback") -> RollbackReceipt:
        """Atomically roll back ledger head and mark superseded commits as rolled back."""
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE;")
            try:
                head = self._conn.execute("SELECT current_revision FROM ledger_head WHERE id = 1;").fetchone()
                if head is None:
                    raise RuntimeError("Ledger not initialized")
                prev_rev = int(head["current_revision"])
                target_row = self._conn.execute(
                    "SELECT * FROM lamination_revisions WHERE revision_id = ?;", (target_revision,)
                ).fetchone()
                if target_row is None:
                    raise KeyError(f"Target revision {target_revision} does not exist")
                if target_revision > prev_rev:
                    raise ValueError(f"Cannot roll forward from revision {prev_rev} to {target_revision}")
                cur = self._conn.execute(
                    "UPDATE platen_commits SET status = 'rolled_back' WHERE revision_id > ? AND status = 'committed';",
                    (target_revision,),
                )
                self._conn.execute("UPDATE lamination_revisions SET is_active = 0 WHERE revision_id > ?;", (target_revision,))
                self._conn.execute("UPDATE lamination_revisions SET is_active = 1 WHERE revision_id = ?;", (target_revision,))
                self._conn.execute("UPDATE ledger_head SET current_revision = ? WHERE id = 1;", (target_revision,))
                self._conn.execute("COMMIT;")
                return RollbackReceipt(prev_rev, target_revision, reason, max(0, cur.rowcount), self._row_to_revision(target_row))
            except Exception:
                self._conn.execute("ROLLBACK;")
                raise

    def list_commits(self) -> list[dict[str, object]]:
        """List committed, revoked, and rolled-back batches ordered by revision."""
        with self._lock:
            rows = self._conn.execute(
                "SELECT batch_key, revision_id, payload_digest, parity_digest, sample_count, status, created_at_ms"
                " FROM platen_commits ORDER BY revision_id ASC, batch_key ASC;"
            ).fetchall()
            return [dict(r) for r in rows]

    def list_dispositions(
        self,
        batch_key: str | None = None,
        revision_id: int | None = None,
    ) -> list[DispositionRecord]:
        """Return append-only disposition audit rows, optionally filtered by batch or revision.

        Because the table is never rewritten, rows remain queryable after rollback and
        provide the evidence trail required for post-rollback reconciliation.
        """
        with self._lock:
            sql = (
                "SELECT disposition_id, batch_key, revision_id, event_type, action, drift_status,"
                " quarantined_bays_json, excluded_sample_count, clean_sample_count,"
                " staged_sample_count, gate_reasons_json, rationale, payload_digest, created_at_ms"
                " FROM press_dispositions WHERE 1 = 1"
            )
            params: list[object] = []
            if batch_key is not None:
                sql += " AND batch_key = ?"
                params.append(batch_key)
            if revision_id is not None:
                sql += " AND revision_id = ?"
                params.append(revision_id)
            sql += " ORDER BY disposition_id ASC;"
            rows = self._conn.execute(sql, params).fetchall()
            return [
                DispositionRecord(
                    disposition_id=int(r["disposition_id"]),
                    batch_key=str(r["batch_key"]),
                    revision_id=int(r["revision_id"]),
                    event_type=str(r["event_type"]),
                    action=str(r["action"]),
                    drift_status=str(r["drift_status"]),
                    quarantined_bays=tuple(json.loads(str(r["quarantined_bays_json"]))),
                    excluded_sample_count=int(r["excluded_sample_count"]),
                    clean_sample_count=int(r["clean_sample_count"]),
                    staged_sample_count=int(r["staged_sample_count"]),
                    gate_reasons=tuple(json.loads(str(r["gate_reasons_json"]))),
                    rationale=str(r["rationale"]),
                    payload_digest=str(r["payload_digest"]),
                    created_at_ms=int(r["created_at_ms"]),
                )
                for r in rows
            ]
