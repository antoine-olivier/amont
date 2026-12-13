"""Dual storage layer: zero-ops local SQLite + ClickHouse Cloud HTTP adapter.

Every table mirrors `sql/clickhouse_schema.sql` 1:1 so the UI and Mistral recruiters can inspect
the exact ClickHouse SQL query behind every chart, sealed score, and operator decision.
"""
from __future__ import annotations

import datetime as dt
import json
import sqlite3
import uuid
from pathlib import Path
from typing import Any

from amont.config import ALLOWED_HUMAN_DECISIONS
from amont.readonly import find_prompt_injection, find_valve_order


AUDIT_SQL_TEMPLATES: dict[str, str] = {
    "sealed_duel": """SELECT
    arm,
    multiIf(coalesce(lead_from_sealed_h, horizon_h) <= 6, '1-6h', coalesce(lead_from_sealed_h, horizon_h) <= 12, '7-12h', '13h+') AS band,
    count() AS n_scored,
    round(avg(abs(obs.value - f.q50)), 3) AS mae_m3s,
    round(100.0 * avg(obs.value >= f.q10 AND obs.value <= f.q90), 1) AS cov_raw_pct,
    round(100.0 * avg(obs.value >= f.q10_conformal AND obs.value <= f.q90_conformal), 1) AS cov_conformal_pct
FROM amont_watch.forecasts_sealed AS f
INNER JOIN amont_watch.observations_hourly FINAL AS obs
    ON obs.dam_id = f.dam_id
   AND obs.code_station = f.code_station
   AND obs.grandeur = 'Q'
   AND obs.ts = f.target_time
WHERE obs.value IS NOT NULL
  AND f.provenance = 'prospective'  -- forward score only: replays are not counted
  AND coalesce(f.sensor_status, 'HEALTHY') = 'HEALTHY'
GROUP BY arm, band
ORDER BY band, arm;""",
    "dam_latest_series": """SELECT code_station, role, grandeur, ts, value
FROM amont_watch.observations_hourly FINAL
WHERE dam_id = %(dam_id)s
  AND ts >= now('UTC') - INTERVAL 7 DAY
ORDER BY code_station, ts ASC;""",
    "sensor_checks_live": """SELECT check_id, dam_id, code_station, checked_at, status, reason_code, trace_id
FROM amont_watch.sensor_checks
WHERE is_simulation = 0
ORDER BY checked_at DESC
LIMIT 50;""",
}


class AmontStore:
    """SQLite-backed operational store with optional ClickHouse Cloud dual-write."""

    def __init__(self, sqlite_path: Path, clickhouse_client: Any = None) -> None:
        self.sqlite_path = Path(sqlite_path)
        self.sqlite_path.parent.mkdir(parents=True, exist_ok=True)
        self.ch = clickhouse_client
        self._init_sqlite()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.sqlite_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        return conn

    def _init_sqlite(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS dams (
                    dam_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    river TEXT NOT NULL,
                    operator TEXT NOT NULL,
                    regime TEXT NOT NULL,
                    dam_type TEXT NOT NULL,
                    capacity_hm3 REAL NOT NULL,
                    lat REAL NOT NULL,
                    lon REAL NOT NULL,
                    target_station TEXT NOT NULL,
                    meta_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS observations_hourly (
                    dam_id TEXT NOT NULL,
                    code_station TEXT NOT NULL,
                    role TEXT NOT NULL,
                    grandeur TEXT NOT NULL,
                    ts TEXT NOT NULL,
                    value REAL,
                    PRIMARY KEY (dam_id, code_station, grandeur, ts)
                );
                CREATE TABLE IF NOT EXISTS meteo_hourly (
                    dam_id TEXT NOT NULL,
                    ts TEXT NOT NULL,
                    is_forecast INTEGER NOT NULL DEFAULT 0,
                    precipitation REAL,
                    snowfall REAL,
                    temperature_2m REAL,
                    PRIMARY KEY (dam_id, ts, is_forecast)
                );
                CREATE TABLE IF NOT EXISTS forecasts_sealed (
                    seal_id TEXT PRIMARY KEY,
                    dam_id TEXT NOT NULL,
                    code_station TEXT NOT NULL,
                    arm TEXT NOT NULL,
                    model_id TEXT NOT NULL,
                    issued_at TEXT NOT NULL,
                    target_time TEXT NOT NULL,
                    horizon_h INTEGER NOT NULL,
                    q10 REAL NOT NULL,
                    q50 REAL NOT NULL,
                    q90 REAL NOT NULL,
                    q10_conformal REAL NOT NULL,
                    q90_conformal REAL NOT NULL,
                    meteo_is_live INTEGER NOT NULL DEFAULT 1,
                    compute_ms REAL NOT NULL DEFAULT 0.0,
                    payload_json TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    sealed_at TEXT,
                    provenance TEXT,
                    lead_from_sealed_h INTEGER,
                    sensor_status TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_fc_dam_arm ON forecasts_sealed(dam_id, arm, issued_at);
                CREATE TABLE IF NOT EXISTS sensor_checks (
                    check_id TEXT PRIMARY KEY,
                    dam_id TEXT NOT NULL,
                    code_station TEXT NOT NULL,
                    checked_at TEXT NOT NULL,
                    is_simulation INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL,
                    reason_code TEXT NOT NULL,
                    evidence_json TEXT NOT NULL,
                    trace_id TEXT NOT NULL DEFAULT ''
                );
                CREATE TABLE IF NOT EXISTS sensor_quarantine_state (
                    dam_id TEXT NOT NULL,
                    code_station TEXT NOT NULL,
                    clean_baseline_milli INTEGER NOT NULL DEFAULT 0,
                    clean_count INTEGER NOT NULL DEFAULT 0,
                    consecutive_anomalies INTEGER NOT NULL DEFAULT 0,
                    last_status TEXT NOT NULL DEFAULT 'healthy',
                    frozen_anchor_json TEXT NOT NULL DEFAULT '{}',
                    updated_at TEXT NOT NULL,
                    PRIMARY KEY (dam_id, code_station)
                );
                CREATE TABLE IF NOT EXISTS api_spend (
                    month_utc TEXT PRIMARY KEY,
                    spent_eur REAL NOT NULL DEFAULT 0.0,
                    updated_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS operator_log (
                    entry_id TEXT PRIMARY KEY,
                    dam_id TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    operator_name TEXT NOT NULL,
                    decision TEXT NOT NULL,
                    note TEXT NOT NULL,
                    is_simulation INTEGER NOT NULL DEFAULT 0,
                    trace_id TEXT NOT NULL DEFAULT '',
                    seal_ref TEXT NOT NULL DEFAULT ''
                );
                """
            )
            # Migration for databases created before schema amont-seal-v2 (CREATE IF NOT EXISTS keeps old columns).
            cols = {r["name"] for r in conn.execute("PRAGMA table_info(forecasts_sealed)")}
            for col, col_type in (
                ("sealed_at", "TEXT"),
                ("provenance", "TEXT"),
                ("lead_from_sealed_h", "INTEGER"),
                ("sensor_status", "TEXT"),
            ):
                if col not in cols:
                    conn.execute(f"ALTER TABLE forecasts_sealed ADD COLUMN {col} {col_type}")
            # Prevent duplicate prospective seals on worker retry within the same hour.
            try:
                conn.execute(
                    """CREATE UNIQUE INDEX IF NOT EXISTS idx_fc_unique_prospective
                    ON forecasts_sealed(dam_id, code_station, arm, issued_at, target_time)
                    WHERE provenance = 'prospective'"""
                )
            except sqlite3.IntegrityError:
                # Legacy database already had duplicates: keep readable without crashing boot.
                pass

    def upsert_dams(self, dams: list[dict[str, Any]]) -> int:
        now = dt.datetime.now(dt.timezone.utc).isoformat()
        with self._connect() as conn:
            for d in dams:
                target_st = next(
                    (s["code_station"] for s in d.get("stations", []) if s.get("role") == "target"),
                    d["stations"][0]["code_station"] if d.get("stations") else "",
                )
                conn.execute(
                    """INSERT OR REPLACE INTO dams
                    (dam_id, name, river, operator, regime, dam_type, capacity_hm3, lat, lon, target_station, meta_json, updated_at)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        d["id"], d["name"], d["river"], d["operator"], d["regime"], d["dam_type"],
                        float(d["capacity_hm3"]), float(d["lat"]), float(d["lon"]), target_st,
                        json.dumps(d, ensure_ascii=False), now,
                    ),
                )
        if self.ch is not None:
            self.ch.upsert_dams(dams)
        return len(dams)

    def list_dams(self) -> list[dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute("SELECT meta_json, updated_at FROM dams ORDER BY capacity_hm3 DESC").fetchall()
        out = []
        for r in rows:
            item = json.loads(r["meta_json"])
            item["updated_at"] = r["updated_at"]
            out.append(item)
        return out

    def get_dam(self, dam_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT meta_json, updated_at FROM dams WHERE dam_id = ?", (dam_id,)).fetchone()
        if not row:
            return None
        item = json.loads(row["meta_json"])
        item["updated_at"] = row["updated_at"]
        return item

    def upsert_observations(self, rows: list[tuple[str, str, str, str, str, float | None]]) -> int:
        if not rows:
            return 0
        with self._connect() as conn:
            conn.executemany(
                """INSERT OR REPLACE INTO observations_hourly
                (dam_id, code_station, role, grandeur, ts, value)
                VALUES (?, ?, ?, ?, ?, ?)""",
                rows,
            )
        if self.ch is not None:
            self.ch.upsert_observations(rows)
        return len(rows)

    def upsert_meteo(self, rows: list[tuple[str, str, int, float | None, float | None, float | None]]) -> int:
        if not rows:
            return 0
        with self._connect() as conn:
            conn.executemany(
                """INSERT OR REPLACE INTO meteo_hourly
                (dam_id, ts, is_forecast, precipitation, snowfall, temperature_2m)
                VALUES (?, ?, ?, ?, ?, ?)""",
                rows,
            )
        if self.ch is not None:
            self.ch.upsert_meteo(rows)
        return len(rows)

    def insert_sealed_forecasts(self, items: list[dict[str, Any]], *, trusted_replay: bool = False) -> int:
        """Insert sealed forecasts. A `prospective` item whose target is not after the wall clock is refused.

        `trusted_replay=True` is for copying seals the worker already vetted (ClickHouse -> local cache).
        """
        if not items:
            return 0
        now_dt = dt.datetime.now(dt.timezone.utc)
        now = now_dt.isoformat()
        if not trusted_replay:
            for it in items:
                if it.get("provenance") == "prospective":
                    target = dt.datetime.fromisoformat(it["target_time"].replace("Z", "+00:00"))
                    if target <= now_dt:
                        raise ValueError(
                            f"Prospective seal rejected: target_time {it['target_time']} is not after the UTC clock {now}"
                        )
        with self._connect() as conn:
            conn.executemany(
                """INSERT OR IGNORE INTO forecasts_sealed
                (seal_id, dam_id, code_station, arm, model_id, issued_at, target_time, horizon_h,
                 q10, q50, q90, q10_conformal, q90_conformal, meteo_is_live, compute_ms, payload_json, created_at,
                 sealed_at, provenance, lead_from_sealed_h, sensor_status)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                [
                    (
                        it["seal_id"], it["dam_id"], it["code_station"], it["arm"], it["model_id"],
                        it["issued_at"], it["target_time"], int(it["horizon_h"]),
                        float(it["q10"]), float(it["q50"]), float(it["q90"]),
                        float(it["q10_conformal"]), float(it["q90_conformal"]),
                        1 if it.get("meteo_is_live", True) else 0,
                        float(it.get("compute_ms", 0.0)), it["payload_json"], now,
                        it.get("sealed_at"), it.get("provenance"),
                        int(it["lead_from_sealed_h"]) if it.get("lead_from_sealed_h") is not None else None,
                        it.get("sensor_status"),
                    )
                    for it in items
                ],
            )
        if self.ch is not None:
            self.ch.insert_sealed_forecasts(items)
        return len(items)

    def has_prospective_seal(
        self,
        *,
        dam_id: str,
        code_station: str,
        arm: str,
        issued_at: str,
        target_time: str,
    ) -> bool:
        """Check whether an identical prospective business key was already sealed (retry idempotency)."""
        with self._connect() as conn:
            row = conn.execute(
                """SELECT 1 FROM forecasts_sealed
                WHERE dam_id = ? AND code_station = ? AND arm = ?
                  AND issued_at = ? AND target_time = ? AND provenance = 'prospective'
                LIMIT 1""",
                (dam_id, code_station, arm, issued_at, target_time),
            ).fetchone()
        return row is not None

    def get_sealed_forecast(self, seal_id: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute("SELECT * FROM forecasts_sealed WHERE seal_id = ?", (seal_id,)).fetchone()
        return dict(row) if row else None

    def get_dam_series(self, dam_id: str, limit_hours: int = 168) -> dict[str, Any]:
        with self._connect() as conn:
            obs = conn.execute(
                """SELECT code_station, role, grandeur, ts, value
                FROM observations_hourly WHERE dam_id = ?
                ORDER BY ts DESC LIMIT ?""",
                (dam_id, limit_hours * 8),
            ).fetchall()
            meteo_raw = conn.execute(
                """SELECT ts, is_forecast, precipitation, snowfall, temperature_2m
                FROM meteo_hourly WHERE dam_id = ?
                ORDER BY ts DESC, is_forecast ASC LIMIT ?""",
                (dam_id, (limit_hours + 36) * 2),
            ).fetchall()
            # Deduplicate per timestamp: realized (is_forecast=0) overrides prior forecast (is_forecast=1).
            seen_meteo_ts: set[str] = set()
            meteo = []
            for r in meteo_raw:
                if r["ts"] in seen_meteo_ts:
                    continue
                seen_meteo_ts.add(r["ts"])
                meteo.append(r)
                if len(meteo) >= limit_hours + 24:
                    break
            fcs = conn.execute(
                """SELECT seal_id, arm, issued_at, target_time, horizon_h, q10, q50, q90, q10_conformal, q90_conformal,
                          meteo_is_live, COALESCE(provenance, 'legacy') AS provenance, sealed_at
                FROM forecasts_sealed WHERE dam_id = ?
                ORDER BY issued_at DESC, horizon_h ASC LIMIT 120""",
                (dam_id,),
            ).fetchall()
            chk = conn.execute(
                """SELECT check_id, code_station, checked_at, status, reason_code, evidence_json, trace_id
                FROM sensor_checks WHERE dam_id = ? AND is_simulation = 0
                ORDER BY checked_at DESC LIMIT 1""",
                (dam_id,),
            ).fetchone()
            logs = conn.execute(
                """SELECT entry_id, created_at, operator_name, decision, note, is_simulation, trace_id, seal_ref
                FROM operator_log WHERE dam_id = ?
                ORDER BY created_at DESC LIMIT 20""",
                (dam_id,),
            ).fetchall()

        stations_map: dict[str, list[dict[str, Any]]] = {}
        for r in reversed(obs):
            key = f"{r['code_station']}_{r['grandeur']}"
            stations_map.setdefault(key, []).append({"ts": r["ts"], "value": r["value"], "role": r["role"], "grandeur": r["grandeur"]})

        check_dict = None
        if chk:
            check_dict = dict(chk)
            check_dict["evidence"] = json.loads(check_dict.pop("evidence_json"))
            check_dict["is_simulation"] = False

        return {
            "stations": stations_map,
            "meteo": [dict(r) for r in reversed(meteo)],
            "latest_forecasts": [dict(r) for r in fcs],
            "latest_sensor_check": check_dict,
            "operator_log": [dict(r) for r in logs],
            "audit_sql": AUDIT_SQL_TEMPLATES["dam_latest_series"].replace("%(dam_id)s", f"'{dam_id}'"),
        }

    def record_sensor_check(
        self,
        *,
        dam_id: str,
        code_station: str,
        status: str,
        reason_code: str,
        evidence: dict[str, Any],
        is_simulation: bool = False,
        trace_id: str = "",
    ) -> str:
        check_id = str(uuid.uuid4())
        now = dt.datetime.now(dt.timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """INSERT INTO sensor_checks
                (check_id, dam_id, code_station, checked_at, is_simulation, status, reason_code, evidence_json, trace_id)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (check_id, dam_id, code_station, now, 1 if is_simulation else 0, status, reason_code, json.dumps(evidence, ensure_ascii=False), trace_id),
            )
        if self.ch is not None:
            self.ch.record_sensor_check({
                "check_id": check_id,
                "dam_id": dam_id,
                "code_station": code_station,
                "checked_at": now.replace("T", " ").split("+")[0],
                "is_simulation": 1 if is_simulation else 0,
                "status": status,
                "reason_code": reason_code,
                "evidence_json": json.dumps(evidence, ensure_ascii=False),
                "trace_id": trace_id,
            })
        return check_id

    def add_operator_log(
        self,
        *,
        dam_id: str,
        operator_name: str,
        decision: str,
        note: str,
        is_simulation: bool = False,
        trace_id: str = "",
        seal_ref: str = "",
    ) -> dict[str, Any]:
        if decision not in ALLOWED_HUMAN_DECISIONS:
            raise ValueError(f"Invalid decision {decision!r}; allowed={ALLOWED_HUMAN_DECISIONS}")
        for field_name, field_val in (("note", note), ("operator_name", operator_name)):
            hit = find_valve_order(field_val)
            if hit:
                raise ValueError(f"Read-only safety guardrail blocked valve-order language in {field_name}: {hit!r}")
            inj = find_prompt_injection(field_val)
            if inj:
                raise ValueError(f"Read-only safety guardrail blocked prompt-injection language in {field_name}: {inj!r}")
        for ref_name, ref_val in (("trace_id", trace_id), ("seal_ref", seal_ref)):
            if len(ref_val) > 128 or any(not (ch.isalnum() or ch in "._:-") for ch in ref_val):
                raise ValueError(f"Invalid {ref_name} format or length (> 128 chars or unsafe characters)")
        entry_id = str(uuid.uuid4())
        now = dt.datetime.now(dt.timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """INSERT INTO operator_log
                (entry_id, dam_id, created_at, operator_name, decision, note, is_simulation, trace_id, seal_ref)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (entry_id, dam_id, now, operator_name.strip()[:80], decision, note.strip()[:2000], 1 if is_simulation else 0, trace_id, seal_ref),
            )
        entry = {
            "entry_id": entry_id,
            "dam_id": dam_id,
            "created_at": now,
            "operator_name": operator_name.strip()[:80],
            "decision": decision,
            "note": note.strip()[:2000],
            "is_simulation": bool(is_simulation),
            "trace_id": trace_id,
            "seal_ref": seal_ref,
        }
        if self.ch is not None:
            self.ch.add_operator_log({
                **entry,
                "created_at": now.replace("T", " ").split("+")[0],
                "is_simulation": 1 if is_simulation else 0,
            })
        return entry

    def get_quarantine_state(self, dam_id: str, code_station: str) -> dict[str, Any] | None:
        with self._connect() as conn:
            row = conn.execute(
                """SELECT dam_id, code_station, clean_baseline_milli, clean_count, consecutive_anomalies,
                          last_status, frozen_anchor_json, updated_at
                   FROM sensor_quarantine_state WHERE dam_id = ? AND code_station = ?""",
                (dam_id, code_station),
            ).fetchone()
        if not row:
            return None
        d = dict(row)
        try:
            d["frozen_anchor"] = json.loads(d.pop("frozen_anchor_json") or "{}")
        except Exception:  # noqa: BLE001
            d["frozen_anchor"] = {}
        return d

    def upsert_quarantine_state(
        self,
        *,
        dam_id: str,
        code_station: str,
        clean_baseline_milli: int,
        clean_count: int,
        consecutive_anomalies: int,
        last_status: str,
        frozen_anchor: dict[str, Any] | None = None,
    ) -> None:
        now = dt.datetime.now(dt.timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """INSERT INTO sensor_quarantine_state
                (dam_id, code_station, clean_baseline_milli, clean_count, consecutive_anomalies,
                 last_status, frozen_anchor_json, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(dam_id, code_station) DO UPDATE SET
                    clean_baseline_milli=excluded.clean_baseline_milli,
                    clean_count=excluded.clean_count,
                    consecutive_anomalies=excluded.consecutive_anomalies,
                    last_status=excluded.last_status,
                    frozen_anchor_json=excluded.frozen_anchor_json,
                    updated_at=excluded.updated_at""",
                (
                    dam_id,
                    code_station,
                    int(clean_baseline_milli),
                    int(clean_count),
                    int(consecutive_anomalies),
                    str(last_status),
                    json.dumps(frozen_anchor or {}, sort_keys=True, separators=(",", ":")),
                    now,
                ),
            )

    def get_monthly_spend(self, month_utc: str | None = None) -> float:
        m = month_utc or dt.datetime.now(dt.timezone.utc).strftime("%Y-%m")
        with self._connect() as conn:
            row = conn.execute("SELECT spent_eur FROM api_spend WHERE month_utc = ?", (m,)).fetchone()
        return float(row["spent_eur"]) if row else 0.0

    def add_monthly_spend(self, amount_eur: float, month_utc: str | None = None) -> float:
        m = month_utc or dt.datetime.now(dt.timezone.utc).strftime("%Y-%m")
        now = dt.datetime.now(dt.timezone.utc).isoformat()
        inc = max(0.0, float(amount_eur))
        with self._connect() as conn:
            conn.execute(
                """INSERT INTO api_spend (month_utc, spent_eur, updated_at) VALUES (?, ?, ?)
                ON CONFLICT(month_utc) DO UPDATE SET
                    spent_eur = api_spend.spent_eur + excluded.spent_eur,
                    updated_at = excluded.updated_at""",
                (m, inc, now),
            )
            row = conn.execute("SELECT spent_eur FROM api_spend WHERE month_utc = ?", (m,)).fetchone()
        return float(row["spent_eur"]) if row else inc

    _DUEL_SQL = """SELECT
                    f.arm AS arm,
                    CASE
                        WHEN COALESCE(f.lead_from_sealed_h, f.horizon_h) <= 6 THEN '1-6h'
                        WHEN COALESCE(f.lead_from_sealed_h, f.horizon_h) <= 12 THEN '7-12h'
                        ELSE '13h+'
                    END AS band,
                    COUNT(*) AS n_scored,
                    AVG(ABS(o.value - f.q50)) AS mae_m3s,
                    100.0 * AVG(CASE WHEN o.value >= f.q10 AND o.value <= f.q90 THEN 1.0 ELSE 0.0 END) AS cov_raw_pct,
                    100.0 * AVG(CASE WHEN o.value >= f.q10_conformal AND o.value <= f.q90_conformal THEN 1.0 ELSE 0.0 END) AS cov_conformal_pct
                FROM forecasts_sealed AS f
                INNER JOIN observations_hourly AS o
                    ON o.dam_id = f.dam_id
                   AND o.code_station = f.code_station
                   AND o.grandeur = 'Q'
                   AND o.ts = f.target_time
                WHERE o.value IS NOT NULL AND {cond}
                GROUP BY f.arm, band
                ORDER BY band, f.arm"""

    @staticmethod
    def _duel_rows(rows: Any) -> list[dict[str, Any]]:
        return [
            {
                "arm": r["arm"],
                "band": r["band"],
                "n_scored": int(r["n_scored"]),
                "mae_m3s": round(float(r["mae_m3s"]), 3),
                "cov_raw_pct": round(float(r["cov_raw_pct"]), 1),
                "cov_conformal_pct": round(float(r["cov_conformal_pct"]), 1),
            }
            for r in rows
        ]

    def realized_observations_digest(self) -> dict[str, Any]:
        """SHA-256 of realized Hub'Eau Q observations currently scoring prospective seals (P2-15 anti-revision anchor)."""
        import hashlib

        with self._connect() as conn:
            rows = conn.execute(
                """SELECT DISTINCT o.dam_id, o.code_station, o.ts, o.value
                FROM observations_hourly AS o
                INNER JOIN forecasts_sealed AS f
                    ON o.dam_id = f.dam_id
                   AND o.code_station = f.code_station
                   AND o.grandeur = 'Q'
                   AND o.ts = f.target_time
                WHERE o.value IS NOT NULL AND f.provenance = 'prospective'
                ORDER BY o.dam_id, o.code_station, o.ts"""
            ).fetchall()
        lines = [f"{r['dam_id']}|{r['code_station']}|{r['ts']}|{round(float(r['value']), 4):.4f}" for r in rows]
        digest = hashlib.sha256("\n".join(lines).encode("utf-8")).hexdigest()
        return {"n_obs": len(lines), "sha256": digest}

    def get_proof_scoreboard(self) -> dict[str, Any]:
        """Score sealed forecasts whose target has a realized observation, split by provenance & sensor health.

        `scored_duel` counts ONLY prospective seals issued on HEALTHY sensors (excluding `SUSPECT_SENSOR`/`UNIT_ERROR`).
        `scored_duel_all_sensors` reports unfiltered prospective scores for audit transparency.
        """
        fwd_healthy = "f.provenance = 'prospective' AND COALESCE(f.sensor_status, 'HEALTHY') = 'HEALTHY'"
        fwd_all = "f.provenance = 'prospective'"
        with self._connect() as conn:
            prospective = conn.execute(self._DUEL_SQL.format(cond=fwd_healthy)).fetchall()
            prospective_all = conn.execute(self._DUEL_SQL.format(cond=fwd_all)).fetchall()
            retro = conn.execute(self._DUEL_SQL.format(cond="(f.provenance IS NULL OR f.provenance != 'prospective')")).fetchall()
            recent_seals = conn.execute(
                """SELECT seal_id, dam_id, code_station, arm, model_id, issued_at, target_time, horizon_h,
                          lead_from_sealed_h, sensor_status, q10, q50, q90,
                          meteo_is_live, COALESCE(provenance, 'legacy') AS provenance, sealed_at
                FROM forecasts_sealed ORDER BY created_at DESC LIMIT 25"""
            ).fetchall()
            counts = conn.execute(
                """SELECT COUNT(*) AS n,
                          COALESCE(SUM(CASE WHEN provenance = 'prospective' THEN 1 ELSE 0 END), 0) AS n_pro,
                          COALESCE(SUM(CASE WHEN provenance = 'retrospective' THEN 1 ELSE 0 END), 0) AS n_retro,
                          COALESCE(SUM(CASE WHEN provenance = 'prospective' AND sensor_status IN ('SUSPECT_SENSOR', 'UNIT_ERROR') THEN 1 ELSE 0 END), 0) AS n_suspect_pro
                FROM forecasts_sealed"""
            ).fetchone()

        n_total = int(counts["n"]) if counts else 0
        n_pro = int(counts["n_pro"]) if counts else 0
        n_retro = int(counts["n_retro"]) if counts else 0
        n_suspect_pro = int(counts["n_suspect_pro"]) if counts else 0
        return {
            "total_sealed_forecasts": n_total,
            "prospective_seals": n_pro,
            "retrospective_seals": n_retro,
            "legacy_seals": n_total - n_pro - n_retro,
            "suspect_sensor_seals_excluded": n_suspect_pro,
            "scored_duel": self._duel_rows(prospective),
            "scored_duel_all_sensors": self._duel_rows(prospective_all),
            "retrospective_duel": self._duel_rows(retro),
            "scoreboard_note": (
                "scored_duel counts only prospective seals issued on HEALTHY sensors (replays and SUSPECT_SENSOR/UNIT_ERROR "
                "seals are separated). Realized observations used for scoring are hashed in realized_observations_digest."
            ),
            "ledger_digest": self.ledger_digest(),
            "realized_observations_digest": self.realized_observations_digest(),
            "recent_seals": [dict(r) for r in recent_seals],
            "audit_sql": AUDIT_SQL_TEMPLATES["sealed_duel"],
        }

    def ledger_digest(self) -> dict[str, Any]:
        """SHA-256 over the sorted ids of all prospective seals: publish it in a dated public commit to anchor them."""
        import hashlib

        with self._connect() as conn:
            ids = [r["seal_id"] for r in conn.execute(
                "SELECT seal_id FROM forecasts_sealed WHERE provenance = 'prospective' ORDER BY seal_id"
            )]
        digest = hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()
        return {"scope": "prospective", "n_seals": len(ids), "sha256": digest}
