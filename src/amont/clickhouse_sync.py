"""ClickHouse Cloud HTTP/8443 TLS dual-write & read-only SQL audit adapter."""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path
from typing import Any

from amont.config import AppSettings


class ClickHouseAdapter:
    """Thin fail-loud ClickHouse Cloud client mirroring `sql/clickhouse_schema.sql`."""

    def __init__(self, settings: AppSettings) -> None:
        if not settings.clickhouse_host or not settings.clickhouse_password:
            raise ValueError("CLICKHOUSE_CONFIG_MISSING: set CLICKHOUSE_HOST and CLICKHOUSE_PASSWORD")
        try:
            import clickhouse_connect
        except ImportError as exc:
            raise RuntimeError("CLICKHOUSE_CONNECT_MISSING: install clickhouse-connect") from exc
        self.db = settings.clickhouse_database
        self.client = clickhouse_connect.get_client(
            host=settings.clickhouse_host,
            port=settings.clickhouse_port,
            username=settings.clickhouse_user,
            password=settings.clickhouse_password,
            secure=True,
            connect_timeout=15,
            send_receive_timeout=60,
        )

    def ping(self) -> dict[str, Any]:
        row = self.client.query("SELECT version(), currentUser(), toString(now('UTC'))").first_row
        return {"ok": True, "version": row[0], "user": row[1], "utc": row[2]}

    def apply_schema(self, schema_sql_path: Path) -> int:
        raw = schema_sql_path.read_text(encoding="utf-8")
        # Strip -- comments and execute each semicolon-terminated statement
        cleaned_lines = [ln for ln in raw.splitlines() if not ln.strip().startswith("--")]
        stmts = [s.strip() for s in "\n".join(cleaned_lines).split(";") if s.strip()]
        for stmt in stmts:
            self.client.command(stmt)
        return len(stmts)

    def _raw_insert_ndjson(self, table: str, records: list[dict[str, Any]]) -> int:
        if not records:
            return 0
        payload = ("\n".join(json.dumps(r, ensure_ascii=False) for r in records) + "\n").encode("utf-8")
        self.client.raw_insert(
            table=f"{self.db}.{table}",
            insert_block=payload,
            fmt="JSONEachRow",
            settings={"date_time_input_format": "best_effort"},
        )
        return len(records)

    def upsert_dams(self, dams: list[dict[str, Any]]) -> int:
        now = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d %H:%M:%S")
        recs = []
        for d in dams:
            target_st = next(
                (s["code_station"] for s in d.get("stations", []) if s.get("role") == "target"),
                d["stations"][0]["code_station"] if d.get("stations") else "",
            )
            recs.append({
                "dam_id": d["id"],
                "name": d["name"],
                "river": d["river"],
                "operator": d["operator"],
                "regime": d["regime"],
                "dam_type": d["dam_type"],
                "capacity_hm3": float(d["capacity_hm3"]),
                "lat": float(d["lat"]),
                "lon": float(d["lon"]),
                "target_station": target_st,
                "updated_at": now,
            })
        return self._raw_insert_ndjson("dams", recs)

    def upsert_observations(self, rows: list[tuple[str, str, str, str, str, float | None]]) -> int:
        recs = [
            {
                "dam_id": r[0],
                "code_station": r[1],
                "role": r[2],
                "grandeur": r[3],
                "ts": r[4].replace("T", " ").replace("Z", ""),
                "value": r[5],
            }
            for r in rows
        ]
        return self._raw_insert_ndjson("observations_hourly", recs)

    def upsert_meteo(self, rows: list[tuple[str, str, int, float | None, float | None, float | None]]) -> int:
        recs = [
            {
                "dam_id": r[0],
                "ts": r[1].replace("T", " ").replace("Z", ""),
                "is_forecast": int(r[2]),
                "precipitation": r[3],
                "snowfall": r[4],
                "temperature_2m": r[5],
            }
            for r in rows
        ]
        return self._raw_insert_ndjson("meteo_hourly", recs)

    def insert_sealed_forecasts(self, items: list[dict[str, Any]]) -> int:
        recs = [
            {
                "seal_id": it["seal_id"],
                "dam_id": it["dam_id"],
                "code_station": it["code_station"],
                "arm": it["arm"],
                "model_id": it["model_id"],
                "issued_at": it["issued_at"].replace("T", " ").replace("Z", ""),
                "target_time": it["target_time"].replace("T", " ").replace("Z", ""),
                "horizon_h": int(it["horizon_h"]),
                "q10": float(it["q10"]),
                "q50": float(it["q50"]),
                "q90": float(it["q90"]),
                "q10_conformal": float(it["q10_conformal"]),
                "q90_conformal": float(it["q90_conformal"]),
                "meteo_is_live": 1 if it.get("meteo_is_live", True) else 0,
                "compute_ms": float(it.get("compute_ms", 0.0)),
                "payload_json": it["payload_json"],
                "sealed_at": (it.get("sealed_at") or "1970-01-01T00:00:00Z").replace("T", " ").replace("Z", ""),
                "provenance": it.get("provenance") or "",
            }
            for it in items
        ]
        return self._raw_insert_ndjson("forecasts_sealed", recs)

    # ---- read side (used by the API cache and by the worker to rebuild its history) ----
    def fetch_observations(self, since: str) -> list[tuple[Any, ...]]:
        res = self.client.query(
            f"SELECT dam_id, code_station, role, grandeur, toString(ts), value "
            f"FROM {self.db}.observations_hourly FINAL WHERE ts >= toDateTime(%(since)s, 'UTC')",
            parameters={"since": since},
        )
        return [tuple(r) for r in res.result_rows]

    def fetch_sealed(self, since_created: str) -> list[dict[str, Any]]:
        res = self.client.query(
            f"SELECT seal_id, dam_id, code_station, arm, model_id, toString(issued_at) AS issued_at, "
            f"toString(target_time) AS target_time, horizon_h, q10, q50, q90, q10_conformal, q90_conformal, "
            f"meteo_is_live, compute_ms, payload_json, toString(created_at) AS created_at, "
            f"if(provenance = '', '', toString(sealed_at)) AS sealed_at, provenance "
            f"FROM {self.db}.forecasts_sealed WHERE created_at >= toDateTime(%(since)s, 'UTC')",
            parameters={"since": since_created},
        )
        return [dict(zip(res.column_names, r)) for r in res.result_rows]

    def fetch_live_sensor_checks(self, limit: int = 200) -> list[dict[str, Any]]:
        res = self.client.query(
            f"SELECT check_id, dam_id, code_station, toString(checked_at) AS checked_at, status, reason_code, "
            f"evidence_json, trace_id FROM {self.db}.sensor_checks WHERE is_simulation = 0 "
            f"ORDER BY checked_at DESC LIMIT {int(limit)}"
        )
        return [dict(zip(res.column_names, r)) for r in res.result_rows]

    def record_sensor_check(self, rec: dict[str, Any]) -> int:
        return self._raw_insert_ndjson("sensor_checks", [rec])

    def add_operator_log(self, rec: dict[str, Any]) -> int:
        return self._raw_insert_ndjson("operator_log", [rec])

    def close(self) -> None:
        self.client.close()
