"""Read the worker's ClickHouse data into the local SQLite cache used by the API.

Before this module, the worker wrote to ClickHouse (and its own throw-away SQLite) while the API
created an empty SQLite file: the cloud dashboard showed 0 dams, 0 seals. `hydrate_store` copies
recent rows back, bypassing the store's ClickHouse dual-write so nothing is written twice.

Rules that keep the copy faithful:
- ClickHouse datetimes come back as `YYYY-MM-DD HH:MM:SS`; they are converted to the
  `YYYY-MM-DDTHH:MM:SSZ` strings the scoreboard joins on (exact string match).
- `payload_json` is copied byte for byte, so `verify_seal` still passes.
- Dams come from the baked-in catalog (`config/dams_selected.json`), not from ClickHouse, whose
  `dams` table has no station list.
"""
from __future__ import annotations

import datetime as dt
import threading
import time
from typing import Any

from amont.config import AppSettings, load_dam_catalog


def to_iso_z(value: Any) -> str:
    """Normalize a ClickHouse / ISO datetime (str or datetime) to `YYYY-MM-DDTHH:MM:SSZ`."""
    if isinstance(value, dt.datetime):
        d = value if value.tzinfo else value.replace(tzinfo=dt.timezone.utc)
        return d.astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    s = str(value).strip().replace("T", " ").replace("Z", "")
    s = s.split("+")[0].split(".")[0]
    return s.replace(" ", "T") + "Z"


def store_stats(store: Any) -> dict[str, int]:
    with store._connect() as conn:
        return {
            "dams": int(conn.execute("SELECT COUNT(*) FROM dams").fetchone()[0]),
            "observations": int(conn.execute("SELECT COUNT(*) FROM observations_hourly").fetchone()[0]),
            "sealed_forecasts": int(conn.execute("SELECT COUNT(*) FROM forecasts_sealed").fetchone()[0]),
        }


def hydrate_store(
    store: Any,
    adapter: Any,
    *,
    obs_hours: int = 336,
    seal_days: int = 14,
    since_created: str | None = None,
) -> dict[str, Any]:
    """Copy recent observations, seals and live sensor checks from `adapter` into `store` (SQLite only).

    `since_created` (ClickHouse `created_at`, ISO) makes the seal copy incremental.
    """
    now = dt.datetime.now(dt.timezone.utc)
    obs_since = (now - dt.timedelta(hours=obs_hours)).strftime("%Y-%m-%d %H:%M:%S")
    seal_since = since_created or (now - dt.timedelta(days=seal_days)).strftime("%Y-%m-%d %H:%M:%S")

    obs = adapter.fetch_observations(obs_since)
    seals = adapter.fetch_sealed(seal_since)
    checks = adapter.fetch_live_sensor_checks()

    with store._connect() as conn:
        conn.executemany(
            """INSERT OR REPLACE INTO observations_hourly (dam_id, code_station, role, grandeur, ts, value)
            VALUES (?, ?, ?, ?, ?, ?)""",
            [(r[0], r[1], r[2], r[3], to_iso_z(r[4]), None if r[5] is None else float(r[5])) for r in obs],
        )
        conn.executemany(
            """INSERT OR IGNORE INTO forecasts_sealed
            (seal_id, dam_id, code_station, arm, model_id, issued_at, target_time, horizon_h,
             q10, q50, q90, q10_conformal, q90_conformal, meteo_is_live, compute_ms, payload_json, created_at,
             sealed_at, provenance)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            [
                (
                    s["seal_id"], s["dam_id"], s["code_station"], s["arm"], s["model_id"],
                    to_iso_z(s["issued_at"]), to_iso_z(s["target_time"]), int(s["horizon_h"]),
                    float(s["q10"]), float(s["q50"]), float(s["q90"]),
                    float(s["q10_conformal"]), float(s["q90_conformal"]),
                    int(s.get("meteo_is_live", 1)), float(s.get("compute_ms", 0.0)),
                    s["payload_json"],  # byte for byte: verify_seal hashes it
                    to_iso_z(s.get("created_at") or now), (to_iso_z(s["sealed_at"]) if s.get("sealed_at") else None),
                    s.get("provenance") or None,
                )
                for s in seals
            ],
        )
        for c in checks:
            conn.execute(
                """INSERT OR IGNORE INTO sensor_checks
                (check_id, dam_id, code_station, checked_at, is_simulation, status, reason_code, evidence_json, trace_id)
                VALUES (?, ?, ?, ?, 0, ?, ?, ?, ?)""",
                (c["check_id"], c["dam_id"], c["code_station"], to_iso_z(c["checked_at"]),
                 c["status"], c["reason_code"], c["evidence_json"], c.get("trace_id", "")),
            )
    newest = max((str(s.get("created_at") or "") for s in seals), default="") or since_created
    return {"observations": len(obs), "sealed_forecasts": len(seals), "sensor_checks": len(checks), "watermark": newest}


class CloudReader:
    """Keeps the API's local cache fresh from ClickHouse (TTL refresh, loud on failure)."""

    def __init__(self, store: Any, adapter: Any, settings: AppSettings, ttl_s: float = 300.0) -> None:
        self.store = store
        self.adapter = adapter
        self.ttl_s = ttl_s
        self.last_refresh_utc: str | None = None
        self.last_error: str = ""
        self._last_mono = 0.0
        self._watermark: str | None = None
        self._lock = threading.Lock()
        store.upsert_dams(load_dam_catalog(settings.dams_config_path))

    def refresh(self, force: bool = False) -> None:
        with self._lock:
            if not force and self._last_mono and (time.monotonic() - self._last_mono) < self.ttl_s:
                return
            try:
                res = hydrate_store(self.store, self.adapter, since_created=self._watermark)
                self._watermark = res["watermark"] or self._watermark
                self.last_error = ""
                self.last_refresh_utc = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            except Exception as exc:  # noqa: BLE001 - surfaced through /api/health, never silent
                self.last_error = f"{type(exc).__name__}: {exc}"
            self._last_mono = time.monotonic()
