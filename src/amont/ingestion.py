"""Live public telemetry ingestion: Hub'Eau v2 (Q m3/s, H m, UTC) + Open-Meteo hourly weather."""
from __future__ import annotations

import datetime as dt
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

import numpy as np

HUBEAU = "https://hubeau.eaufrance.fr/api/v2/hydrometrie"
OPEN_METEO = "https://api.open-meteo.com/v1/forecast"
UA = "amont-live-worker/0.1 (public hydrology watch)"


def convert_hubeau_value(raw_value: float, grandeur: str) -> float:
    """Hub'Eau serves Q in L/s (-> m3/s) and H in mm (-> m). Fail-loud on unknown grandeur."""
    g = grandeur.upper()
    if g == "Q":
        val = float(raw_value) / 1000.0
        if val < 0:
            raise ValueError(f"Negative discharge Q rejected: {val} m3/s")
        return val
    if g == "H":
        return float(raw_value) / 1000.0
    raise ValueError(f"Unsupported Hub'Eau grandeur: {grandeur!r}")


def _http_get_json(url: str, tries: int = 3, timeout: int = 30) -> dict[str, Any]:
    delay = 1.5
    last_err: Exception | None = None
    for attempt in range(1, tries + 1):
        req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            last_err = exc
            if exc.code in (400, 401, 403, 404):
                break
            if attempt < tries:
                time.sleep(delay)
                delay *= 2
        except Exception as exc:  # noqa: BLE001
            last_err = exc
            if attempt < tries:
                time.sleep(delay)
                delay *= 2
    raise RuntimeError(f"INGEST_HTTP_ERROR url={url} err={type(last_err).__name__}: {last_err}")


def fetch_station_hourly_audited(
    code_station: str,
    grandeur: str,
    grid_start: dt.datetime,
    n_hours: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Fetch Hub'Eau observations_tr onto an exact hourly UTC grid with explicit anomaly audit counts.

    Unlike v1 (which silently dropped negative discharge readings as `NaN`), this surfaces every
    rejected negative reading in `audit["negative_rejected"]` so the detector never misses it.
    """
    since_iso = grid_start.strftime("%Y-%m-%dT%H:%M:%SZ")
    params = urllib.parse.urlencode({
        "code_entite": code_station,
        "grandeur_hydro": grandeur,
        "date_debut_obs": since_iso,
        "size": 20000,
        "sort": "asc",
        "fields": "date_obs,resultat_obs",
    })
    url: str | None = f"{HUBEAU}/observations_tr?{params}"
    buckets: dict[int, list[float]] = {}
    negative_rejected = 0
    invalid_rows = 0
    pages = 0
    while url and pages < 8:
        payload = _http_get_json(url)
        pages += 1
        for row in payload.get("data") or []:
            v = row.get("resultat_obs")
            ts = row.get("date_obs")
            if v is None or not ts:
                continue
            try:
                val = convert_hubeau_value(float(v), grandeur)
            except ValueError as exc:
                if "Negative discharge" in str(exc):
                    negative_rejected += 1
                else:
                    invalid_rows += 1
                continue
            t = dt.datetime.fromisoformat(ts.replace("Z", "+00:00"))
            idx = int((t - grid_start).total_seconds() // 3600)
            if 0 <= idx < n_hours:
                buckets.setdefault(idx, []).append(val)
        url = payload.get("next")

    arr = np.full(n_hours, np.nan, dtype=np.float32)
    for idx, vals in buckets.items():
        arr[idx] = float(sum(vals) / len(vals))
    return arr, {"negative_rejected": negative_rejected, "invalid_rows": invalid_rows, "pages": pages}


def fetch_station_hourly(
    code_station: str,
    grandeur: str,
    grid_start: dt.datetime,
    n_hours: int,
) -> np.ndarray:
    """Fetch Hub'Eau observations_tr onto an exact hourly UTC grid (`NaN` for missing hours, never 0)."""
    arr, _audit = fetch_station_hourly_audited(code_station, grandeur, grid_start, n_hours)
    return arr


def fetch_open_meteo_grid(
    lat: float,
    lon: float,
    grid_start: dt.datetime,
    n_hours_past: int,
    future_hours: int = 24,
) -> dict[str, np.ndarray]:
    """Fetch past + known-future Open-Meteo hourly weather aligned to `grid_start` UTC."""
    total = n_hours_past + future_hours
    params = urllib.parse.urlencode({
        "latitude": f"{lat:.4f}",
        "longitude": f"{lon:.4f}",
        "past_days": max(1, min(31, (n_hours_past // 24) + 2)),
        "forecast_days": max(1, min(7, (future_hours // 24) + 2)),
        "hourly": "precipitation,snowfall,temperature_2m",
        "timezone": "UTC",
    })
    payload = _http_get_json(f"{OPEN_METEO}?{params}")
    hourly = payload.get("hourly") or {}
    times = hourly.get("time") or []
    if not times:
        raise RuntimeError(f"METEO_EMPTY_RESPONSE lat={lat} lon={lon}")
    out = {k: np.full(total, np.nan, dtype=np.float32) for k in ("precipitation", "snowfall", "temperature_2m")}
    for i, t_str in enumerate(times):
        t = dt.datetime.fromisoformat(t_str).replace(tzinfo=dt.timezone.utc)
        idx = int((t - grid_start).total_seconds() // 3600)
        if 0 <= idx < total:
            for k in out:
                v = hourly[k][i]
                if v is not None:
                    out[k][idx] = float(v)
    return out
