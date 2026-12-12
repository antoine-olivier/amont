"""Live Vigicrues official French flood vigilance, SPC bulletins, and historical floods."""
from __future__ import annotations

import datetime as dt
import json
import math
import re
import time
import urllib.error
import urllib.request
from typing import Any

from amont.mistral_stack import inspect_prompt_safety

VIGICRUES_BASE = "https://www.vigicrues.gouv.fr/services"
UA = "amont-vigicrues/0.1 (public hydrology watch)"

LEVEL_MAP = {
    1: {"code": "GREEN", "fr": "Vert", "en": "Green"},
    2: {"code": "YELLOW", "fr": "Jaune", "en": "Yellow"},
    3: {"code": "ORANGE", "fr": "Orange", "en": "Orange"},
    4: {"code": "RED", "fr": "Rouge", "en": "Red"},
}

# Verified official Vigicrues-indexed stations per dam (avoids wasting requests on EDF-only stations that return 500).
VIGICRUES_STATION_HINTS: dict[str, str] = {
    "genissiat": "V126402401",
    "vouglans": "V271201001",
    "villerest": "K091001010",
    "serre_poncon": "X031001001",
    "senechas": "V543000202",
    "bort_les_orgues": "P001001001",
    "naussac": "K206401002",
    "sarrans": "O719151001",
    "panneciere": "H202101001",
    "guerledan": "J540212001",
}


def _strip_html(raw: str) -> str:
    txt = re.sub(r"<br\s*/?>", "\n", raw or "", flags=re.I)
    txt = re.sub(r"<[^>]+>", " ", txt)
    txt = re.sub(r"[ \t]+", " ", txt)
    return re.sub(r"\n\s*\n+", "\n", txt).strip()


class _PoliteVigicruesClient:
    """Rate-limited Vigicrues HTTP client preventing nginx 429 bursts."""

    def __init__(self, min_interval_s: float = 1.0) -> None:
        self.min_interval_s = min_interval_s
        self._last_ts = 0.0

    def get_json(self, url: str, timeout: int = 20, retries: int = 2) -> dict[str, Any]:
        last_exc: Exception | None = None
        for attempt in range(retries + 1):
            wait = self.min_interval_s - (time.monotonic() - self._last_ts)
            if wait > 0:
                time.sleep(wait)
            self._last_ts = time.monotonic()
            req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=timeout) as r:
                    return json.loads(r.read().decode("utf-8", errors="replace"))
            except urllib.error.HTTPError as exc:
                last_exc = exc
                if exc.code == 429 and attempt < retries:
                    time.sleep(3.0 * (attempt + 1))
                    continue
                raise
            except Exception as exc:  # noqa: BLE001
                last_exc = exc
                if attempt < retries:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                raise
        assert last_exc is not None
        raise last_exc


def _iter_geojson_points(geom: dict[str, Any]):
    gtype = geom.get("type")
    coords = geom.get("coordinates") or []
    if gtype == "Point":
        yield coords
    elif gtype in ("LineString", "MultiPoint"):
        yield from coords
    elif gtype in ("MultiLineString", "Polygon"):
        for part in coords:
            yield from part
    elif gtype == "MultiPolygon":
        for poly in coords:
            for ring in poly:
                yield from ring


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return 2.0 * r * math.asin(math.sqrt(a))


def _extract_bulletin_fields(b: dict[str, Any], sid: str) -> dict[str, Any]:
    """Extract official SPC bulletin text & metadata across Vigicrues JSON schema variants."""
    info = b.get("InfoVigiCru") or b.get("BlocBulletin") or b
    if not isinstance(info, dict):
        info = {}

    text_candidates = [
        info.get("Qualification"),
        info.get("FaitNouveau"),
        info.get("Situation"),
        info.get("SituationActuelle"),
        info.get("EvolutionPrevue"),
        info.get("Consequence"),
        info.get("Commentaire"),
        b.get("Qualification"),
        b.get("FaitNouveau"),
        b.get("Situation"),
        b.get("SituationActuelle"),
        b.get("EvolutionPrevue"),
        b.get("Consequence"),
        b.get("Commentaire"),
    ]
    seen: list[str] = []
    for part in text_candidates:
        if isinstance(part, str):
            clean = _strip_html(part)
            if clean and clean not in seen:
                seen.append(clean)

    # Vigicrues Beta 0.2a sometimes embeds text inside `BlocTexte` / `FilsBoitEntVigiCru`
    bloc_texte = b.get("BlocTexte") or info.get("BlocTexte")
    if isinstance(bloc_texte, dict):
        for v in bloc_texte.values():
            if isinstance(v, str):
                clean = _strip_html(v)
                if clean and clean not in seen:
                    seen.append(clean)

    clean_txt = "\n".join(seen).strip()
    issued = str(
        info.get("DtHrInfoVigiCru")
        or info.get("DtHrBulletin")
        or b.get("DtHrInfoVigiCru")
        or b.get("DtHrBulletin")
        or b.get("DtHrDiff")
        or ""
    )
    niv_raw = (
        info.get("NivInfoVigiCru")
        or info.get("NivInfViCr")
        or b.get("NivInfoVigiCru")
        or b.get("NivInfViCr")
        or 1
    )
    try:
        niv_bul = int(niv_raw)
    except (TypeError, ValueError):
        niv_bul = 1

    spc_name = str(b.get("NomEntVigiCru") or info.get("NomEntVigiCru") or f"SPC {sid}")
    fils = b.get("FilsBoitEntVigiCru") or []
    if not clean_txt and isinstance(fils, list) and fils:
        names = [str(f.get("NomEntVigiCru") or "") for f in fils[:6] if isinstance(f, dict) and f.get("NomEntVigiCru")]
        if names:
            clean_txt = f"Vigicrues SPC {spc_name} active — monitored reaches include: {', '.join(names)}."

    return {
        "spc_name": spc_name,
        "issued": issued,
        "level_num": niv_bul,
        "raw_text": clean_txt,
        "raw_keys": sorted(b.keys()),
    }


def fetch_vigicrues_snapshot(dams: list[dict[str, Any]], *, mistral_api_key: str = "") -> dict[str, Any]:
    """Pull live official Vigicrues station metadata, historical floods, and SPC vigilance bulletins."""
    client = _PoliteVigicruesClient(min_interval_s=1.0)

    # 1. Fetch national GeoJSON vigilance levels per tronçon (actual key is `NivInfViCr`)
    troncon_levels: dict[str, dict[str, Any]] = {}
    geo_features: list[dict[str, Any]] = []
    geo_ok = False
    try:
        geo = client.get_json(f"{VIGICRUES_BASE}/1/InfoVigiCru.geojson", timeout=25)
        geo_features = geo.get("features") or []
        for feat in geo_features:
            props = feat.get("properties") or {}
            cd = str(props.get("CdEntCru") or "")
            if cd:
                niv = int(props.get("NivInfViCr") or props.get("NivSituVigiCruEnt") or 1)
                troncon_levels[cd] = {
                    "troncon_code": cd,
                    "troncon_name": str(props.get("lbentcru") or ""),
                    "spc_id": str(props.get("cdensup_1") or ""),
                    "level_num": niv,
                    "level": LEVEL_MAP.get(niv, LEVEL_MAP[1]),
                }
        geo_ok = True
    except Exception:  # noqa: BLE001
        geo_ok = False

    def _nearest_troncon(lat: float, lon: float, max_km: float = 30.0) -> dict[str, Any] | None:
        best_km = max_km
        best_rec: dict[str, Any] | None = None
        for feat in geo_features:
            props = feat.get("properties") or {}
            cd = str(props.get("CdEntCru") or "")
            if not cd or cd not in troncon_levels:
                continue
            pts = list(_iter_geojson_points(feat.get("geometry") or {}))
            if not pts:
                continue
            step = max(1, len(pts) // 25)
            for c in pts[::step]:
                if len(c) >= 2 and abs(c[0]) <= 180 and abs(c[1]) <= 90:
                    km = _haversine_km(lat, lon, float(c[1]), float(c[0]))
                    if km < best_km:
                        best_km = km
                        best_rec = {**troncon_levels[cd], "distance_km": round(km, 1)}
        return best_rec

    # 2. Match each dam sequentially to its official Vigicrues station (1 polite request per dam via hint)
    per_dam: dict[str, dict[str, Any]] = {}
    for dam in dams:
        dam_id = dam["id"]
        station_codes = [s["code_station"] for s in (dam.get("stations") or [])]
        hint = VIGICRUES_STATION_HINTS.get(dam_id)
        ordered_codes = ([hint] if hint else []) + [c for c in station_codes if c != hint]

        found = None
        matched_code = ""
        blocked_403 = False
        for code in ordered_codes:
            try:
                data = client.get_json(f"{VIGICRUES_BASE}/station.json?CdStationHydro={code}", timeout=15)
                if isinstance(data, dict) and not data.get("error_msg") and data.get("CdStationHydro"):
                    found = data
                    matched_code = code
                    break
            except urllib.error.HTTPError as exc:
                if exc.code == 403:
                    blocked_403 = True
                    break
                continue
            except Exception:  # noqa: BLE001
                continue
        if blocked_403 and not geo_ok:
            break

        if found:
            vc = found.get("VigilanceCrues") or {}
            pere = vc.get("PereBoitEntVigiCru") or {}
            spc_id = str(pere.get("CdEntVigiCru") or "")
            hist = []
            for h in (vc.get("CruesHistoriques") or [])[:5]:
                raw_h = h.get("ValHauteur")
                raw_q = h.get("ValDebit")
                hist.append(
                    {
                        "label": str(h.get("LbUsuel") or ""),
                        "height_m": float(raw_h) if raw_h not in (None, 0, "0", "") else None,
                        "flow_m3s": float(raw_q) if raw_q not in (None, 0, "0", "") else None,
                    }
                )
            spc_troncons = [t for t in troncon_levels.values() if t["spc_id"] == spc_id]
            max_niv = max((t["level_num"] for t in spc_troncons), default=1)
            nearest = _nearest_troncon(float(dam["lat"]), float(dam["lon"])) if geo_ok else None
            per_dam[dam_id] = {
                "dam_id": dam_id,
                "vigicrues_linked": True,
                "link_method": "station_api",
                "matched_station": matched_code,
                "station_label": str(found.get("LbStationHydro") or ""),
                "spc_id": spc_id,
                "spc_name": "",
                "nearest_troncon": nearest["troncon_name"] if nearest else "",
                "level_num": max_niv,
                "level": LEVEL_MAP.get(max_niv, LEVEL_MAP[1]),
                "spc_troncons_count": len(spc_troncons),
                "historical_floods": hist,
                "bulletin_issued": "",
                "bulletin_excerpt": "",
                "bulletin_safe": True,
            }
        else:
            # Spatial GeoJSON fallback if station API is down for this dam
            nearest = _nearest_troncon(float(dam["lat"]), float(dam["lon"])) if geo_ok else None
            if nearest:
                spc_id = nearest["spc_id"]
                spc_troncons = [t for t in troncon_levels.values() if t["spc_id"] == spc_id]
                niv = int(nearest["level_num"])
                per_dam[dam_id] = {
                    "dam_id": dam_id,
                    "vigicrues_linked": True,
                    "link_method": "geojson_spatial",
                    "matched_station": nearest["troncon_code"],
                    "station_label": f"{nearest['troncon_name']} ({nearest['distance_km']} km)",
                    "spc_id": spc_id,
                    "spc_name": "",
                    "nearest_troncon": nearest["troncon_name"],
                    "level_num": niv,
                    "level": LEVEL_MAP.get(niv, LEVEL_MAP[1]),
                    "spc_troncons_count": len(spc_troncons),
                    "historical_floods": [],
                    "bulletin_issued": "",
                    "bulletin_excerpt": "",
                    "bulletin_safe": True,
                }
            else:
                per_dam[dam_id] = {
                    "dam_id": dam_id,
                    "vigicrues_linked": False,
                    "link_method": "none",
                    "level": LEVEL_MAP[1],
                    "level_num": 1,
                    "spc_id": "",
                    "spc_name": "",
                    "historical_floods": [],
                    "bulletin_excerpt": "",
                    "bulletin_safe": True,
                }

    # 3. Fetch unique SPC bulletins politely (1 request per unique SPC) & screen with safety guardrail
    spc_ids = sorted({r["spc_id"] for r in per_dam.values() if r.get("spc_id")})
    spc_cache: dict[str, dict[str, Any]] = {}
    for sid in spc_ids:
        try:
            b = client.get_json(f"{VIGICRUES_BASE}/bulletin.json?CdEntVigiCru={sid}", timeout=15)
            parsed = _extract_bulletin_fields(b, sid)
            safety = inspect_prompt_safety(
                parsed["raw_text"],
                api_key=mistral_api_key,
                context="untrusted_bulletin",
                fail_closed=bool(mistral_api_key),
            )
            spc_cache[sid] = {
                "spc_name": parsed["spc_name"],
                "issued": parsed["issued"],
                "level_num": parsed["level_num"],
                "text": parsed["raw_text"][:1500] if safety["safe"] else "[QUARANTINED BY SAFETY GUARD]",
                "safe": safety["safe"],
                "bulletin_ok": True,
            }
        except Exception as exc:  # noqa: BLE001
            spc_cache[sid] = {
                "spc_name": f"SPC {sid}",
                "issued": "",
                "level_num": 1,
                "text": f"SPC bulletin unavailable: {type(exc).__name__}",
                "safe": True,
                "bulletin_ok": False,
            }

    for rec in per_dam.values():
        sid = rec.get("spc_id")
        if sid and sid in spc_cache:
            sc = spc_cache[sid]
            rec["spc_name"] = sc["spc_name"]
            rec["bulletin_issued"] = sc["issued"]
            rec["bulletin_excerpt"] = sc["text"]
            rec["bulletin_safe"] = sc["safe"]
            rec["bulletin_ok"] = sc["bulletin_ok"]
            rec["level_num"] = max(int(rec["level_num"]), int(sc["level_num"]))
            rec["level"] = LEVEL_MAP.get(rec["level_num"], LEVEL_MAP[1])

    return {
        "fetched_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "national_geojson_ok": geo_ok,
        "troncons_indexed": len(troncon_levels),
        "spc_count": len(spc_cache),
        "spc_bulletins_ok": sum(1 for sc in spc_cache.values() if sc.get("bulletin_ok")),
        "dams": per_dam,
    }
