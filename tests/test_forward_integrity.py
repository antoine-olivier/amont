"""One test group per fix from the Astra/Neon critique (defects 1-5) plus API hardening.

1. Seals really before their target (provenance, enforced at seal and insert time, live worker drops elapsed steps).
2. One seal count shared by README, note and code.
3. A Large 4 answer with no text is a failure, never ok=True.
4. The cloud dashboard reads what the worker wrote (ClickHouse -> local cache), and says when it is empty.
5. The online conformal update is wired into the worker (replay, idempotent).
"""
from __future__ import annotations

import datetime as dt
import sqlite3
import sys
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient

from amont import worker as worker_mod
from amont.api import create_app
from amont.config import AppSettings, load_dam_catalog
from amont.conformal import ConformalState
from amont.conformal_online import replay_conformal_states
from amont.mistral_stack import LARGE_MAX_TOKENS, MistralStackClient
from amont.sealing import seal_forecast, verify_seal
from amont.store import AmontStore
from amont.worker import run_live_cycle, seed_store_from_p2

APP_ROOT = Path(__file__).resolve().parents[1]
PAST = "2026-12-01T00:00:00Z"


def _cfg(tmp_path: Path, name: str = "t.db", **kw: Any) -> AppSettings:
    base = AppSettings.from_env()
    return AppSettings(
        sqlite_path=tmp_path / name,
        dams_config_path=base.dams_config_path,
        p2_data_dir=base.p2_data_dir,
        **kw,
    )


def _seal_args(**over: Any) -> dict[str, Any]:
    args = dict(
        dam_id="genissiat", code_station="V126402401", arm="T_FULL", model_id="m@1",
        issued_at="2026-12-01T00:00:00Z", target_time="2026-12-01T05:00:00Z", horizon_h=5,
        q10=10.0, q50=12.0, q90=14.0, q10_conformal=10.0, q90_conformal=14.0, meteo_is_live=True,
    )
    args.update(over)
    return args


def _item(seal_id: str, payload: str, **over: Any) -> dict[str, Any]:
    it = dict(
        seal_id=seal_id, dam_id="genissiat", code_station="V126402401", arm="T_FULL", model_id="m@1",
        issued_at="2026-12-01T00:00:00Z", target_time="2026-12-01T05:00:00Z", horizon_h=5,
        q10=10.0, q50=12.0, q90=14.0, q10_conformal=10.0, q90_conformal=14.0, meteo_is_live=True,
        compute_ms=1.0, payload_json=payload, sealed_at="2026-12-01T00:30:00Z", provenance="prospective",
    )
    it.update(over)
    return it


# ---------------------------------------------------------------- defect 1


def test_prospective_seal_after_its_target_is_refused_and_retrospective_is_labelled():
    # Sealed at 06:00 for a 05:00 target: refused as prospective.
    with pytest.raises(ValueError, match="Prospective seal rejected"):
        seal_forecast(**_seal_args(), sealed_at="2026-12-01T06:00:00Z", provenance="prospective")

    sid, payload = seal_forecast(**_seal_args(), sealed_at="2026-12-01T06:00:00Z", provenance="retrospective")
    v = verify_seal(sid, payload)
    assert v["valid"] is True and v["provenance"] == "retrospective" and v["prospective"] is False

    sid2, payload2 = seal_forecast(**_seal_args(), sealed_at="2026-12-01T00:30:00Z", provenance="prospective")
    v2 = verify_seal(sid2, payload2)
    assert v2["valid"] is True and v2["prospective"] is True
    assert '"sealed_at"' in payload2 and "amont-seal-v2" in payload2

    # The seal id covers the provenance: relabelling a replay as prospective breaks the hash.
    tampered = payload.replace("retrospective", "prospective")
    assert verify_seal(sid, tampered)["valid"] is False

    # Legacy v1 payloads (no provenance) still verify and never count as forward.
    sid3, payload3 = seal_forecast(**_seal_args())
    v3 = verify_seal(sid3, payload3)
    assert v3["valid"] is True and v3["prospective"] is False and v3["provenance"] == "legacy"


def test_store_refuses_prospective_seal_with_elapsed_target_and_migrates_old_database(tmp_path: Path):
    store = AmontStore(tmp_path / "s.db")
    sid, payload = seal_forecast(**_seal_args(), sealed_at="2026-12-01T00:30:00Z", provenance="prospective")
    with pytest.raises(ValueError, match="Prospective seal rejected"):
        store.insert_sealed_forecasts([_item(sid, payload)])  # target 2026-12-01 is long gone
    assert store.insert_sealed_forecasts([_item(sid, payload)], trusted_replay=True) == 1

    # A database created before amont-seal-v2 has no sealed_at / provenance columns: it must be migrated.
    old = tmp_path / "old.db"
    with sqlite3.connect(old) as c:
        c.execute(
            "CREATE TABLE forecasts_sealed (seal_id TEXT PRIMARY KEY, dam_id TEXT NOT NULL, code_station TEXT NOT NULL,"
            " arm TEXT NOT NULL, model_id TEXT NOT NULL, issued_at TEXT NOT NULL, target_time TEXT NOT NULL,"
            " horizon_h INTEGER NOT NULL, q10 REAL NOT NULL, q50 REAL NOT NULL, q90 REAL NOT NULL,"
            " q10_conformal REAL NOT NULL, q90_conformal REAL NOT NULL, meteo_is_live INTEGER NOT NULL DEFAULT 1,"
            " compute_ms REAL NOT NULL DEFAULT 0.0, payload_json TEXT NOT NULL, created_at TEXT NOT NULL)"
        )
    migrated = AmontStore(old)
    board = migrated.get_proof_scoreboard()
    assert board["prospective_seals"] == 0 and board["scored_duel"] == []


def test_frozen_dataset_seeds_are_all_retrospective_and_never_in_the_forward_score(tmp_path: Path):
    cfg = _cfg(tmp_path)
    store = AmontStore(cfg.sqlite_path)
    seed_store_from_p2(cfg, store, baseline_only=True)
    board = store.get_proof_scoreboard()
    assert board["prospective_seals"] == 0
    assert board["retrospective_seals"] == board["total_sealed_forecasts"] > 0
    assert board["scored_duel"] == []  # nothing is counted as forward
    assert len(board["retrospective_duel"]) > 0  # the replay is still scored, under its own name
    assert board["ledger_digest"]["n_seals"] == 0


class _FakeForecaster:
    """Stands in for Timestral: 5 arms x 12 steps, records the conformal states it receives."""

    last_kwargs: dict[str, Any] = {}

    def __init__(self, *a: Any, **k: Any) -> None:
        pass

    def forecast_all_arms(self, target_arr: Any, **kwargs: Any) -> dict[str, Any]:
        type(self).last_kwargs = kwargs
        horizon = int(kwargs.get("horizon", 12))
        last = float(np.nanmean(target_arr))
        out = {}
        for arm in ("PERSIST", "T_UNI", "T_METEO", "T_MULTI", "T_FULL"):
            steps = [
                {"horizon_h": h, "q10": last * 0.9, "q50": last, "q90": last * 1.1,
                 "q10_conformal": last * 0.9, "q90_conformal": last * 1.1}
                for h in range(1, horizon + 1)
            ]
            out[arm] = {"model_id": f"fake/{arm}", "compute_ms": 0.1, "steps": steps}
        return out


def _patch_live_inputs(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_meteo(lat: float, lon: float, grid_start: Any, n_hours: int, future_hours: int = 36) -> dict[str, np.ndarray]:
        n = n_hours + future_hours
        return {k: np.linspace(0.0, 1.0, n) for k in ("precipitation", "snowfall", "temperature_2m")}

    def fake_station(code: str, grandeur: str, grid_start: Any, n_hours: int) -> np.ndarray:
        return np.linspace(100.0, 120.0, n_hours)

    monkeypatch.setattr(worker_mod, "fetch_open_meteo_grid", fake_meteo)
    monkeypatch.setattr(worker_mod, "fetch_station_hourly", fake_station)
    monkeypatch.setattr(worker_mod, "DamForecaster", _FakeForecaster)


def test_live_worker_seals_only_steps_still_in_the_future(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    _patch_live_inputs(monkeypatch)
    cfg = _cfg(tmp_path)
    store = AmontStore(cfg.sqlite_path)
    res = run_live_cycle(cfg, store, days=3)

    n_dams = len(load_dam_catalog(cfg.dams_config_path))
    # The grid closes at `now_hour - 1h`: step 1 (= the hour already running) is dropped,
    # while lag-adapted raw_horizon=13 seals all 12 strictly future hours (now_hour + 1h .. +12h).
    assert res["skipped_already_elapsed"] == n_dams * 5 * 1
    assert res["sealed_forecasts"] == n_dams * 5 * 12

    with sqlite3.connect(cfg.sqlite_path) as c:
        rows = c.execute(
            "SELECT f.dam_id, f.target_time, f.created_at, f.provenance, f.horizon_h, f.issued_at, "
            "(SELECT MAX(o.ts) FROM observations_hourly o WHERE o.dam_id = f.dam_id AND o.role = 'target' "
            " AND o.grandeur = 'Q') AS last_obs FROM forecasts_sealed f"
        ).fetchall()
    assert rows and all(r[3] == "prospective" for r in rows)
    assert min(r[4] for r in rows) == 2
    assert max(r[4] for r in rows) == 13
    for _dam, target, created, _prov, h, issued, last_obs in rows:
        t = dt.datetime.fromisoformat(target.replace("Z", "+00:00"))
        assert t > dt.datetime.fromisoformat(created)
        # Label alignment: step h forecasts (last observation + h hours), and issued_at is that last observation.
        assert issued == last_obs
        assert t - dt.datetime.fromisoformat(last_obs.replace("Z", "+00:00")) == dt.timedelta(hours=h)


# ---------------------------------------------------------------- defect 2


def test_seal_counts_match_between_code_and_readme(tmp_path: Path):
    cfg = _cfg(tmp_path)
    store = AmontStore(cfg.sqlite_path)
    res = seed_store_from_p2(cfg, store, baseline_only=True)
    n_dams = len(load_dam_catalog(cfg.dams_config_path))
    origins, horizons, arms = 3, 12, 5
    assert res["sealed_forecasts"] == n_dams * origins * horizons * 1 == 360  # persistence only
    assert n_dams * origins * horizons * arms == 1800  # seed-p2-timestral, all five arms

    readme = (APP_ROOT / "README.md").read_text(encoding="utf-8")
    assert "360" in readme and "1,800" in readme
    assert "2,400" not in readme and "2 400" not in readme


# ---------------------------------------------------------------- defect 3


def _install_fake_mistral(monkeypatch: pytest.MonkeyPatch, content: Any, finish: str, out_tokens: int) -> dict[str, Any]:
    seen: dict[str, Any] = {}

    class _Msg:
        def __init__(self) -> None:
            self.content = content

    class _Choice:
        def __init__(self) -> None:
            self.message = _Msg()
            self.finish_reason = finish

    class _Resp:
        choices = [_Choice()]
        usage = types.SimpleNamespace(prompt_tokens=200, completion_tokens=out_tokens)

    class _Chat:
        def complete(self, **kwargs: Any) -> Any:
            seen.update(kwargs)
            return _Resp()

    class _Mistral:
        def __init__(self, **kwargs: Any) -> None:
            self.chat = _Chat()

    pkg = types.ModuleType("mistralai")
    mod = types.ModuleType("mistralai.client")
    mod.Mistral = _Mistral  # type: ignore[attr-defined]
    pkg.client = mod  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mistralai", pkg)
    monkeypatch.setitem(sys.modules, "mistralai.client", mod)
    return seen


def test_large4_answer_without_text_is_a_failure_not_ok(monkeypatch: pytest.MonkeyPatch):
    # The shipped proof had ok=true, 600 tokens and brief "": every token went to hidden reasoning.
    seen = _install_fake_mistral(monkeypatch, [{"type": "thinking", "thinking": "..."}], "length", 2400)
    res = MistralStackClient(api_key="test-key").analyze_dam_situation(
        dam_name="Génissiat", summary_context={}, use_large=True
    )
    assert res.ok is False and res.degraded is True
    assert res.error_code == "MISTRAL_EMPTY_OUTPUT"
    assert "finish_reason=length" in res.error_detail
    assert res.data["completion_tokens"] == 2400
    assert seen["max_tokens"] == LARGE_MAX_TOKENS > 600  # room for reasoning AND the brief

    ok_seen = _install_fake_mistral(
        monkeypatch,
        [{"type": "thinking", "thinking": "..."}, {"type": "text", "text": "Génissiat at 442 m3/s, within band."}],
        "stop", 90,
    )
    res2 = MistralStackClient(api_key="test-key").analyze_dam_situation(
        dam_name="Génissiat", summary_context={"latest_observed_q_m3s": 442.0}, use_large=True
    )
    assert res2.ok is True and res2.data["brief"].startswith("Génissiat")
    assert ok_seen["reasoning_effort"] == "low"


# ---------------------------------------------------------------- defect 4


class _FakeClickHouse:
    """Serves rows the way ClickHouse does: datetimes as 'YYYY-MM-DD HH:MM:SS' strings, payload untouched."""

    def __init__(self, source: AmontStore | None) -> None:
        self.source = source

    def _rows(self, sql: str) -> list[sqlite3.Row]:
        if self.source is None:
            return []
        with self.source._connect() as c:
            return c.execute(sql).fetchall()

    @staticmethod
    def _ch(ts: str) -> str:
        return ts.replace("T", " ").replace("Z", "").split("+")[0].split(".")[0]

    def fetch_observations(self, since: str) -> list[tuple[Any, ...]]:
        return [
            (r["dam_id"], r["code_station"], r["role"], r["grandeur"], self._ch(r["ts"]), r["value"])
            for r in self._rows("SELECT * FROM observations_hourly")
        ]

    def fetch_sealed(self, since_created: str) -> list[dict[str, Any]]:
        out = []
        for r in self._rows("SELECT * FROM forecasts_sealed"):
            d = dict(r)
            for k in ("issued_at", "target_time", "created_at"):
                d[k] = self._ch(d[k])
            d["sealed_at"] = self._ch(d["sealed_at"]) if d.get("sealed_at") else ""
            d["provenance"] = d.get("provenance") or ""
            out.append(d)
        return out

    def fetch_live_sensor_checks(self, limit: int = 200) -> list[dict[str, Any]]:
        return []


def test_cloud_dashboard_reads_what_the_worker_wrote(tmp_path: Path):
    # "Worker" side: its own store holds seeded data plus one realized prospective seal.
    wcfg = _cfg(tmp_path, "worker.db")
    worker_store = AmontStore(wcfg.sqlite_path)
    seed_store_from_p2(wcfg, worker_store, baseline_only=True)
    with worker_store._connect() as c:
        obs = c.execute(
            "SELECT dam_id, code_station, ts, value FROM observations_hourly WHERE grandeur='Q' AND role='target' "
            "AND value IS NOT NULL AND dam_id='genissiat' LIMIT 1"
        ).fetchone()
    target = obs["ts"]
    target_dt = dt.datetime.fromisoformat(target.replace("Z", "+00:00"))
    issued = (target_dt - dt.timedelta(hours=5)).strftime("%Y-%m-%dT%H:%M:%SZ")
    sealed = (target_dt - dt.timedelta(hours=4)).strftime("%Y-%m-%dT%H:%M:%SZ")
    sid, payload = seal_forecast(
        **_seal_args(code_station=obs["code_station"], issued_at=issued, target_time=target,
                     q10=obs["value"] - 1, q50=obs["value"], q90=obs["value"] + 1,
                     q10_conformal=obs["value"] - 1, q90_conformal=obs["value"] + 1),
        sealed_at=sealed, provenance="prospective",
    )
    worker_store.insert_sealed_forecasts(
        [_item(sid, payload, code_station=obs["code_station"], issued_at=issued, target_time=target,
               sealed_at=sealed)],
        trusted_replay=True,
    )

    # API side: a different, EMPTY SQLite file, wired to the fake ClickHouse.
    acfg = _cfg(tmp_path, "api.db")
    client = TestClient(create_app(settings=acfg, cloud_adapter=_FakeClickHouse(worker_store)))

    h = client.get("/api/health").json()
    assert h["data_source"] == "clickhouse" and h["store_empty"] is False
    assert h["dams_loaded"] == 10 and h["sealed_forecasts"] > 300 and h["prospective_seals"] == 1
    assert client.get("/api/dams").json()["count"] == 10

    proof = client.get("/api/proof").json()["live_scoreboard"]
    assert len(proof["scored_duel"]) == 1 and proof["scored_duel"][0]["n_scored"] == 1  # timestamps join: no string drift
    assert len(proof["retrospective_duel"]) > 0
    assert proof["ledger_digest"]["n_seals"] == 1

    # payload_json is copied byte for byte: seals still verify through the API.
    assert client.get(f"/api/proof/verify/{sid}").json()["valid"] is True
    detail = client.get("/api/dams/serre_poncon").json()
    assert detail["latest_forecasts"] and client.get(f"/api/proof/verify/{detail['latest_forecasts'][0]['seal_id']}").json()["valid"]


def test_empty_cloud_store_says_so_instead_of_showing_real_zeros(tmp_path: Path):
    client = TestClient(create_app(settings=_cfg(tmp_path, "api.db"), cloud_adapter=_FakeClickHouse(None)))
    h = client.get("/api/health").json()
    assert h["store_empty"] is True and h["status"] == "degraded" and h["data_source"] == "clickhouse"


# ---------------------------------------------------------------- defect 5


def _store_with_realized_seals(tmp_path: Path, covered: bool) -> AmontStore:
    store = AmontStore(tmp_path / ("covered.db" if covered else "missed.db"))
    base = dt.datetime.now(dt.timezone.utc).replace(minute=0, second=0, microsecond=0) - dt.timedelta(days=2)
    obs_rows, items = [], []
    for i in range(40):
        t = base + dt.timedelta(hours=i)
        ts = t.strftime("%Y-%m-%dT%H:%M:%SZ")
        issued = (t - dt.timedelta(hours=3)).strftime("%Y-%m-%dT%H:%M:%SZ")
        sealed = (t - dt.timedelta(hours=2)).strftime("%Y-%m-%dT%H:%M:%SZ")
        y = 100.0 if covered else 140.0  # bounds are always [95, 105]
        obs_rows.append(("genissiat", "V126402401", "target", "Q", ts, y))
        sid, payload = seal_forecast(
            **_seal_args(issued_at=issued, target_time=ts, horizon_h=3, q10=95.0, q50=100.0, q90=105.0,
                         q10_conformal=95.0, q90_conformal=105.0),
            sealed_at=sealed, provenance="prospective",
        )
        items.append(_item(sid, payload, issued_at=issued, target_time=ts, horizon_h=3, q10=95.0, q50=100.0,
                           q90=105.0, q10_conformal=95.0, q90_conformal=105.0, sealed_at=sealed))
    store.upsert_observations(obs_rows)
    store.insert_sealed_forecasts(items, trusted_replay=True)
    return store


def test_online_conformal_replay_widens_after_misses_and_is_idempotent(tmp_path: Path):
    missed = _store_with_realized_seals(tmp_path, covered=False)
    s1 = replay_conformal_states(missed, "genissiat")
    s2 = replay_conformal_states(missed, "genissiat")
    assert s1["T_FULL"].scale_factor > 1.0 and s1["T_FULL"].n_updates == 40
    assert s1 == s2  # a second run without new data changes nothing: no double counting
    assert "PERSIST" not in s1

    hit = replay_conformal_states(_store_with_realized_seals(tmp_path, covered=True), "genissiat")
    assert hit["T_FULL"].scale_factor < 1.0  # always covered -> gently tightens, never widens
    assert replay_conformal_states(missed, "serre_poncon")["T_FULL"] == ConformalState()  # other dam untouched


def test_live_worker_passes_per_arm_conformal_states_to_the_forecaster(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    _patch_live_inputs(monkeypatch)
    cfg = _cfg(tmp_path)
    store = AmontStore(cfg.sqlite_path)
    run_live_cycle(cfg, store, days=3)
    states = _FakeForecaster.last_kwargs["conformal_states"]
    assert set(states) == {"T_UNI", "T_METEO", "T_MULTI", "T_FULL"}
    assert all(isinstance(v, ConformalState) for v in states.values())


# ---------------------------------------------------------------- API hardening


def test_post_routes_need_the_token_when_configured_and_ocr_host_is_allowlisted(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    cfg = _cfg(tmp_path, "auth.db")
    store = AmontStore(cfg.sqlite_path)
    seed_store_from_p2(cfg, store, baseline_only=True)
    client = TestClient(create_app(settings=cfg, store=store))
    body = {"dam_id": "genissiat", "operator_name": "T", "decision": "ACK_READ", "note": "RAS visuel"}

    monkeypatch.delenv("AMONT_API_TOKEN", raising=False)
    assert client.post("/api/log", json=body).status_code == 200  # opt-in: no token configured, nothing changes

    monkeypatch.setenv("AMONT_API_TOKEN", "s3cret-test-token")
    assert client.post("/api/log", json=body).status_code == 401
    assert client.post("/api/log", json=body, headers={"Authorization": "Bearer wrong"}).status_code == 401
    assert client.post("/api/log", json=body, headers={"Authorization": "Bearer s3cret-test-token"}).status_code == 200
    assert client.post("/api/mistral/analyze", json={"dam_id": "genissiat"}).status_code == 401
    assert client.get("/api/health").status_code == 200  # read routes stay public

    ok_h = {"X-Amont-Token": "s3cret-test-token"}
    bad = client.post("/api/mistral/ocr", json={"document_url": "https://evil.example/x.pdf"}, headers=ok_h)
    assert bad.status_code == 400 and bad.json()["detail"]["error_code"] == "OCR_URL_NOT_ALLOWED"
    http_only = client.post("/api/mistral/ocr", json={"document_url": "http://www.eptb-loire.fr/x.pdf"}, headers=ok_h)
    assert http_only.status_code == 400
