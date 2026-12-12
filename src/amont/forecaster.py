"""Timestral-123M multi-arm forecaster with Issue #7 constant-covariate guard and conformal bands."""
from __future__ import annotations

import os
import time
from typing import Any

import numpy as np

from amont.conformal import ConformalState, calibrate_interval


def compute_antecedent_precipitation_index(
    precip_mm: np.ndarray,
    rho: float = 0.99,
    init_value: float = 0.05,
) -> np.ndarray:
    """Compute strictly causal Antecedent Precipitation Index `API_t = rho * API_{t-1} + P_t`.

    Physical & numerical fix for Timestral Issue #7: unlike raw hourly precipitation (which goes flat
    zero after 14 dry days, triggering the constant-covariate drop guard and blinding the model to
    the first incoming storm), `API_t` decays smoothly (`std > 0` always) while encoding soil moisture.
    """
    p = np.asarray(precip_mm, dtype=np.float64)
    out = np.empty(len(p), dtype=np.float32)
    acc = float(init_value)
    for i in range(len(p)):
        val = float(p[i]) if np.isfinite(p[i]) and p[i] > 0.0 else 0.0
        acc = rho * acc + val
        out[i] = np.float32(acc)
    return out


def sanitize_known_covariates(cov: np.ndarray | None, ctx_len: int) -> np.ndarray | None:
    """Issue #7 guard: drop covariate rows that are constant across the context to prevent q99 blow-ups."""
    if cov is None:
        return None
    keep = []
    for c in range(cov.shape[0]):
        ctx_vals = cov[c, :ctx_len]
        fin = ctx_vals[np.isfinite(ctx_vals)]
        if len(fin) >= 2 and float(np.nanstd(fin)) >= 1e-6:
            keep.append(cov[c].astype(np.float32))
    if not keep:
        return None
    return np.stack(keep, axis=0)


def sanitize_aux_channel(arr: np.ndarray) -> np.ndarray:
    """Quarantine auxiliary-station unit errors (x1000 spikes / negatives) to NaN before Timestral inference.

    Mitigates the multivariate cross-channel Blast Radius measured by `eval_counterfactual_timestral.json`
    (up to 40.1% target q50 shift on Sarrans under an unquarantined auxiliary x1000 spike).
    """
    out = np.asarray(arr, dtype=np.float32).copy()
    out[out < 0.0] = np.nan
    fin = out[np.isfinite(out)]
    if len(fin) >= 12:
        med = float(np.median(fin))
        cap = max(med * 20.0, 50.0)
        out[out > cap] = np.nan
    return out


class DamForecaster:
    """Runs PERSIST, T_UNI, T_METEO, T_MULTI, and T_FULL with identical contract."""

    def __init__(
        self,
        model_id: str = "mistralai/Timestral-123M",
        revision: str = "5a147287addda85f6acd8da3fb8858fe9af7e8f7",
        device: str | None = None,
        local_files_only: bool | None = None,
    ) -> None:
        self.model_id = model_id
        self.revision = revision
        self.device = device
        if local_files_only is None:
            self.local_files_only = os.environ.get("HF_HUB_OFFLINE", "").strip().lower() in ("1", "true", "yes")
        else:
            self.local_files_only = local_files_only
        self._model: Any = None

    def _ensure_loaded(self) -> Any:
        if self._model is not None:
            return self._model
        try:
            import torch
            from timestral import TimestralForecaster
        except ImportError as exc:
            raise RuntimeError("TIMESTRAL_NOT_INSTALLED: install timestral from github.com/mistralai/timestral") from exc
        dev = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._model = TimestralForecaster.from_pretrained(
            self.model_id,
            device=dev,
            revision=self.revision,
            local_files_only=self.local_files_only,
        )
        return self._model

    def forecast_all_arms(
        self,
        target_ctx: np.ndarray,
        aux_ctxs: list[np.ndarray] | None = None,
        known_cov: np.ndarray | None = None,
        horizon: int = 12,
        conformal_state: ConformalState | None = None,
        baseline_only: bool = False,
        conformal_states: dict[str, ConformalState] | None = None,
    ) -> dict[str, dict[str, Any]]:
        """Forecast `horizon` steps ahead across arms, returning raw & conformal q10/q50/q90.

        `conformal_states` maps an arm name to its own online state (see `conformal_online.py`);
        `conformal_state` is the fallback for arms without one.
        """
        states = conformal_states or {}
        y = np.asarray(target_ctx, dtype=np.float32)
        fin = y[np.isfinite(y)]
        if len(fin) == 0:
            raise ValueError("FORECAST_EMPTY_CONTEXT: target series has zero finite observations")
        last_val = float(fin[-1])
        recent_std = float(np.std(fin[-min(len(fin), 48) :])) if len(fin) >= 6 else max(0.05 * last_val, 0.1)

        out: dict[str, dict[str, Any]] = {}
        # Arm 0: Persistence baseline (always computed)
        p_steps = []
        for h in range(1, horizon + 1):
            spread = recent_std * np.sqrt(h / 6.0) * 1.28
            q10, q50, q90 = max(0.0, last_val - spread), last_val, last_val + spread
            p_steps.append({"horizon_h": h, "q10": q10, "q50": q50, "q90": q90, "q10_conformal": q10, "q90_conformal": q90})
        out["PERSIST"] = {"model_id": "baseline/persistence-v1", "compute_ms": 0.1, "steps": p_steps}

        if baseline_only:
            return out

        model = self._ensure_loaded()
        ctx_len = len(y)
        cov_clean = sanitize_known_covariates(known_cov, ctx_len)
        cov_arg = cov_clean[None, :, :] if cov_clean is not None else None
        ctx_uni = y[None, None, :]

        def _pack(fc: Any, ms: float, arm: str) -> dict[str, Any]:
            arm_state = states.get(arm, conformal_state)
            q10_a = fc.quantile(0.1)[0, 0].detach().cpu().numpy()
            q50_a = fc.median[0, 0].detach().cpu().numpy()
            q90_a = fc.quantile(0.9)[0, 0].detach().cpu().numpy()
            fut_precip = known_cov[0, ctx_len : ctx_len + horizon] if (known_cov is not None and known_cov.shape[0] >= 1) else None
            steps = []
            for h in range(horizon):
                q10_c, q90_c, _ = calibrate_interval(
                    float(q10_a[h]), float(q50_a[h]), float(q90_a[h]),
                    recent_flows=y, state=arm_state, horizon_h=h + 1,
                    aux_flows=aux_ctxs, future_precip_mm=fut_precip,
                )
                steps.append({
                    "horizon_h": h + 1,
                    "q10": float(q10_a[h]),
                    "q50": float(q50_a[h]),
                    "q90": float(q90_a[h]),
                    "q10_conformal": q10_c,
                    "q90_conformal": q90_c,
                })
            return {"model_id": f"{self.model_id}@{self.revision[:10]}", "compute_ms": round(ms, 2), "steps": steps}

        t0 = time.perf_counter()
        fc_uni = model.forecast(ctx_uni, prediction_length=horizon, symmetric_averaging=False, clip_nonnegative=True)
        out["T_UNI"] = _pack(fc_uni, (time.perf_counter() - t0) * 1000.0, "T_UNI")

        t0 = time.perf_counter()
        fc_m = model.forecast(ctx_uni, prediction_length=horizon, known_covariates=cov_arg, symmetric_averaging=False, clip_nonnegative=True)
        out["T_METEO"] = _pack(fc_m, (time.perf_counter() - t0) * 1000.0, "T_METEO")

        valid_aux = [
            sanitized
            for a in (aux_ctxs or [])
            if len(a) == ctx_len
            for sanitized in (sanitize_aux_channel(np.asarray(a, dtype=np.float32)),)
            if np.isfinite(sanitized).any()
        ]
        if valid_aux:
            multi = np.stack([y] + valid_aux, axis=0)[None, :, :]
            t0 = time.perf_counter()
            fc_mv = model.forecast(multi, prediction_length=horizon, symmetric_averaging=False, clip_nonnegative=True)
            out["T_MULTI"] = _pack(fc_mv, (time.perf_counter() - t0) * 1000.0, "T_MULTI")

            t0 = time.perf_counter()
            fc_full = model.forecast(multi, prediction_length=horizon, known_covariates=cov_arg, symmetric_averaging=False, clip_nonnegative=True)
            out["T_FULL"] = _pack(fc_full, (time.perf_counter() - t0) * 1000.0, "T_FULL")

        return out
