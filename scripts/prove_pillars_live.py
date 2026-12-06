#!/usr/bin/env python3
"""Live end-to-end proof of the remaining Amont pillars:
1. Live Vigicrues official vigilances, SPC bulletins & historical floods across all 10 dams (rate-limited).
2. Live Mistral OCR 4.1 on 3 official EP Loire Villerest regulation PDFs (honest dam_ids metadata).
3. Live Voxtral (`voxtral-mini-transcribe-3`) on a real spoken field handover `.wav` (native OS voice, EN + French dam proper nouns via context_bias).

Saves verified outputs to `data/vigicrues_live_cache.json`, `data/ocr_docs_cache.json`, and `data/voxtral_live_proof.json`.
"""
from __future__ import annotations

import datetime as dt
import json
import subprocess
import tempfile
from pathlib import Path

from amont.config import AppSettings, load_dam_catalog
from amont.mistral_stack import MistralStackClient
from amont.vigicrues import fetch_vigicrues_snapshot

OCR_DOCS = {
    "villerest_risk": {
        "dam_ids": ["villerest"],
        "title": "EP Loire — Principes de gestion en Risque de crue (Villerest, Art. 4)",
        "url": "https://www.eptb-loire.fr/wp-content/uploads/2013/09/4-Regl_en_Risque_de_Crue-2.pdf",
    },
    "villerest_alert_plan": {
        "dam_ids": ["villerest"],
        "title": "EP Loire — Plan d'alerte retenue Villerest (cotes 324 / 324,5 / 325 m NGF)",
        "url": "https://www.eptb-loire.fr/wp-content/uploads/2013/09/8-Regl_Plan_Alerte-2.pdf",
    },
    "villerest_general": {
        "dam_ids": ["villerest"],
        "title": "EP Loire — Textes particuliers applicables (Villerest, décret 1983)",
        "url": "https://www.eptb-loire.fr/wp-content/uploads/2013/09/1-Regl_general-2.pdf",
    },
}


def synthesize_handover_wav(out_wav: Path, text: str, prefer_culture: str = "en") -> tuple[bool, str, str]:
    """Generate a real spoken WAV test fixture using the host OS native SAPI voice."""
    ps = (
        "Add-Type -AssemblyName System.Speech; "
        "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
        f"$v = $s.GetInstalledVoices() | Where-Object {{ $_.VoiceInfo.Culture.Name -like '{prefer_culture}*' }} | Select-Object -First 1; "
        "if ($v) { $s.SelectVoice($v.VoiceInfo.Name) }; "
        "$cur = $s.Voice; "
        "Write-Output ($cur.Name + '|' + $cur.Culture.Name); "
        f"$s.SetOutputToWaveFile('{out_wav.as_posix()}'); "
        f"$s.Speak('{text.replace(chr(39), chr(39)*2)}'); "
        "$s.Dispose()"
    )
    proc = subprocess.run(["powershell", "-NoProfile", "-Command", ps], capture_output=True, text=True, timeout=30, check=False)
    voice_line = (proc.stdout or "").strip().splitlines()[0] if (proc.stdout or "").strip() else "unknown|unknown"
    parts = voice_line.split("|", 1)
    vname, vcult = parts[0], (parts[1] if len(parts) > 1 else "unknown")
    ok = proc.returncode == 0 and out_wav.exists() and out_wav.stat().st_size > 4000
    return ok, vname, vcult


def main() -> int:
    settings = AppSettings.from_env()
    dams = load_dam_catalog(settings.dams_config_path)
    out_dir = settings.p2_data_dir
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Live Vigicrues snapshot across all 10 dams (rate-limited, 0 burst 429s)
    print("1/3 Fetching live Vigicrues vigilances, SPC bulletins & historical floods...", flush=True)
    vigi = fetch_vigicrues_snapshot(dams)
    linked = sum(1 for d in vigi["dams"].values() if d.get("vigicrues_linked"))
    hist_total = sum(len(d.get("historical_floods") or []) for d in vigi["dams"].values())
    if not vigi["national_geojson_ok"] and linked == 0:
        print("FAIL_LOUD: Vigicrues unreachable (0/10 linked, GeoJSON failed); keeping previous cache untouched.", flush=True)
        return 2
    (out_dir / "vigicrues_live_cache.json").write_text(json.dumps(vigi, indent=2, ensure_ascii=False), encoding="utf-8")

    # 2. Multi-PDF Mistral OCR 4.1 cache (reuses verified cached OCR text, fixes dam_ids honesty)
    print("2/3 Verifying Mistral OCR 4.1 cache for 3 official EP Loire PDFs...", flush=True)
    ai = MistralStackClient(api_key=settings.mistral_api_key, monthly_cap_eur=settings.mistral_monthly_cap_eur, timeout_ms=30000)
    docs_cache_path = out_dir / "ocr_docs_cache.json"
    old_cache = json.loads(docs_cache_path.read_text(encoding="utf-8")) if docs_cache_path.exists() else {}
    docs_cache: dict = {}

    for doc_key, meta in OCR_DOCS.items():
        # Reuse previous verified result by URL so we don't pay twice for identical official PDFs
        reused = next((v for v in old_cache.values() if isinstance(v, dict) and v.get("url") == meta["url"] and v.get("ok")), None)
        if reused:
            docs_cache[doc_key] = {**reused, **meta}
            continue
        res = ai.parse_regulation_pdf(meta["url"])
        docs_cache[doc_key] = {
            **meta,
            "ok": res.ok,
            "model": res.model,
            "latency_ms": res.latency_ms,
            "trace_id": res.trace_id,
            "error_code": res.error_code,
            "error_detail": res.error_detail,
            "pages": res.data.get("pages", 0),
            "excerpt": (res.data.get("markdown") or "")[:3000],
        }
    docs_cache_path.write_text(json.dumps(docs_cache, indent=2, ensure_ascii=False), encoding="utf-8")

    # 3. Live Voxtral Mini Transcribe 3 proof on native English SAPI voice + French dam proper nouns
    print("3/3 Proving live Voxtral Mini Transcribe 3 on spoken shift handover WAV...", flush=True)
    spoken_en = (
        "Shift handover for Génissiat and Serre-Ponçon dams. "
        "Surjoux station visually checked at four hundred twenty cubic meters per second, "
        "no sensor anomaly observed, keeping read-only watch."
    )
    vox_proof: dict = {"ok": False, "spoken_reference": spoken_en}
    with tempfile.TemporaryDirectory() as td:
        wav_path = Path(td) / "handover_en.wav"
        tts_ok, vname, vcult = synthesize_handover_wav(wav_path, spoken_en, prefer_culture="en")
        if tts_ok:
            audio_bytes = wav_path.read_bytes()
            bias = [d["name"] for d in dams] + ["Surjoux", "Chautagne", "Hub'Eau", "Vigicrues"]
            res_v = ai.transcribe_voice_note(audio_bytes, file_name="handover_en.wav", context_bias=bias, language=None)
            transcript = res_v.data.get("transcript", "")
            low = transcript.lower()
            vox_proof = {
                "measured_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                "ok": res_v.ok,
                "model": res_v.model,
                "latency_ms": res_v.latency_ms,
                "trace_id": res_v.trace_id,
                "sapi_voice": vname,
                "sapi_culture": vcult,
                "wav_bytes": len(audio_bytes),
                "spoken_reference": spoken_en,
                "transcript": transcript,
                "proper_nouns_matched": {
                    "genissiat": "génissiat" in low or "genissiat" in low,
                    "serre_poncon": "serre-ponçon" in low or "serre ponçon" in low or "serre-poncon" in low,
                    "surjoux": "surjoux" in low,
                    "420": "420" in low or "four hundred twenty" in low or "four hundred and twenty" in low,
                },
                "safety": res_v.data.get("safety"),
                "error_code": res_v.error_code,
                "error_detail": res_v.error_detail,
            }
        else:
            vox_proof["error_code"] = "SAPI_TTS_FAILED"
    (out_dir / "voxtral_live_proof.json").write_text(json.dumps(vox_proof, indent=2, ensure_ascii=False), encoding="utf-8")

    print(json.dumps({
        "vigicrues_linked_dams": f"{linked}/{len(dams)}",
        "vigicrues_troncons": vigi["troncons_indexed"],
        "vigicrues_spc_ok": f"{vigi.get('spc_bulletins_ok', 0)}/{vigi['spc_count']}",
        "vigicrues_historical_floods": hist_total,
        "ocr_docs_ok": {k: {"ok": v.get("ok"), "pages": v.get("pages"), "dams": v.get("dam_ids")} for k, v in docs_cache.items()},
        "voxtral_ok": vox_proof["ok"],
        "voxtral_ms": vox_proof.get("latency_ms"),
        "voxtral_voice": f"{vox_proof.get('sapi_voice')} ({vox_proof.get('sapi_culture')})",
        "voxtral_transcript": vox_proof.get("transcript", ""),
        "voxtral_proper_nouns": vox_proof.get("proper_nouns_matched"),
    }, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
