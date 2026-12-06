"""Static dam catalog, public official regulation anchors, and safety guardrails."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Hard safety boundary (Art. R. 214-122 Code de l'environnement): Amont is strictly READ-ONLY.
FORBIDDEN_VALVE_PATTERNS = (
    "ouvrir la vanne",
    "fermer la vanne",
    "open gate",
    "close gate",
    "open spillway",
    "set discharge to",
    "lâcher de",
    "ouvrir les vannes",
    "fermer les vannes",
    "execute_scada",
)

ALLOWED_HUMAN_DECISIONS = ("ACK_READ", "CHECK_ON_SITE", "DISMISS")

# Verified public regulatory thresholds (only where official public documents exist; never invented).
PUBLIC_THRESHOLDS: dict[str, dict[str, Any]] = {
    "villerest": {
        "has_public_regulation": True,
        "source_label": "EP Loire — Règlement d'eau officiel Villerest",
        "source_url": "https://www.eptb-loire.fr/la-reglementation/",
        "thresholds": [
            {"label_en": "Flood watch (Bas-en-Basset upstream)", "label_fr": "Risque de crue (Bas-en-Basset amont)", "metric": "Q_m3s", "value": 350.0},
            {"label_en": "Flood state (Feurs)", "label_fr": "État de crue (Feurs)", "metric": "Q_m3s", "value": 1000.0},
            {"label_en": "Reservoir alert level 1", "label_fr": "Plan d'alerte retenue niveau 1", "metric": "H_m_ngf", "value": 324.0},
            {"label_en": "Reservoir alert level 2", "label_fr": "Plan d'alerte retenue niveau 2", "metric": "H_m_ngf", "value": 324.5},
            {"label_en": "Reservoir alert level 3", "label_fr": "Plan d'alerte retenue niveau 3", "metric": "H_m_ngf", "value": 325.0},
        ],
    },
    "naussac": {
        "has_public_regulation": True,
        "source_label": "EP Loire — Consignes de gestion Naussac",
        "source_url": "https://www.eptb-loire.fr/la-reglementation/",
        "thresholds": [
            {"label_en": "Normal full reservoir level", "label_fr": "Cote de retenue normale", "metric": "H_m_ngf", "value": 945.0},
        ],
    },
    "vouglans": {
        "has_public_regulation": False,
        "source_label": "RIC Vigicrues Ain (repères aval Pont-d'Ain)",
        "source_url": "https://www.vigicrues.gouv.fr/",
        "thresholds": [
            {"label_en": "Vigicrues green reference (Pont-d'Ain)", "label_fr": "Repère vert Vigicrues (Pont-d'Ain)", "metric": "Q_m3s", "value": 742.0},
            {"label_en": "Vigicrues yellow reference (Pont-d'Ain)", "label_fr": "Repère jaune Vigicrues (Pont-d'Ain)", "metric": "Q_m3s", "value": 857.0},
            {"label_en": "Vigicrues orange reference (Pont-d'Ain)", "label_fr": "Repère orange Vigicrues (Pont-d'Ain)", "metric": "Q_m3s", "value": 1130.0},
        ],
    },
}


def _load_local_dotenv(env_path: Path) -> None:
    """Minimal stdlib .env loader (never overwrites already-set process env vars)."""
    if not env_path.is_file():
        return
    for raw in env_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip().strip('"').strip("'")
        if k and k not in os.environ:
            os.environ[k] = v


def _default_app_root() -> Path:
    return Path(__file__).resolve().parents[2]


def _default_dams_config() -> Path:
    root = _default_app_root()
    local_cfg = root / "config" / "dams_selected.json"
    return local_cfg if local_cfg.is_file() else (root.parent / "data" / "dams_selected.json")


def _default_data_dir() -> Path:
    root = _default_app_root()
    local_data = root / "data"
    return local_data if local_data.is_dir() else (root.parent / "data")


@dataclass(frozen=True)
class AppSettings:
    storage: str = "sqlite"
    sqlite_path: Path = Path("amont_local.db")
    dams_config_path: Path = _default_dams_config()
    p2_data_dir: Path = _default_data_dir()
    mistral_api_key: str = ""
    mistral_monthly_cap_eur: float = 10.0
    clickhouse_host: str = ""
    clickhouse_port: int = 8443
    clickhouse_user: str = "default"
    clickhouse_password: str = ""
    clickhouse_database: str = "amont_watch"
    langfuse_public_key: str = ""
    langfuse_secret_key: str = ""
    langfuse_base_url: str = "https://cloud.langfuse.com"
    timestral_model: str = "mistralai/Timestral-123M"
    timestral_revision: str = "5a147287addda85f6acd8da3fb8858fe9af7e8f7"

    @classmethod
    def from_env(cls) -> "AppSettings":
        app_root = _default_app_root()
        _load_local_dotenv(app_root / ".env")
        default_cfg = _default_dams_config()
        default_data = _default_data_dir()
        raw_sqlite = os.environ.get("AMONT_SQLITE_PATH", "").strip()
        if raw_sqlite:
            p = Path(raw_sqlite)
            sqlite_path = p if p.is_absolute() else (app_root / p).resolve()
        else:
            sqlite_path = (app_root / "amont_local.db").resolve()
        return cls(
            storage=os.environ.get("AMONT_STORAGE", "sqlite").lower(),
            sqlite_path=sqlite_path,
            dams_config_path=Path(os.environ.get("AMONT_DAMS_CONFIG", str(default_cfg))),
            p2_data_dir=Path(os.environ.get("AMONT_P2_DATA_DIR", str(default_data))),
            mistral_api_key=os.environ.get("MISTRAL_API_KEY", ""),
            mistral_monthly_cap_eur=float(os.environ.get("AMONT_MISTRAL_MONTHLY_CAP_EUR", "10.0")),
            clickhouse_host=os.environ.get("CLICKHOUSE_HOST", ""),
            clickhouse_port=int(os.environ.get("CLICKHOUSE_PORT", "8443")),
            clickhouse_user=os.environ.get("CLICKHOUSE_USER", "default"),
            clickhouse_password=os.environ.get("CLICKHOUSE_PASSWORD", ""),
            clickhouse_database=os.environ.get("CLICKHOUSE_DATABASE", "amont_watch"),
            langfuse_public_key=os.environ.get("LANGFUSE_PUBLIC_KEY", ""),
            langfuse_secret_key=os.environ.get("LANGFUSE_SECRET_KEY", ""),
            langfuse_base_url=os.environ.get("LANGFUSE_BASE_URL", "https://cloud.langfuse.com"),
            timestral_model=os.environ.get("AMONT_TIMESTRAL_MODEL", "mistralai/Timestral-123M"),
            timestral_revision=os.environ.get("AMONT_TIMESTRAL_REVISION", "5a147287addda85f6acd8da3fb8858fe9af7e8f7"),
        )


def load_dam_catalog(config_path: Path) -> list[dict[str, Any]]:
    raw = json.loads(config_path.read_text(encoding="utf-8"))
    dams = raw.get("dams") or []
    for d in dams:
        reg = PUBLIC_THRESHOLDS.get(d["id"])
        if reg:
            d["regulation"] = reg
        else:
            d["regulation"] = {
                "has_public_regulation": False,
                "source_label": "No public flood operating rule in registry",
                "source_url": "",
                "thresholds": [],
            }
    return dams
