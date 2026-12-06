#!/usr/bin/env python3
"""Safe live-readiness check for Amont prod wiring (prints booleans/status only, NEVER secret values)."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ENV_VARS = [
    "MISTRAL_API_KEY",
    "CLICKHOUSE_HOST",
    "CLICKHOUSE_USER",
    "CLICKHOUSE_PASSWORD",
    "LANGFUSE_PUBLIC_KEY",
    "LANGFUSE_SECRET_KEY",
    "LANGFUSE_BASE_URL",
    "CLOUDFLARE_API_TOKEN",
]


def check_cmd(name: str, args: list[str]) -> dict:
    path = shutil.which(name)
    if not path:
        return {"installed": False}
    try:
        proc = subprocess.run([path] + args, capture_output=True, text=True, timeout=10, check=False)
        first_line = (proc.stdout or proc.stderr or "").strip().splitlines()[:2]
        return {"installed": True, "path": path, "rc": proc.returncode, "head": first_line}
    except Exception as exc:  # noqa: BLE001
        return {"installed": True, "path": path, "error": str(exc)}


def main() -> int:
    env_present = {k: bool(os.environ.get(k, "").strip()) for k in ENV_VARS}
    # Check local .env file in repository root (key names only, never print secret values)
    candidate_envs = [
        Path(__file__).resolve().parents[1] / ".env",
    ]
    env_files = {}
    for p in candidate_envs:
        if p.exists():
            keys = []
            for ln in p.read_text(encoding="utf-8", errors="replace").splitlines():
                ln = ln.strip()
                if ln and not ln.startswith("#") and "=" in ln:
                    k, v = ln.split("=", 1)
                    if v.strip():
                        keys.append(k.strip())
            env_files[str(p)] = keys

    report = {
        "env_vars_set": env_present,
        "local_env_files_keys": env_files,
        "tools": {
            "gcloud": check_cmd("gcloud", ["--version"]),
            "docker": check_cmd("docker", ["--version"]),
            "wrangler": check_cmd("wrangler", ["--version"]),
            "gh": check_cmd("gh", ["--version"]),
            "git": check_cmd("git", ["--version"]),
        },
        "gcloud_auth": check_cmd("gcloud", ["auth", "list", "--format=json"]) if shutil.which("gcloud") else {"installed": False},
        "gcloud_project": check_cmd("gcloud", ["config", "get-value", "project"]) if shutil.which("gcloud") else {"installed": False},
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
