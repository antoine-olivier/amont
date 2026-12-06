#!/usr/bin/env python3
"""Static hygiene & anti-leak check run both locally and in GitHub Actions CI."""
from __future__ import annotations

import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
SKIP_DIRS = {".git", ".venv", "__pycache__", ".pytest_cache", "dist"}
SKIP_EXTS = {".npz", ".db", ".pyc", ".png", ".wav", ".ico", ".jpg"}

PATTERNS = [
    ("hardcoded_local_path", re.compile(r"(D:/Kerval|D:/tools|C:/Users|D:\\Kerval|D:\\tools|C:\\Users|My files)", re.I)),
    ("langfuse_secret_literal", re.compile(r"sk-lf-[A-Za-z0-9_-]{8,}")),
    ("mistral_key_literal", re.compile(r"MISTRAL_API_KEY[ \t]*=[ \t]*[A-Za-z0-9]{16,}")),
    ("clickhouse_password_literal", re.compile(r"(?<![A-Za-z0-9_])CLICKHOUSE_PASSWORD[ \t]*=[ \t]*(?!change_me|CHANGE_ME|your_|YOUR_|amont-clickhouse-password|<|\r?$)\S{8,}", re.M)),
]


def main() -> int:
    findings: list[tuple[str, str]] = []
    checked = 0
    for p in ROOT.rglob("*"):
        if not p.is_file():
            continue
        if any(part in SKIP_DIRS for part in p.parts):
            continue
        if p.name == ".env" or (p.name.startswith(".env.") and p.name != ".env.example"):
            continue
        if p.suffix.lower() in SKIP_EXTS:
            continue
        if p.resolve() == pathlib.Path(__file__).resolve():
            continue
        checked += 1
        txt = p.read_text(encoding="utf-8", errors="ignore")
        for label, rx in PATTERNS:
            if rx.search(txt):
                findings.append((p.relative_to(ROOT).as_posix(), label))
    if findings:
        print(f"HYGIENE_FAILED ({len(findings)} findings across {checked} files):")
        for rel, label in findings:
            print(f"  - {rel}: {label}")
        return 1
    print(f"HYGIENE_OK ({checked} files checked, 0 leaks)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
