"""Append-only experiment log: one JSON line per run in results/ledger.jsonl.

Each record: time, git commit (+ 'dirty' if uncommitted changes), command-line settings,
split, and per-size scores. Test/test2 records never contain puzzle names.
"""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

LEDGER = Path(__file__).resolve().parent.parent / "results" / "ledger.jsonl"


def _git() -> str:
    try:
        h = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"],
                               capture_output=True, text=True).stdout.strip()
        return h + ("+dirty" if dirty else "")
    except Exception:
        return "nogit"


def log_run(split: str, settings: dict, scores: dict, note: str = "") -> None:
    rec = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "git": _git(), "split": split,
           "argv": " ".join(sys.argv), "settings": settings, "note": note,
           "scores": {g: {k: v for k, v in s.items() if k != "failures"} for g, s in scores.items()}}
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    with LEDGER.open("a") as f:
        f.write(json.dumps(rec) + "\n")
