"""Lock 20% of every new dataset away for testing, the moment the dataset is taken.

Usage (do this FIRST, before looking at, tuning on, or training on the data):
    from jigsaw.holdout import register, work_ids, holdout_ids
    register("dev2_renders", photo_ids)          # once; splits 80/20 and locks it
    ids = work_ids("dev2_renders")               # the 80%: tune / train / inspect freely
    ids = holdout_ids("dev2_renders", milestone=True)   # the 20%: final scores only

Rules enforced here:
- The split is by PHOTO, so every grid size / variation of one photo lands on the same side
  (otherwise the same picture leaks from work into holdout at a different size).
- Deterministic (seeded hash of the id), so it never depends on list order.
- Locked: re-registering with a different id list raises instead of silently re-splitting.
  A fingerprint of the ids is stored in data/holdouts.json.
- Holdout ids are only returned with milestone=True, as a deliberate act.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

FILE = Path(__file__).resolve().parent.parent / "data" / "holdouts.json"
FRAC = 0.20


def _load() -> dict:
    return json.loads(FILE.read_text()) if FILE.exists() else {}


def _fingerprint(ids) -> str:
    return hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()[:16]


def _is_holdout(name: str, pid: str, frac: float) -> bool:
    h = int(hashlib.sha256(f"{name}|{pid}".encode()).hexdigest()[:8], 16)
    return h / 0xFFFFFFFF < frac


def register(name: str, ids, frac: float = FRAC) -> dict:
    ids = sorted(set(ids))
    db = _load()
    fp = _fingerprint(ids)
    if name in db:
        if db[name]["fingerprint"] != fp:
            raise RuntimeError(f"holdout '{name}' is locked with a different id list; "
                               "use a new name for a new dataset")
        return db[name]
    hold = [i for i in ids if _is_holdout(name, i, frac)]
    work = [i for i in ids if i not in set(hold)]
    db[name] = {"frac": frac, "fingerprint": fp, "work": work, "holdout": hold}
    FILE.parent.mkdir(parents=True, exist_ok=True)
    FILE.write_text(json.dumps(db, indent=1))
    return db[name]


def work_ids(name: str) -> list[str]:
    return list(_load()[name]["work"])


def holdout_ids(name: str, milestone: bool = False) -> list[str]:
    if not milestone:
        raise PermissionError("holdout is for milestone scores only: pass milestone=True")
    return list(_load()[name]["holdout"])


def check_disjoint(name: str, used_ids) -> None:
    """Raise if any holdout id appears in a set used for training or tuning."""
    bad = set(_load()[name]["holdout"]) & set(used_ids)
    if bad:
        raise RuntimeError(f"LEAK: {len(bad)} holdout ids of '{name}' used: {sorted(bad)[:5]}")
