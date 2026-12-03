"""LambdaMART (LightGBM) over the features, trained on queries the cross-encoder never saw."""

from __future__ import annotations

from typing import Any

import lightgbm as lgb
import numpy as np

from .features import GROUPS, NAMES


def gain(grades: np.ndarray, conflict: np.ndarray) -> np.ndarray:
    """Training labels: a current page 3, a topical page 1, a stale or corrupted copy 0, like an unrelated page."""
    return np.where(conflict, 0, grades).astype(np.int32)


def columns(drop: list[str]) -> list[int]:
    gone = {n for g in drop for n in GROUPS[g]}
    return [i for i, n in enumerate(NAMES) if n not in gone]


def train(cfg: dict[str, Any], x: np.ndarray, y: np.ndarray, groups: list[int], seed: int, drop: list[str] | None = None, use_cross: bool = True) -> lgb.Booster:
    cols = columns(drop or [])
    if not use_cross:
        cols = [i for i in cols if NAMES[i] not in ("cross", "cross_gap")]
    params = {
        "objective": "lambdarank", "metric": "ndcg", "eval_at": cfg["eval_at"], "num_leaves": cfg["num_leaves"], "learning_rate": cfg["learning_rate"],
        "min_data_in_leaf": cfg["min_data_in_leaf"], "seed": seed, "deterministic": True, "num_threads": 2, "verbosity": -1, "force_col_wise": True,
    }  # fmt: skip
    ds = lgb.Dataset(x[:, cols], y, group=groups, feature_name=[NAMES[i] for i in cols], free_raw_data=False)
    booster = lgb.train(params, ds, num_boost_round=int(cfg["n_estimators"]))
    booster.cols = cols  # type: ignore[attr-defined]
    return booster


def predict(booster: lgb.Booster, x: np.ndarray) -> np.ndarray:
    cols = booster.cols if hasattr(booster, "cols") else [NAMES.index(n) for n in booster.feature_name()]
    return np.asarray(booster.predict(x[:, cols], num_threads=1))


def collapse(order: np.ndarray, clusters: np.ndarray) -> np.ndarray:
    """Keep the first page of each near-duplicate cluster in place; later copies move behind every first copy."""
    seen: set[int] = set()
    first: list[int] = []
    rest: list[int] = []
    for i in order:
        c = int(clusters[i])
        (rest if c in seen else first).append(int(i))
        seen.add(c)
    return np.array(first + rest, dtype=np.int64)
