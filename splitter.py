"""Train/validation/test splits that do not lie to you.

Three split strategies and one leak checker:
  * stratified_split - keeps label proportions in every split
  * group_split      - keeps every row of a group (user, patient, document) in one split
  * temporal_split   - cuts chronologically, so training never sees the future

`check_leakage` then looks for the three things that silently ruin an offline
metric: groups appearing in two splits, duplicate texts across splits, and label
distributions that drifted apart.
"""
from __future__ import annotations

import random
import re
from collections import Counter, defaultdict
from dataclasses import dataclass


@dataclass
class Split:
    train: list[int]
    val: list[int]
    test: list[int]

    def sizes(self) -> tuple[int, int, int]:
        return len(self.train), len(self.val), len(self.test)


def _check_fracs(fracs: tuple[float, float, float]) -> None:
    if len(fracs) != 3 or abs(sum(fracs) - 1.0) > 1e-9:
        raise ValueError("fracs must be three values summing to 1")
    if any(f < 0 for f in fracs):
        raise ValueError("fracs cannot be negative")


def stratified_split(labels: list, fracs=(0.7, 0.15, 0.15), seed: int = 0) -> Split:
    _check_fracs(fracs)
    rng = random.Random(seed)
    by_label: dict = defaultdict(list)
    for i, y in enumerate(labels):
        by_label[y].append(i)

    train, val, test = [], [], []
    for y in sorted(by_label, key=str):
        idx = by_label[y][:]
        rng.shuffle(idx)
        n = len(idx)
        n_train = int(round(n * fracs[0]))
        n_val = int(round(n * fracs[1]))
        n_train = min(n_train, n)
        n_val = min(n_val, n - n_train)
        train += idx[:n_train]
        val += idx[n_train:n_train + n_val]
        test += idx[n_train + n_val:]
    return Split(sorted(train), sorted(val), sorted(test))


def group_split(groups: list, fracs=(0.7, 0.15, 0.15), seed: int = 0) -> Split:
    _check_fracs(fracs)
    if len(groups) == 0:
        raise ValueError("groups cannot be empty")
    rng = random.Random(seed)
    unique = sorted(set(groups), key=str)
    rng.shuffle(unique)
    n = len(unique)
    n_train = int(round(n * fracs[0]))
    n_val = int(round(n * fracs[1]))
    n_train = min(n_train, n)
    n_val = min(n_val, n - n_train)
    assign = {}
    for g in unique[:n_train]:
        assign[g] = "train"
    for g in unique[n_train:n_train + n_val]:
        assign[g] = "val"
    for g in unique[n_train + n_val:]:
        assign[g] = "test"
    out = {"train": [], "val": [], "test": []}
    for i, g in enumerate(groups):
        out[assign[g]].append(i)
    return Split(out["train"], out["val"], out["test"])


def group_stratified_split(groups: list, labels: list, fracs=(0.7, 0.15, 0.15),
                           seed: int = 0) -> Split:
    """Group split that also balances label rate: groups are ordered by their own
    positive rate and dealt systematically, so val and test are not accidentally
    the easiest or hardest groups."""
    _check_fracs(fracs)
    if len(groups) != len(labels):
        raise ValueError("groups and labels must be the same length")
    if not groups:
        raise ValueError("groups cannot be empty")
    rate: dict = {}
    for g, y in zip(groups, labels):
        total, pos = rate.get(g, (0, 0))
        rate[g] = (total + 1, pos + int(y))
    ordered = sorted(rate, key=lambda g: (-(rate[g][1] / rate[g][0]), str(g)))

    period = max(3, int(round(1 / max(fracs[2], 1e-9))))
    n_val_slots = max(1, int(round(len(ordered) * fracs[1])))
    assign: dict = {}
    for i, g in enumerate(ordered):
        if i % period == 0 and sum(1 for v in assign.values() if v == "test") < len(ordered) * fracs[2] + 1:
            assign[g] = "test"
        elif i % period == 1 and sum(1 for v in assign.values() if v == "val") < n_val_slots:
            assign[g] = "val"
        else:
            assign[g] = "train"
    out = {"train": [], "val": [], "test": []}
    for i, g in enumerate(groups):
        out[assign[g]].append(i)
    return Split(out["train"], out["val"], out["test"])


def temporal_split(timestamps: list, fracs=(0.7, 0.15, 0.15)) -> Split:
    _check_fracs(fracs)
    order = sorted(range(len(timestamps)), key=lambda i: timestamps[i])
    n = len(order)
    n_train = int(round(n * fracs[0]))
    n_val = int(round(n * fracs[1]))
    return Split(sorted(order[:n_train]),
                 sorted(order[n_train:n_train + n_val]),
                 sorted(order[n_train + n_val:]))


NORM_RE = re.compile(r"[^a-z0-9 ]+")


def normalize(text: str) -> str:
    return " ".join(NORM_RE.sub(" ", text.lower()).split())


def check_leakage(split: Split, groups: list | None = None, texts: list | None = None,
                  labels: list | None = None) -> dict:
    problems: list[str] = []
    detail: dict = {}

    if groups is not None:
        g_train = {groups[i] for i in split.train}
        g_val = {groups[i] for i in split.val}
        g_test = {groups[i] for i in split.test}
        overlap = (g_train & g_val) | (g_train & g_test) | (g_val & g_test)
        detail["group_overlap"] = len(overlap)
        if overlap:
            problems.append(f"{len(overlap)} groups appear in more than one split")

    if texts is not None:
        norm = [normalize(t) for t in texts]
        sets = {"train": {norm[i] for i in split.train},
                "val": {norm[i] for i in split.val},
                "test": {norm[i] for i in split.test}}
        dups = ((sets["train"] & sets["val"]) | (sets["train"] & sets["test"])
                | (sets["val"] & sets["test"]))
        detail["text_overlap"] = len(dups)
        if dups:
            problems.append(f"{len(dups)} duplicate texts appear in more than one split")

    if labels is not None:
        dists = {}
        for name, idx in (("train", split.train), ("val", split.val), ("test", split.test)):
            c = Counter(labels[i] for i in idx)
            total = sum(c.values()) or 1
            dists[name] = {k: v / total for k, v in c.items()}
        keys = set().union(*[set(d) for d in dists.values()]) if dists else set()
        drift = {k: max(d.get(k, 0.0) for d in dists.values()) - min(d.get(k, 0.0) for d in dists.values())
                 for k in keys} if dists else {}
        detail["label_distributions"] = dists
        detail["max_label_drift"] = max(drift.values()) if drift else 0.0
        if detail["max_label_drift"] > 0.05:
            problems.append(f"label distribution drift {detail['max_label_drift']:.3f} exceeds 0.05")

    return {"ok": not problems, "problems": problems, **detail}
