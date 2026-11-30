import pytest

from splitter import (check_leakage, group_split, normalize, stratified_split,
                      temporal_split)


def make(n_groups=20, per=5):
    groups, labels, texts, days = [], [], [], []
    for g in range(n_groups):
        for r in range(per):
            groups.append(f"g{g}")
            labels.append(1 if (g + r) % 3 == 0 else 0)
            texts.append(f"row {r} of g{g}")
            days.append(g * 10 + r)
    return groups, labels, texts, days


def test_fracs_validated():
    for fracs in [(0.5, 0.5, 0.5), (0.5, 0.5), (0.7, 0.2, 0.2)]:
        with pytest.raises(ValueError):
            stratified_split([0, 1], fracs=fracs)


def test_stratified_keeps_balance():
    labels = [0] * 700 + [1] * 300
    s = stratified_split(labels, seed=0)
    assert sum(s.sizes()) == 1000
    for idx in (s.train, s.val, s.test):
        rate = sum(labels[i] for i in idx) / len(idx)
        assert abs(rate - 0.3) < 0.02


def test_group_split_has_no_group_overlap():
    groups, labels, texts, _ = make()
    s = group_split(groups, seed=2)
    res = check_leakage(s, groups=groups)
    assert res["ok"]
    assert res["group_overlap"] == 0


def test_stratified_split_leaks_groups():
    groups, labels, texts, _ = make()
    s = stratified_split(labels, seed=2)
    res = check_leakage(s, groups=groups)
    assert res["group_overlap"] > 0
    assert not res["ok"]


def test_duplicate_texts_detected():
    groups, labels, texts, _ = make()
    texts[1] = texts[0] + "!!"     # normalizes to the same string
    s = group_split(groups, seed=0)
    # force the duplicate pair into different splits to test the checker
    s.train = [0]
    s.test = [1]
    res = check_leakage(s, texts=texts)
    assert res["text_overlap"] == 1


def test_normalize():
    assert normalize("  Hello,   World!! ") == "hello world"


def test_temporal_split_is_ordered():
    _, labels, _, days = make()
    s = temporal_split(days)
    assert max(days[i] for i in s.train) <= min(days[i] for i in s.val)
    assert max(days[i] for i in s.val) <= min(days[i] for i in s.test)


def test_label_drift_reported():
    s = type("S", (), {"train": [0, 1], "val": [2], "test": [3]})
    labels = [1, 1, 1, 0]
    res = check_leakage(s, labels=labels)
    assert res["max_label_drift"] == pytest.approx(1.0)
    assert not res["ok"]


def test_empty_groups_rejected():
    with pytest.raises(ValueError):
        group_split([])


def test_all_rows_used_exactly_once():
    groups, labels, _, _ = make()
    for s in (stratified_split(labels, seed=1), group_split(groups, seed=1)):
        all_idx = sorted(s.train + s.val + s.test)
        assert all_idx == list(range(len(groups)))
