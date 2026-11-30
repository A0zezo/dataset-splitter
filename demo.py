import random

from splitter import (check_leakage, group_split, group_stratified_split,
                      stratified_split, temporal_split)

rng = random.Random(3)
N_GROUPS, PER_GROUP = 40, 5
rows = []
for g in range(N_GROUPS):
    user = f"user-{g:02d}"
    propensity = rng.betavariate(2, 5)      # groups differ: a real group-level effect
    for r in range(PER_GROUP):
        label = 1 if rng.random() < propensity else 0
        text = f"row {r} for {user}: " + ("clicked the button" if label else "closed the tab")
        rows.append({"group": user, "label": label, "text": text, "day": g * 7 + r})

groups = [r["group"] for r in rows]
labels = [r["label"] for r in rows]
texts = [r["text"] for r in rows]
days = [r["day"] for r in rows]

print(f"dataset: {len(rows)} rows, {N_GROUPS} groups, positive rate {sum(labels)/len(labels):.2%}\n")

naive = stratified_split(labels, seed=1)
print("stratified split (ignores groups)")
print(f"  sizes train/val/test = {naive.sizes()}")
res = check_leakage(naive, groups=groups, texts=texts, labels=labels)
print(f"  ok={res['ok']}  group_overlap={res['group_overlap']}  "
      f"text_overlap={res['text_overlap']}  label_drift={res['max_label_drift']:.3f}")
for p in res["problems"]:
    print(f"  - {p}")

grouped = group_split(groups, seed=1)
print("\ngroup split (all rows of a user stay together)")
print(f"  sizes train/val/test = {grouped.sizes()}")
res = check_leakage(grouped, groups=groups, texts=texts, labels=labels)
print(f"  ok={res['ok']}  group_overlap={res['group_overlap']}  "
      f"text_overlap={res['text_overlap']}  label_drift={res['max_label_drift']:.3f}")
for p in res["problems"]:
    print(f"  - {p}")

balanced = group_stratified_split(groups, labels, seed=1)
print("\ngroup split, balanced by group label rate")
print(f"  sizes train/val/test = {balanced.sizes()}")
res = check_leakage(balanced, groups=groups, texts=texts, labels=labels)
print(f"  ok={res['ok']}  group_overlap={res['group_overlap']}  label_drift={res['max_label_drift']:.3f}")
for p in res["problems"]:
    print(f"  - {p}")

print("\nlabel balance by split")
for name, idx in (("train", naive.train), ("val", naive.val), ("test", naive.test)):
    rate = sum(labels[i] for i in idx) / max(1, len(idx))
    print(f"  {name:<6} n={len(idx):>3}  positive={rate:.2%}")

temporal = temporal_split(days)
print("\ntemporal split (chronological, no shuffle)")
print(f"  sizes = {temporal.sizes()}")
print(f"  train max day={max(days[i] for i in temporal.train)}  "
      f"test min day={min(days[i] for i in temporal.test)}")
res = check_leakage(temporal, groups=groups, texts=texts, labels=labels)
print(f"  ok={res['ok']}  group_overlap={res['group_overlap']}  label_drift={res['max_label_drift']:.3f}")
