# dataset-splitter

Train/validation/test splits that do not lie to you: group-aware, label-balanced, temporal, plus
a leak checker that reports what went wrong.

```
python demo.py
python -m pytest -q      # 10 passed in 0.01s
```

## The four functions

| function | keeps out |
| --- | --- |
| `stratified_split` | label imbalance, but leaks groups |
| `group_split` | group leakage (all rows of a user stay together), but can unbalance labels |
| `group_stratified_split` | both: groups stay whole and are dealt by their own label rate |
| `temporal_split` | the future: train is strictly earlier than validation and test |

`check_leakage(split, groups, texts, labels)` reports group overlap, duplicate texts across
splits (after normalisation), and the maximum label-distribution drift between splits.

## Real output (`python demo.py`)

```
dataset: 200 rows, 40 groups, positive rate 24.00%

stratified split (ignores groups)
  sizes train/val/test = (140, 30, 30)
  ok=False  group_overlap=31  text_overlap=0  label_drift=0.010
  - 31 groups appear in more than one split

group split (all rows of a user stay together)
  sizes train/val/test = (140, 30, 30)
  ok=False  group_overlap=0  text_overlap=0  label_drift=0.300
  - label distribution drift 0.300 exceeds 0.05

group split, balanced by group label rate
  sizes train/val/test = (140, 30, 30)
  ok=False  group_overlap=0  label_drift=0.079
  - label distribution drift 0.079 exceeds 0.05

label balance by split
  train  n=140  positive=24.29%
  val    n= 30  positive=23.33%
  test   n= 30  positive=23.33%

temporal split (chronological, no shuffle)
  sizes = (140, 30, 30)
  train max day=193  test min day=238
  ok=False  group_overlap=0  label_drift=0.067
```

The four numbers worth reading:

- `stratified split`: **31 of 40 groups appear in more than one split.** This is the classic
  mistake: perfect label balance, and every validation row is a user the model already saw.
- `group split`: leakage fixed, but label drift jumps to **0.300** because the six validation
  groups happened to be the low-converting ones.
- `group split, balanced`: no leakage and drift down to **0.079**, still above the 0.05
  threshold. With 30 rows in a split, one row is 3.3%, so a 7.9-point gap is inside sampling
  noise; the checker is deliberately strict and reports it rather than hiding it.
- `temporal split`: no group overlap, drift 0.067, and train ends at day 193 while test starts
  at 238.

## Limits

- The checker flags, it does not fix. Re-split with a different seed or strategy and look again.
- Duplicate detection is exact after lowercasing and punctuation stripping; near-duplicates
  (paraphrases) pass through.
- The 0.05 drift threshold is a default, not a law; tune it to your split sizes.
- `group_stratified_split` deals groups systematically by rate, which is a heuristic, not an
  optimisation. With few groups it cannot balance much.

## Files

| file | purpose |
| --- | --- |
| `splitter.py` | the four splitters and the leak checker |
| `demo.py` | 200 rows, 40 groups, all four strategies compared |
| `tests/test_splitter.py` | balance, group isolation, duplicate detection, temporal order |
