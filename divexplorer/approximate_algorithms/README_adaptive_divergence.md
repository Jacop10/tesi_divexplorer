# `adaptive_divergence.py` — Usage Guide

Python implementation of coverage-driven randomized discovery of divergent subgroups on tabular datasets (`pandas.DataFrame` with a binary `Outcome` column in `{0, 1}` and discrete/categorical attribute columns).

## Requirements & Quick Start

- Python 3.10+
- `pandas` recommended (falls back cleanly to a minimal built-in table for running the demo if `pandas` is not installed).

Run the built-in miner equivalence checks (`Eclat == FP-Growth == Apriori` with tabular mutual-exclusion checks) and the controlled experiment suite:

```bash
python3 adaptive_divergence.py
```

---

## Basic Usage with a `pandas.DataFrame`

Pass a `pandas.DataFrame` containing a binary `Outcome` column (`0` or `1`) and discrete/categorical attribute columns. Missing values (`None` / `NaN`) are automatically mapped to `"Missing"`.

```python
import random
import pandas as pd
from adaptive_divergence import Dataset, adaptive_coverage_discovery, format_itemset

# 1. Load your tabular dataset (column "Outcome" in {0, 1}; all other columns are attributes)
df = pd.DataFrame({
    "age": ["30-40", "50-60", "30-40"],
    "job": ["eng", "sales", "eng"],
    "flag": ["True", None, "False"],   # None / NaN -> "Missing"
    "Outcome": [1, 0, 1],
})

# 2. Run adaptive coverage-driven discovery
result = adaptive_coverage_discovery(
    df,                         # accepts a pandas.DataFrame or a pre-built Dataset
    s=0.02,                     # minimum support: |S| / |D| >= s
    delta=0.12,                 # minimum divergence: |S^+|/|S| - p >= delta
    k=5,                        # target summary size: |R| <= k
    outcome_col="Outcome",      # binary {0, 1} outcome column name
    gamma=0.5,                  # relative margin: sample threshold tau_r = (1 - gamma) * q_r
    eta=0.05,                   # failure probability tolerance
    mode="threshold",           # "single" or "threshold" (faster, fewer candidates)
    weighting="residual",       # "residual", "uniform", or "hard_exclusion"
    ceiling_buffer=0.15,        # adaptive capped weight ceiling M (None for default 1 - p)
    mining_strategy="direct",   # "direct" or "random_subsampling"
    miner="eclat",              # "eclat", "fpgrowth", or "apriori"
    max_itemset_len=3,          # max itemset length (None for uncapped)
    rng=random.Random(42),
)

# 3. Inspect the discovered summary (each item is a structured (attribute, value) tuple)
print(f"Total coverage F(R) = {result.coverage:.1f} excess positives")
print(f"Candidates verified = {result.total_candidates_verified}, time = {result.total_time_sec:.3f}s")

for idx, st in enumerate(result.summary, 1):
    print(
        f"#{idx}: {format_itemset(st.items)} | "
        f"|S|={st.support_count}, |S^+|={st.pos_count}, "
        f"rate={st.pos_rate:.3f}, div={st.divergence:+.3f}, ex={st.excess_fraction:.3f}"
    )
```

> **Tip for running multiple experiments on the same table:** Wrap `df` once via `ds = Dataset(df, outcome_col="Outcome")` and pass `ds` to `adaptive_coverage_discovery(ds, ...)` so the initial vertical bitmask index is built only once.

---

## Return Value (`DiscoveryResult`)

`adaptive_coverage_discovery(...)` returns a `DiscoveryResult` with:

- `summary`: `List[ItemsetStats]` — selected itemsets in greedy order. Each `ItemsetStats` exposes `items` (`frozenset` of `(attribute, value)` tuples), `support_count`, `pos_count`, `pos_rate`, `divergence`, `excess_fraction`, and `excess_positives`.
- `coverage`: total excess-positive coverage $F(\mathcal{R})$.
- `remaining_weight`: remaining residual weight $W(\mathcal{R})$.
- `total_candidates_verified`: total distinct candidate itemsets verified on the full dataset.
- `interesting_discovered`: total distinct interesting itemsets found across all rounds.
- `total_time_sec`: wall-clock runtime in seconds.
- `rounds`: `List[RoundLog]` — per-round diagnostics (`round_idx`, `total_weight`, `q_r`, `sample_threshold`, `sample_size`, `min_count`, `active_attrs`, `active_items`, `candidates_mined`, `new_candidates_verified`, `added_itemsets`, `marginal_gain`, `cumulative_coverage`, `mining_time_sec`).

---

## Parameters for Controlled Experiments

### Data & Stopping Parameters

| Parameter | Default | Description |
| :--- | :---: | :--- |
| `data` | *(required)* | A `pandas.DataFrame` (with `Outcome` column) or a pre-built `Dataset`. |
| `outcome_col` | `"Outcome"` | Name of the binary `{0, 1}` outcome column. |
| `missing_label` | `"Missing"` | Label assigned to `None` / `NaN` values. |
| `drop_near_constant_threshold` | `None` | Optional fraction in `(0, 1)` (e.g., `0.99`) to drop any entire attribute whose single most frequent value covers at least that fraction of rows. |
| `s`, `delta` | *(required)* | Minimum support ($|S|/|D| \ge s$) and minimum divergence ($\operatorname{div}(S) \ge \delta$). |
| `k` | *(required)* | Target summary size ($|\mathcal{R}| \le k$). |
| `delta_min` | `s * delta * |D|` | Minimum marginal excess-positive gain targeted per round. |
| `gamma`, `eta` | `0.5`, `0.05` | Relative margin ($\tau_r = (1 - \gamma) q_r$) and failure probability tolerance. |
| `fixed_sample_size` | `None` | Fixed positive sample size $N$ per round; `None` uses the round-adaptive theoretical size $N_r = \lceil \frac{2}{\gamma^2 q_r} \ln(R / \eta) \rceil$. |
| `max_rounds` | `k` | Maximum number of adaptive rounds $R$. |
| `rng` | `None` | Optional `random.Random(seed)` instance for reproducible runs. |

### Weighting & Summary Selection

| Parameter | Default | Description |
| :--- | :---: | :--- |
| `weighting` | `"residual"` | `"residual"` ($w_M(x) = \max(0, M - v(x; \mathcal{R}))$), `"uniform"` (non-adaptive baseline), or `"hard_exclusion"` (weight `0` on already-covered positive rows). |
| `max_pos_rate` | `None` | Optional fixed upper bound $p_{\max} \in (p, 1]$ setting weight ceiling $M = 1 - p / p_{\max}$. |
| `ceiling_buffer` | `None` | Optional buffer $c \ge 0$ for adaptive ceiling estimation $M = \min\big(1 - p, (1 + c)\max_{S \in \mathcal{I}_{\text{seen}}} \operatorname{ex}(S)\big)$ after round 1. |
| `mode` | `"single"` | `"single"` adds up to `max_add_per_round` itemsets per round; `"threshold"` starts at a high marginal-gain target $\Delta$ and halves whenever a round finds none (typically far fewer candidates). |
| `max_add_per_round` | `1` | Maximum number of itemsets added per round in `"single"` mode (speedup parameter $b \ge 1$). |
| `item_disjoint_in_round` | `True` | When adding $> 1$ itemset in the same round, require extra picks to share no `(attribute, value)` items with earlier picks in that round. |
| `batch_gain_ratio` | `0.5` | Minimum fraction of the round's first pick's marginal gain required for extra picks in `"single"` mode. |

### Sample Mining Controls

All miners enforce tabular mutual exclusion (never combining two values of the same attribute).

| Parameter | Default | Description |
| :--- | :---: | :--- |
| `item_min_count` | `None` | Pre-filter count threshold on individual items in each $N$-sample. `None` defaults to `m = ceil(tau_r * N_r)` (lossless); pass `1` for unfiltered or `2` for items appearing $\ge 2$ times. |
| `min_itemset_count` | `None` | Optional explicit override for the miner count threshold `m` (default `ceil(tau_r * N_r)`). |
| `mining_strategy` | `"direct"` | `"direct"` (mine all active attributes together) or `"random_subsampling"` (mine $B$ random subsets of $L$ active attributes in parallel). |
| `miner` | `"eclat"` | Frequent itemset algorithm used inside either strategy: `"eclat"` (depth-first vertical bitsets), `"fpgrowth"` (FP-tree), or `"apriori"` (breadth-first level-by-level). |
| `max_itemset_len` | `None` | Maximum itemset length cap (e.g., `3` or `4`). |
| `apriori_max_candidates` | `None` | Optional candidate-evaluation budget for breadth-first `"apriori"` (stops cleanly while keeping all completed shorter levels; same-attribute pairs never consume budget). |
| `n_feature_subsets` | `10` | Number of random subsets $B$ of active attributes mined per round when `mining_strategy="random_subsampling"`. |
| `subset_attributes` | `n_m // 2` | Number of active attributes (columns) $L$ per random subset. |
| `n_workers` | `1` | Number of worker processes (`ProcessPoolExecutor`) for parallel random feature subsampling. |

---

## Example Experiment Recipes

### 1. Compare Frequent Itemset Miners (Eclat vs. FP-Growth vs. Budgeted Apriori)

```python
import random
from adaptive_divergence import Dataset, adaptive_coverage_discovery

ds = Dataset(df, outcome_col="Outcome")

for miner, budget in [("eclat", None), ("fpgrowth", None), ("apriori", None), ("apriori", 500)]:
    res = adaptive_coverage_discovery(
        ds, s=0.02, delta=0.12, k=5,
        mode="threshold",
        mining_strategy="direct",
        miner=miner,
        max_itemset_len=3,
        apriori_max_candidates=budget,
        fixed_sample_size=150,
        max_rounds=8,
        rng=random.Random(123),
    )
    print(f"{miner:8s} budget={str(budget):4s}: F(R)={res.coverage:.1f}, verified={res.total_candidates_verified}, time={res.total_time_sec:.3f}s")
```

### 2. Compare Parallel Random Feature Subsampling (Item Pre-Filtering & Parallelism)

```python
for m_item in [1, 2, None]:
    res = adaptive_coverage_discovery(
        ds, s=0.02, delta=0.12, k=5,
        mode="threshold",
        mining_strategy="random_subsampling",
        miner="eclat",
        item_min_count=m_item,
        max_itemset_len=3,
        n_feature_subsets=40,
        subset_attributes=10,
        n_workers=4,                 # parallel across 4 CPU processes
        fixed_sample_size=150,
        max_rounds=8,
        rng=random.Random(123),
    )
    print(f"m_item={str(m_item):4s}: F(R)={res.coverage:.1f}, verified={res.total_candidates_verified}, time={res.total_time_sec:.3f}s")
```

### 3. Compare Weighting Strategies & Multi-Addition Speedup

```python
for weighting, ceil_buf, b in [
    ("uniform", None, 1),
    ("hard_exclusion", None, 1),
    ("residual", None, 1),
    ("residual", 0.15, 1),
    ("residual", 0.15, 3),
]:
    res = adaptive_coverage_discovery(
        ds, s=0.02, delta=0.12, k=5,
        mode="single",
        weighting=weighting,
        ceiling_buffer=ceil_buf,
        max_add_per_round=b,
        max_itemset_len=3,
        fixed_sample_size=150,
        rng=random.Random(123),
    )
    print(f"{weighting:14s} c={str(ceil_buf):4s} b={b}: F(R)={res.coverage:.1f}, rounds={len(res.rounds)}, verified={res.total_candidates_verified}")
```

---

## Standalone Helper Functions

- `mine_eclat(sample, min_count, max_len=None, allowed_items=None)`
- `mine_fpgrowth(sample, min_count, max_len=None, allowed_items=None)`
- `mine_apriori(sample, min_count, max_len=None, allowed_items=None, max_candidates=None)`
- `mine_sample_candidates(...)` — runs the item pre-filter + either direct mining or parallel random feature subsampling on a single sample.
- `greedy_summarize(interesting, n_pos, k, min_gain=0.0)` — offline greedy maximizer of $F(\mathcal{R})$ over a pre-verified list of `ItemsetStats`.

## Notes for Scaling to Very Large Datasets

- **In-memory mining:** swap `mine_frequent_itemsets(...)` for a compiled C/C++ or Rust tabular bitset Eclat / FP-Growth / LCM implementation.
- **Verification on `D`:** replace per-itemset `dataset.verify_itemset(cand)` calls with a single columnar/streaming scan over `D` (e.g., DuckDB, Polars, or NumPy) counting all unseen candidates `F_r \ F_seen` in one pass, or verify on a fixed uniform validation sample of `D` during rounds `1..R` followed by one exact pass over `D` at the end.
- **Memory footprint of adaptive state:** coverage `v` and weights `w` live exclusively on positive rows (`O(|D^+|)` floats).
