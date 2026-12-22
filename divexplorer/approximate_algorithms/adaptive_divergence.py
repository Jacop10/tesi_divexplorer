"""Reference implementation of Coverage-Driven Randomized Divergent Subgroup Discovery.

Designed natively for tabular datasets (``pandas.DataFrame`` with a binary
``Outcome`` column in {0, 1} and all other columns representing categorical /
discrete attributes with finite domains, as in DivExplorer).

Implements the modular framework of ``paper_short.tex`` (Sections 4--6) and
``paper.tex`` (Sections 7--9):
  - Positive-instance excess-positive coverage F(R) via ex(S) = (|S^+| - p|S|) / |S^+|
  - Offline greedy summarization of a discovered collection I
  - Adaptive R-round residual-headroom weighted discovery (with optional capped
    ceiling M, threshold-greedy multi-addition, and item-disjoint speedup b)
  - Tabular sample mining on each N-instance sample X (Section 6):
      * Common item-frequency pre-filter at threshold m_item (default m = ceil(tau * N)),
        giving n_m active attributes with c_i <= floor(N / m) active values each
      * Section 6.1: Direct length-capped frequent itemset mining with three exact miners:
          - "eclat"    : depth-first vertical bitmask Eclat (skips same-attribute joins)
          - "fpgrowth" : depth-first FP-Tree / conditional pattern bases
          - "apriori"  : breadth-first level-by-level Apriori (skips same-attribute joins,
                         supports optional candidate budget ``apriori_max_candidates``)
      * Section 6.2: Parallel random feature subsampling (B subsets of L active
        attributes, runnable across ``n_workers`` processes via ProcessPoolExecutor)

Works directly with ``pandas.DataFrame`` when pandas is installed, and also
accepts any DataFrame-like column mapping (with a built-in fallback DataFrame
for running the self-test demo in standard-library-only environments).
"""

from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
import math
import random
import time
from typing import (
    Any,
    Dict,
    FrozenSet,
    Iterable,
    List,
    Mapping,
    Optional,
    Sequence,
    Set,
    Tuple,
    Union,
)

try:
    import pandas as pd  # type: ignore
except ImportError:  # pragma: no cover - allows stdlib-only execution
    pd = None  # type: ignore

# An item is a structured (attribute, value) pair; an itemset has at most one item per attribute.
Item = Tuple[str, Any]
Itemset = FrozenSet[Item]


def _item_sort_key(item: Item) -> Tuple[str, str]:
    """Deterministic sort key for (attribute, value) items even with mixed value types."""
    return (item[0], str(item[1]))


def _is_missing(val: Any) -> bool:
    """Return True if val is None, NaN, or pandas NA."""
    if val is None:
        return True
    if isinstance(val, float) and math.isnan(val):
        return True
    if pd is not None:
        try:
            res = pd.isna(val)
            if isinstance(res, bool):
                return res
        except (TypeError, ValueError):
            pass
    return False


def format_itemset(itemset: Itemset) -> str:
    """Format an itemset of (attribute, value) pairs as '{attr1=val1, attr2=val2}'."""
    parts = [f"{attr}={val}" for attr, val in sorted(itemset, key=_item_sort_key)]
    return "{" + ", ".join(parts) + "}"


class _SimpleDataFrame:
    """Minimal pandas-compatible table used only by the demo if pandas is absent."""

    def __init__(self, columns_dict: Mapping[str, Sequence[Any]]):
        self._data: Dict[str, List[Any]] = {k: list(v) for k, v in columns_dict.items()}
        lengths = {len(v) for v in self._data.values()}
        if len(lengths) > 1:
            raise ValueError("all columns must have the same length")
        self.columns: List[str] = list(self._data.keys())
        self._nrows: int = next(iter(lengths), 0)

    def __len__(self) -> int:
        return self._nrows

    def __getitem__(self, col: str) -> List[Any]:
        return self._data[col]


@dataclass(frozen=True)
class ItemsetStats:
    """Exact counts and divergence metrics of a verified itemset S on D."""

    items: Itemset
    support_count: int      # |S|
    pos_count: int          # |S^+|
    pos_rate: float         # |S^+| / |S|
    divergence: float       # div(S) = |S^+| / |S| - p
    excess_fraction: float  # ex(S)  = max(0, (|S^+| - p|S|) / |S^+|)
    pos_mask: int           # bitmask over positive instances D^+ matching S

    @property
    def excess_positives(self) -> float:
        """Single-itemset coverage F({S}) = |S^+| * ex(S) = |S^+| - p|S|."""
        return self.pos_count * self.excess_fraction


@dataclass
class RoundLog:
    """Diagnostic record for one round of the adaptive algorithm."""

    round_idx: int
    total_weight: float
    q_r: float
    sample_threshold: float
    sample_size: int
    min_count: int
    active_attrs: int
    active_items: int
    candidates_mined: int
    new_candidates_verified: int
    added_itemsets: List[Itemset]
    marginal_gain: float
    cumulative_coverage: float
    mining_time_sec: float


@dataclass
class DiscoveryResult:
    """Output summary R and execution diagnostics."""

    summary: List[ItemsetStats]
    coverage: float
    remaining_weight: float
    total_candidates_verified: int
    interesting_discovered: int
    total_time_sec: float
    rounds: List[RoundLog] = field(default_factory=list)


class Dataset:
    """Tabular dataset backed by a pandas DataFrame with binary ``Outcome`` column.

    Every column other than ``outcome_col`` is treated as a discrete attribute
    taking one value per row (with missing/NaN entries mapped to ``missing_label``).
    Vertical bitmasks are constructed once in Pass 0 for fast exact verification.
    For out-of-core datasets, replace ``verify_itemset`` with a single streaming
    pass over disk for the batch F_r \\ F_seen.
    """

    def __init__(
        self,
        df: Any,
        outcome_col: str = "Outcome",
        missing_label: str = "Missing",
        drop_near_constant_threshold: Optional[float] = None,
    ):
        """Construct a tabular Dataset from a pandas DataFrame (or dict of columns).

        Args:
            df: ``pandas.DataFrame`` (or dict mapping column name -> sequence of values)
                containing a binary outcome column and categorical/discrete attribute columns.
            outcome_col: Name of the binary {0, 1} outcome column (default "Outcome").
            missing_label: Value used to represent None / NaN entries (default "Missing").
            drop_near_constant_threshold: Optional fraction in (0, 1) (e.g. 0.99);
                if set, drops any entire attribute whose single most frequent value
                occurs on at least that fraction of rows in D (Section 6).
        """
        if isinstance(df, Mapping):
            columns = list(df.keys())
            get_col = lambda c: list(df[c])
        elif hasattr(df, "columns") and hasattr(df, "__getitem__"):
            columns = [str(c) for c in df.columns]
            get_col = lambda c: df[c].tolist() if hasattr(df[c], "tolist") else list(df[c])
        else:
            raise TypeError(
                "df must be a pandas.DataFrame (or dict mapping column names to sequences)"
            )

        if outcome_col not in columns:
            raise ValueError(f"outcome column {outcome_col!r} not found in columns: {columns}")

        raw_outcomes = get_col(outcome_col)
        if not raw_outcomes:
            raise ValueError("dataset must be nonempty")

        self.outcomes: List[int] = []
        for val in raw_outcomes:
            if val in (0, 1, False, True):
                self.outcomes.append(1 if val else 0)
            else:
                raise ValueError(f"outcome column {outcome_col!r} must contain only 0/1 values, got {val!r}")

        self.n_instances: int = len(self.outcomes)
        self.outcome_col: str = outcome_col
        self.missing_label: str = missing_label

        self.pos_indices: List[int] = [i for i, o in enumerate(self.outcomes) if o == 1]
        self.n_pos: int = len(self.pos_indices)
        self.p: float = self.n_pos / self.n_instances
        if not (0.0 < self.p < 1.0):
            raise ValueError(f"baseline positive rate p={self.p} must lie in (0, 1)")

        pos_row_lookup: Dict[int, int] = {orig_idx: pos_idx for pos_idx, orig_idx in enumerate(self.pos_indices)}

        # Pass 0: build per-attribute value domains and vertical bitmasks.
        attr_cols = [c for c in columns if c != outcome_col]
        self.attributes: List[str] = []
        self.dropped_attributes: List[str] = []
        self.domain_sizes: Dict[str, int] = {}

        all_masks: Dict[Item, int] = {}
        pos_masks: Dict[Item, int] = {}
        pos_cols_data: List[List[Item]] = []

        for col in attr_cols:
            col_vals = get_col(col)
            if len(col_vals) != self.n_instances:
                raise ValueError(f"column {col!r} length {len(col_vals)} != {self.n_instances}")

            norm_vals = [missing_label if _is_missing(v) else v for v in col_vals]

            # Build vertical bitmasks for this attribute's values.
            col_all_masks: Dict[Item, int] = defaultdict(int)
            col_pos_masks: Dict[Item, int] = defaultdict(int)
            for row_idx, val in enumerate(norm_vals):
                item: Item = (col, val)
                col_all_masks[item] |= 1 << row_idx
                pos_idx = pos_row_lookup.get(row_idx)
                if pos_idx is not None:
                    col_pos_masks[item] |= 1 << pos_idx

            if drop_near_constant_threshold is not None:
                max_freq = max(m.bit_count() for m in col_all_masks.values()) / self.n_instances
                if max_freq >= drop_near_constant_threshold:
                    self.dropped_attributes.append(col)
                    continue

            self.attributes.append(col)
            self.domain_sizes[col] = len(col_all_masks)
            all_masks.update(col_all_masks)
            pos_masks.update(col_pos_masks)
            pos_cols_data.append([(col, norm_vals[orig_idx]) for orig_idx in self.pos_indices])

        # Fixed-width tabular rows for positive instances D^+: each row has 1 item per attribute.
        self.pos_rows: List[Tuple[Item, ...]] = (
            list(zip(*pos_cols_data)) if pos_cols_data else [() for _ in range(self.n_pos)]
        )
        self._all_masks: Dict[Item, int] = all_masks
        self._pos_masks: Dict[Item, int] = pos_masks
        self._full_all_mask: int = (1 << self.n_instances) - 1
        self._full_pos_mask: int = (1 << self.n_pos) - 1

    @classmethod
    def from_dataframe(
        cls,
        df: Any,
        outcome_col: str = "Outcome",
        missing_label: str = "Missing",
        drop_near_constant_threshold: Optional[float] = None,
    ) -> "Dataset":
        """Explicit factory method constructing a Dataset from a pandas DataFrame."""
        return cls(
            df,
            outcome_col=outcome_col,
            missing_label=missing_label,
            drop_near_constant_threshold=drop_near_constant_threshold,
        )

    def verify_itemset(self, itemset: Itemset) -> ItemsetStats:
        """Compute exact |S|, |S^+|, div(S), ex(S), and positive bitmask on D."""
        all_mask = self._full_all_mask
        pos_mask = self._full_pos_mask
        for item in itemset:
            all_mask &= self._all_masks.get(item, 0)
            pos_mask &= self._pos_masks.get(item, 0)
            if all_mask == 0:
                break

        sup = all_mask.bit_count()
        pos = pos_mask.bit_count()
        if sup == 0:
            return ItemsetStats(itemset, 0, 0, 0.0, -self.p, 0.0, 0)

        rate = pos / sup
        div = rate - self.p
        ex = max(0.0, (pos - self.p * sup) / pos) if pos > 0 else 0.0
        return ItemsetStats(
            items=itemset,
            support_count=sup,
            pos_count=pos,
            pos_rate=rate,
            divergence=div,
            excess_fraction=ex,
            pos_mask=pos_mask,
        )

    def is_interesting(self, stats: ItemsetStats, s: float, delta: float) -> bool:
        """Check |S| / |D| >= s and div(S) >= delta."""
        return (
            stats.support_count >= s * self.n_instances
            and stats.divergence >= delta
        )


# ---------------------------------------------------------------------------
# Section 6.1: Tabular frequent itemset miners (Eclat, FP-Growth, Apriori)
# ---------------------------------------------------------------------------

def _build_vertical_tids(
    sample: Sequence[Tuple[Item, ...]],
    min_count: int,
    allowed_items: Optional[Set[Item]] = None,
) -> Dict[Item, int]:
    """Build vertical N-bit tidsets for items occurring >= min_count times."""
    item_tids: Dict[Item, int] = defaultdict(int)
    if allowed_items is None:
        for row_idx, row in enumerate(sample):
            bit = 1 << row_idx
            for item in row:
                item_tids[item] |= bit
    else:
        for row_idx, row in enumerate(sample):
            bit = 1 << row_idx
            for item in row:
                if item in allowed_items:
                    item_tids[item] |= bit
    return {item: mask for item, mask in item_tids.items() if mask.bit_count() >= min_count}


def mine_eclat(
    sample: Sequence[Tuple[Item, ...]],
    min_count: int,
    max_len: Optional[int] = None,
    allowed_items: Optional[Set[Item]] = None,
) -> Set[Itemset]:
    """Depth-first vertical Eclat over N-bit bitmasks with tabular mutual exclusion.

    Skips all same-attribute intersections (item[0] == other_item[0]) at zero cost.
    """
    if min_count <= 0:
        raise ValueError("min_count must be >= 1")
    if min_count > len(sample) or (max_len is not None and max_len <= 0):
        return set()

    tids = _build_vertical_tids(sample, min_count=min_count, allowed_items=allowed_items)
    freq_items: List[Tuple[Item, int]] = sorted(
        tids.items(), key=lambda kv: (kv[1].bit_count(), _item_sort_key(kv[0]))
    )
    results: Set[Itemset] = set()

    def recurse(prefix: Tuple[Item, ...], candidates: List[Tuple[Item, int]]) -> None:
        for i, (item, mask) in enumerate(candidates):
            new_prefix = prefix + (item,)
            results.add(frozenset(new_prefix))
            if max_len is not None and len(new_prefix) >= max_len:
                continue
            item_attr = item[0]
            next_cands: List[Tuple[Item, int]] = []
            for j in range(i + 1, len(candidates)):
                other_item, other_mask = candidates[j]
                # Tabular mutual exclusion: two values of the same attribute never co-occur.
                if other_item[0] == item_attr:
                    continue
                inter = mask & other_mask
                if inter.bit_count() >= min_count:
                    next_cands.append((other_item, inter))
            if next_cands:
                recurse(new_prefix, next_cands)

    recurse((), freq_items)
    return results


def mine_apriori(
    sample: Sequence[Tuple[Item, ...]],
    min_count: int,
    max_len: Optional[int] = None,
    allowed_items: Optional[Set[Item]] = None,
    max_candidates: Optional[int] = None,
) -> Set[Itemset]:
    """Breadth-first level-by-level Apriori with tabular mutual exclusion and budget.

    Explores valid tabular itemsets in strictly increasing length l = 1, 2, ..., max_len,
    skipping all same-attribute joins before evaluating support (so impossible pairs
    never consume ``max_candidates`` budget) and pruning any candidate with an
    infrequent (l - 1)-subset.
    """
    if min_count <= 0:
        raise ValueError("min_count must be >= 1")
    if min_count > len(sample) or (max_len is not None and max_len <= 0):
        return set()
    if max_candidates is not None and max_candidates <= 0:
        return set()

    tids = _build_vertical_tids(sample, min_count=min_count, allowed_items=allowed_items)
    # Sort strictly by (attr, str(val)) so every valid tuple has strictly increasing attributes.
    sorted_items = sorted(tids.keys(), key=_item_sort_key)

    # Level 1 (singletons).
    prev_level: Dict[Tuple[Item, ...], int] = {}
    results: Set[Itemset] = set()
    evaluated = 0
    for item in sorted_items:
        if max_candidates is not None and evaluated >= max_candidates:
            return results
        evaluated += 1
        tup = (item,)
        prev_level[tup] = tids[item]
        results.add(frozenset(tup))

    level_len = 2
    while prev_level and (max_len is None or level_len <= max_len):
        prev_keys = sorted(prev_level.keys(), key=lambda t: tuple(_item_sort_key(it) for it in t))
        n_prev = len(prev_keys)
        next_level: Dict[Tuple[Item, ...], int] = {}
        budget_hit = False

        # Group by (level_len - 2)-length prefix for Apriori self-join.
        i = 0
        while i < n_prev and not budget_hit:
            prefix = prev_keys[i][:-1]
            j = i + 1
            while j < n_prev and prev_keys[j][:-1] == prefix:
                j += 1

            for a in range(i, j):
                k1 = prev_keys[a]
                m1 = prev_level[k1]
                attr1 = k1[-1][0]
                for b in range(a + 1, j):
                    k2 = prev_keys[b]
                    # Tabular mutual exclusion: skip joining two values of the same attribute.
                    if k2[-1][0] == attr1:
                        continue
                    cand = k1 + (k2[-1],)

                    # Exact Apriori anti-monotone check on all (l - 1)-subsets.
                    if level_len > 2:
                        all_sub_freq = True
                        for drop_idx in range(level_len - 2):
                            sub = cand[:drop_idx] + cand[drop_idx + 1:]
                            if sub not in prev_level:
                                all_sub_freq = False
                                break
                        if not all_sub_freq:
                            continue

                    if max_candidates is not None and evaluated >= max_candidates:
                        budget_hit = True
                        break
                    evaluated += 1

                    inter = m1 & prev_level[k2]
                    if inter.bit_count() >= min_count:
                        next_level[cand] = inter
                        results.add(frozenset(cand))
                if budget_hit:
                    break
            i = j

        prev_level = next_level
        level_len += 1
        if budget_hit:
            break

    return results


class _FPNode:
    """Node in an FP-tree."""

    __slots__ = ("item", "count", "parent", "children", "link")

    def __init__(self, item: Optional[Item], count: int, parent: Optional["_FPNode"]):
        self.item: Optional[Item] = item
        self.count: int = count
        self.parent: Optional[_FPNode] = parent
        self.children: Dict[Item, _FPNode] = {}
        self.link: Optional[_FPNode] = None


def _build_fptree(
    weighted_rows: Sequence[Tuple[Sequence[Item], int]],
    min_count: int,
) -> Dict[Item, Tuple[int, Optional[_FPNode]]]:
    """Build an FP-tree and return its header table: item -> (total_count, head_node)."""
    counts: Dict[Item, int] = defaultdict(int)
    for row, w in weighted_rows:
        for item in row:
            counts[item] += w

    freq_counts = {item: c for item, c in counts.items() if c >= min_count}
    if not freq_counts:
        return {}

    order_rank: Dict[Item, int] = {
        item: idx
        for idx, (item, _) in enumerate(
            sorted(freq_counts.items(), key=lambda kv: (-kv[1], _item_sort_key(kv[0])))
        )
    }

    root = _FPNode(None, 0, None)
    heads: Dict[Item, Optional[_FPNode]] = {item: None for item in freq_counts}
    tails: Dict[Item, Optional[_FPNode]] = {item: None for item in freq_counts}

    for row, w in weighted_rows:
        filtered = [item for item in row if item in freq_counts]
        if not filtered:
            continue
        filtered.sort(key=order_rank.__getitem__)
        curr = root
        for item in filtered:
            child = curr.children.get(item)
            if child is None:
                child = _FPNode(item, w, curr)
                curr.children[item] = child
                tail = tails[item]
                if tail is None:
                    heads[item] = child
                else:
                    tail.link = child
                tails[item] = child
            else:
                child.count += w
            curr = child

    return {item: (freq_counts[item], heads[item]) for item in freq_counts}


def mine_fpgrowth(
    sample: Sequence[Tuple[Item, ...]],
    min_count: int,
    max_len: Optional[int] = None,
    allowed_items: Optional[Set[Item]] = None,
) -> Set[Itemset]:
    """Depth-first FP-Growth with optional recursion-depth length cap.

    Naturally respects tabular mutual exclusion because no row contains two
    values of the same attribute.
    """
    if min_count <= 0:
        raise ValueError("min_count must be >= 1")
    if min_count > len(sample) or (max_len is not None and max_len <= 0):
        return set()

    if allowed_items is None:
        initial_rows: List[Tuple[Sequence[Item], int]] = [(row, 1) for row in sample]
    else:
        initial_rows = [
            (tuple(item for item in row if item in allowed_items), 1) for row in sample
        ]

    header = _build_fptree(initial_rows, min_count=min_count)
    results: Set[Itemset] = set()

    def mine_tree(
        hdr: Dict[Item, Tuple[int, Optional[_FPNode]]],
        prefix: Tuple[Item, ...],
    ) -> None:
        items_asc = sorted(hdr.items(), key=lambda kv: (kv[1][0], _item_sort_key(kv[0])))
        for item, (_, head) in items_asc:
            new_prefix = prefix + (item,)
            results.add(frozenset(new_prefix))
            if max_len is not None and len(new_prefix) >= max_len:
                continue

            cond_rows: List[Tuple[Sequence[Item], int]] = []
            node = head
            while node is not None:
                path: List[Item] = []
                anc = node.parent
                while anc is not None and anc.item is not None:
                    path.append(anc.item)
                    anc = anc.parent
                if path:
                    cond_rows.append((path, node.count))
                node = node.link

            if cond_rows:
                cond_header = _build_fptree(cond_rows, min_count=min_count)
                if cond_header:
                    mine_tree(cond_header, new_prefix)

    if header:
        mine_tree(header, ())
    return results


def mine_frequent_itemsets(
    sample: Sequence[Tuple[Item, ...]],
    min_count: int,
    max_len: Optional[int] = None,
    miner: str = "eclat",
    allowed_items: Optional[Set[Item]] = None,
    apriori_max_candidates: Optional[int] = None,
) -> Set[Itemset]:
    """Dispatch to tabular Eclat, FP-Growth, or breadth-first Apriori."""
    if miner == "eclat":
        return mine_eclat(sample, min_count=min_count, max_len=max_len, allowed_items=allowed_items)
    if miner == "fpgrowth":
        return mine_fpgrowth(sample, min_count=min_count, max_len=max_len, allowed_items=allowed_items)
    if miner == "apriori":
        return mine_apriori(
            sample,
            min_count=min_count,
            max_len=max_len,
            allowed_items=allowed_items,
            max_candidates=apriori_max_candidates,
        )
    raise ValueError(f"unknown miner: {miner!r} (expected 'eclat', 'fpgrowth', or 'apriori')")


# ---------------------------------------------------------------------------
# Section 6: Common pre-filtering + Section 6.1 (Direct) vs. 6.2 (Parallel subsampling)
# ---------------------------------------------------------------------------

def _run_feature_submine(
    args: Tuple[
        Sequence[Tuple[Item, ...]],
        Set[Item],
        int,
        Optional[int],
        str,
        Optional[int],
    ],
) -> Set[Itemset]:
    """Top-level picklable worker for parallel random feature subsampling."""
    sample, allowed_items, min_count, max_len, miner, apriori_max_cands = args
    return mine_frequent_itemsets(
        sample=sample,
        min_count=min_count,
        max_len=max_len,
        miner=miner,
        allowed_items=allowed_items,
        apriori_max_candidates=apriori_max_cands,
    )


def mine_sample_candidates(
    sample: Sequence[Tuple[Item, ...]],
    min_count: int,
    item_min_count: Optional[int] = None,
    mining_strategy: str = "direct",
    miner: str = "eclat",
    max_len: Optional[int] = None,
    apriori_max_candidates: Optional[int] = None,
    n_feature_subsets: int = 10,
    subset_attributes: Optional[int] = None,
    n_workers: int = 1,
    rng: Optional[random.Random] = None,
    executor: Optional[ProcessPoolExecutor] = None,
) -> Tuple[Set[Itemset], int, int]:
    """Mine candidate itemsets from an N-row tabular sample X (Section 6).

    First applies the common pre-filtering step at count threshold ``item_min_count``
    (defaulting to ``min_count``; pass 1 for unfiltered or 2 for >= 2 items),
    yielding n_m active attributes (each with c_i <= floor(N / m_item) active values)
    and d_m active items. Then runs either:
      - ``mining_strategy="direct"`` (Section 6.1): mines directly on all active items.
      - ``mining_strategy="random_subsampling"`` (Section 6.2): draws B random subsets
        of L active attributes uniformly without replacement, projects X onto each
        column subset, mines in parallel across ``n_workers`` workers, and unions results.

    Returns:
        (candidates, n_active_attrs, d_active_items)
    """
    if mining_strategy not in ("direct", "random_subsampling"):
        raise ValueError(
            f"unknown mining_strategy: {mining_strategy!r} "
            "(expected 'direct' or 'random_subsampling')"
        )
    if rng is None:
        rng = random.Random()

    m_item = min_count if item_min_count is None else item_min_count
    if m_item <= 0:
        raise ValueError("item_min_count must be >= 1")

    # Common pre-filtering step: keep items occurring >= m_item times in X.
    item_counts: Dict[Item, int] = defaultdict(int)
    for row in sample:
        for item in row:
            item_counts[item] += 1

    active_items: Set[Item] = {item for item, cnt in item_counts.items() if cnt >= m_item}
    attr_to_items: Dict[str, Set[Item]] = defaultdict(set)
    for item in active_items:
        attr_to_items[item[0]].add(item)

    n_active_attrs = len(attr_to_items)
    d_active_items = len(active_items)
    if not active_items:
        return set(), 0, 0

    if mining_strategy == "direct":
        cands = mine_frequent_itemsets(
            sample=sample,
            min_count=min_count,
            max_len=max_len,
            miner=miner,
            allowed_items=active_items,
            apriori_max_candidates=apriori_max_candidates,
        )
        return cands, n_active_attrs, d_active_items

    # Section 6.2: Parallel random feature subsampling by attribute (column).
    if n_feature_subsets < 1:
        raise ValueError("n_feature_subsets (B) must be >= 1")
    active_attrs_sorted = sorted(attr_to_items.keys())
    L = (
        max(1, min(n_active_attrs, n_active_attrs // 2))
        if subset_attributes is None
        else min(subset_attributes, n_active_attrs)
    )
    if L < 1:
        raise ValueError("subset_attributes (L) must be >= 1")

    # Map attribute name -> column position in the fixed-width sample rows for O(N*L) slicing.
    attr_to_col_idx: Dict[str, int] = (
        {item[0]: idx for idx, item in enumerate(sample[0])} if sample else {}
    )

    tasks: List[Tuple[Sequence[Tuple[Item, ...]], Set[Item], int, Optional[int], str, Optional[int]]] = []
    for _ in range(n_feature_subsets):
        chosen_attrs = rng.sample(active_attrs_sorted, k=L)
        allowed_j: Set[Item] = set()
        col_indices: List[int] = []
        for attr in chosen_attrs:
            allowed_j.update(attr_to_items[attr])
            if attr in attr_to_col_idx:
                col_indices.append(attr_to_col_idx[attr])
        # Project fixed-width rows directly onto the L chosen columns.
        projected_sample = [tuple(row[c] for c in col_indices) for row in sample]
        tasks.append((projected_sample, allowed_j, min_count, max_len, miner, apriori_max_candidates))

    merged: Set[Itemset] = set()
    if n_workers <= 1 or len(tasks) == 1:
        for task in tasks:
            merged.update(_run_feature_submine(task))
    elif executor is not None:
        for sub_cands in executor.map(_run_feature_submine, tasks):
            merged.update(sub_cands)
    else:
        with ProcessPoolExecutor(max_workers=n_workers) as pool:
            for sub_cands in pool.map(_run_feature_submine, tasks):
                merged.update(sub_cands)

    return merged, n_active_attrs, d_active_items


# ---------------------------------------------------------------------------
# Coverage evaluation and offline greedy benchmark (Section 4 / Section 7)
# ---------------------------------------------------------------------------

def _iter_set_bits(mask: int) -> Iterable[int]:
    """Yield indices of 1-bits in a non-negative integer bitmask."""
    while mask:
        low = mask & -mask
        yield low.bit_length() - 1
        mask ^= low


def marginal_gain(stats: ItemsetStats, v: Sequence[float]) -> float:
    """Compute Delta F(T | R) = sum_{x in T^+} max(0, ex(T) - v(x; R))."""
    ex = stats.excess_fraction
    if ex <= 0.0:
        return 0.0
    gain = 0.0
    for pos_idx in _iter_set_bits(stats.pos_mask):
        diff = ex - v[pos_idx]
        if diff > 0.0:
            gain += diff
    return gain


def apply_itemset_to_coverage(
    stats: ItemsetStats,
    v: List[float],
    w: Optional[List[float]],
    one_minus_p: float,
) -> float:
    """Update v(x; R) (and residual weights w(x; R) if given) after adding T."""
    ex = stats.excess_fraction
    gain = 0.0
    for pos_idx in _iter_set_bits(stats.pos_mask):
        if ex > v[pos_idx]:
            gain += ex - v[pos_idx]
            v[pos_idx] = ex
            if w is not None:
                w[pos_idx] = max(0.0, one_minus_p - ex)
    return gain


def greedy_summarize(
    interesting: Sequence[ItemsetStats],
    n_pos: int,
    k: int,
    min_gain: float = 0.0,
) -> Tuple[List[ItemsetStats], float]:
    """Exact offline greedy maximizer of F(R) (Section 4.2 / Section 7.2)."""
    v = [0.0] * n_pos
    chosen: List[ItemsetStats] = []
    chosen_sets: Set[Itemset] = set()
    total_cov = 0.0

    for _ in range(k):
        best_stats: Optional[ItemsetStats] = None
        best_gain = min_gain
        for st in interesting:
            if st.items in chosen_sets:
                continue
            g = marginal_gain(st, v)
            if best_stats is None:
                if g > min_gain:
                    best_stats, best_gain = st, g
            else:
                if g > best_gain + 1e-12 or (
                    abs(g - best_gain) <= 1e-12
                    and len(st.items) < len(best_stats.items)
                ):
                    best_stats, best_gain = st, g
        if best_stats is None or best_gain <= min_gain:
            break
        actual_gain = apply_itemset_to_coverage(best_stats, v, None, 1.0)
        chosen.append(best_stats)
        chosen_sets.add(best_stats.items)
        total_cov += actual_gain

    return chosen, total_cov


# ---------------------------------------------------------------------------
# Adaptive R-round coverage-driven discovery (Section 5 / Section 8)
# ---------------------------------------------------------------------------

def adaptive_coverage_discovery(
    data: Union[Dataset, Any],
    s: float,
    delta: float,
    k: int,
    outcome_col: str = "Outcome",
    missing_label: str = "Missing",
    drop_near_constant_threshold: Optional[float] = None,
    delta_min: Optional[float] = None,
    gamma: float = 0.5,
    eta: float = 0.05,
    fixed_sample_size: Optional[int] = None,
    max_rounds: Optional[int] = None,
    # Weighting & selection controls (Section 5):
    mode: str = "single",
    weighting: str = "residual",
    max_pos_rate: Optional[float] = None,
    ceiling_buffer: Optional[float] = None,
    max_add_per_round: int = 1,
    item_disjoint_in_round: bool = True,
    batch_gain_ratio: float = 0.5,
    # Sample-mining controls (Section 6):
    item_min_count: Optional[int] = None,
    min_itemset_count: Optional[int] = None,
    mining_strategy: str = "direct",
    miner: str = "eclat",
    max_itemset_len: Optional[int] = None,
    apriori_max_candidates: Optional[int] = None,
    n_feature_subsets: int = 10,
    subset_attributes: Optional[int] = None,
    n_workers: int = 1,
    rng: Optional[random.Random] = None,
) -> DiscoveryResult:
    """Adaptive R-round coverage-driven divergent subgroup discovery on a DataFrame.

    Args:
        data: Either a ``pandas.DataFrame`` (with binary ``outcome_col`` column
            defaulting to ``"Outcome"`` and attribute columns taking finite distinct
            values) or a pre-built ``Dataset`` (avoids repeating Pass 0 across
            multiple controlled experiments).
        s, delta: Support threshold (|S|/|D| >= s) and divergence threshold (div >= delta).
        k: Target summary size (|R| <= k).
        item_min_count: Pre-filter threshold m_item on items in each N-sample
            (default None uses m = ceil(tau_r * N_r); pass 1 for unfiltered, 2 for >=2).
        min_itemset_count: Optional explicit override for miner count threshold m.
        mining_strategy: "direct" (Section 6.1) or "random_subsampling" (Section 6.2).
        miner: "eclat", "fpgrowth", or "apriori" (used in both 6.1 and 6.2).
        max_itemset_len: Explicit length cap l_max (None for uncapped).
        apriori_max_candidates: Optional evaluation budget for breadth-first Apriori.
        n_feature_subsets (B), subset_attributes (L), n_workers:
            Parallel random feature subsampling controls for Section 6.2.
    """
    t_start = time.perf_counter()
    dataset = (
        data
        if isinstance(data, Dataset)
        else Dataset(
            data,
            outcome_col=outcome_col,
            missing_label=missing_label,
            drop_near_constant_threshold=drop_near_constant_threshold,
        )
    )
    if rng is None:
        rng = random.Random()
    if mode not in ("single", "threshold"):
        raise ValueError(f"unknown mode: {mode}")
    if weighting not in ("residual", "uniform", "hard_exclusion"):
        raise ValueError(f"unknown weighting: {weighting}")
    if max_add_per_round < 1:
        raise ValueError("max_add_per_round must be >= 1")
    if max_pos_rate is not None and not (dataset.p < max_pos_rate <= 1.0):
        raise ValueError("max_pos_rate must lie in (p, 1]")

    R = k if max_rounds is None else max_rounds
    one_minus_p = 1.0 - dataset.p
    fixed_ceiling = (
        1.0 - dataset.p / max_pos_rate if max_pos_rate is not None else one_minus_p
    )
    W_0 = fixed_ceiling * dataset.n_pos
    if delta_min is None:
        delta_min = s * delta * dataset.n_instances

    v: List[float] = [0.0] * dataset.n_pos
    coverage = 0.0

    summary: List[ItemsetStats] = []
    summary_sets: Set[Itemset] = set()
    verified_cache: Dict[Itemset, ItemsetStats] = {}
    interesting_pool: Dict[Itemset, ItemsetStats] = {}
    round_logs: List[RoundLog] = []

    current_delta_target = max(delta_min, 0.25 * W_0) if mode == "threshold" else delta_min
    W = W_0

    use_pool = (
        mining_strategy == "random_subsampling"
        and n_workers > 1
        and n_feature_subsets > 1
    )
    pool_ctx = ProcessPoolExecutor(max_workers=n_workers) if use_pool else None

    try:
        for r in range(1, R + 1):
            if len(summary) >= k:
                break

            if ceiling_buffer is not None and interesting_pool:
                max_ex_seen = max(st.excess_fraction for st in interesting_pool.values())
                ceiling_M = min(fixed_ceiling, (1.0 + ceiling_buffer) * max_ex_seen)
            else:
                ceiling_M = fixed_ceiling

            if weighting == "residual":
                sample_weights = [max(0.0, ceiling_M - v_i) for v_i in v]
                weight_sum = sum(sample_weights)
            elif weighting == "uniform":
                sample_weights = [one_minus_p] * dataset.n_pos
                weight_sum = one_minus_p * dataset.n_pos
            else:  # hard_exclusion
                sample_weights = [0.0 if v_i > 0.0 else one_minus_p for v_i in v]
                weight_sum = sum(sample_weights)

            W = weight_sum
            if weight_sum < delta_min or weight_sum <= 1e-12:
                break

            if mode == "threshold":
                while current_delta_target > delta_min and current_delta_target > 0.5 * weight_sum:
                    current_delta_target = max(delta_min, 0.5 * current_delta_target)

            target_gain = current_delta_target if mode == "threshold" else delta_min
            q_r = min(1.0, target_gain / weight_sum)
            tau_r = (1.0 - gamma) * q_r

            if fixed_sample_size is not None:
                N_r = fixed_sample_size
            else:
                N_r = math.ceil((2.0 / (gamma * gamma * q_r)) * math.log(max(2, R) / eta))

            m_mine = (
                min_itemset_count
                if min_itemset_count is not None
                else max(1, math.ceil(tau_r * N_r))
            )

            # Step 1: Draw N_r positive rows i.i.d. proportional to sample_weights.
            sampled_rows = rng.choices(dataset.pos_rows, weights=sample_weights, k=N_r)

            # Step 2: Mine the N_r-row tabular sample (Sec. 6.1 direct or Sec. 6.2 subsampling).
            t_mine = time.perf_counter()
            candidates, n_act_attrs, d_act_items = mine_sample_candidates(
                sample=sampled_rows,
                min_count=m_mine,
                item_min_count=item_min_count,
                mining_strategy=mining_strategy,
                miner=miner,
                max_len=max_itemset_len,
                apriori_max_candidates=apriori_max_candidates,
                n_feature_subsets=n_feature_subsets,
                subset_attributes=subset_attributes,
                n_workers=n_workers,
                rng=rng,
                executor=pool_ctx,
            )
            mining_sec = time.perf_counter() - t_mine

            # Step 3: Verify only unseen candidates F_r \ F_seen on D.
            new_candidates = [c for c in candidates if c not in verified_cache]
            for cand in new_candidates:
                st = dataset.verify_itemset(cand)
                verified_cache[cand] = st
                if dataset.is_interesting(st, s=s, delta=delta):
                    interesting_pool[cand] = st

            # Step 4 & 5: Greedily update summary R and coverage v(x; R).
            added_this_round: List[Itemset] = []
            used_items_this_round: Set[Item] = set()
            round_gain = 0.0

            def pick_best(
                min_required: float,
                forbid_items: Optional[Set[Item]] = None,
            ) -> Tuple[Optional[ItemsetStats], float]:
                best_st: Optional[ItemsetStats] = None
                best_g = min_required
                for itemset, st in interesting_pool.items():
                    if itemset in summary_sets:
                        continue
                    if forbid_items and not itemset.isdisjoint(forbid_items):
                        continue
                    g = marginal_gain(st, v)
                    if best_st is None:
                        if g >= min_required and g > 1e-12:
                            best_st, best_g = st, g
                    else:
                        if g > best_g + 1e-12 or (
                            abs(g - best_g) <= 1e-12
                            and len(st.items) < len(best_st.items)
                        ):
                            best_st, best_g = st, g
                return best_st, best_g

            if mode == "single":
                first_gain = 0.0
                for add_idx in range(max_add_per_round):
                    if len(summary) >= k:
                        break
                    if add_idx == 0:
                        best_st, _ = pick_best(min_required=0.0)
                    else:
                        min_req = max(delta_min, batch_gain_ratio * first_gain)
                        forbid = used_items_this_round if item_disjoint_in_round else None
                        best_st, _ = pick_best(min_required=min_req, forbid_items=forbid)
                    if best_st is None:
                        break
                    g = apply_itemset_to_coverage(best_st, v, None, one_minus_p)
                    if add_idx == 0:
                        first_gain = g
                    summary.append(best_st)
                    summary_sets.add(best_st.items)
                    used_items_this_round.update(best_st.items)
                    coverage += g
                    added_this_round.append(best_st.items)
                    round_gain += g
            else:
                while len(summary) < k:
                    forbid = (
                        used_items_this_round
                        if (item_disjoint_in_round and added_this_round)
                        else None
                    )
                    best_st, _ = pick_best(
                        min_required=current_delta_target, forbid_items=forbid
                    )
                    if best_st is None:
                        break
                    g = apply_itemset_to_coverage(best_st, v, None, one_minus_p)
                    summary.append(best_st)
                    summary_sets.add(best_st.items)
                    used_items_this_round.update(best_st.items)
                    coverage += g
                    added_this_round.append(best_st.items)
                    round_gain += g

                if not added_this_round and current_delta_target > delta_min:
                    current_delta_target = max(delta_min, 0.5 * current_delta_target)

            W = max(0.0, weight_sum - round_gain)
            round_logs.append(
                RoundLog(
                    round_idx=r,
                    total_weight=weight_sum,
                    q_r=q_r,
                    sample_threshold=tau_r,
                    sample_size=N_r,
                    min_count=m_mine,
                    active_attrs=n_act_attrs,
                    active_items=d_act_items,
                    candidates_mined=len(candidates),
                    new_candidates_verified=len(new_candidates),
                    added_itemsets=added_this_round,
                    marginal_gain=round_gain,
                    cumulative_coverage=coverage,
                    mining_time_sec=mining_sec,
                )
            )
    finally:
        if pool_ctx is not None:
            pool_ctx.shutdown(wait=True)

    return DiscoveryResult(
        summary=summary,
        coverage=coverage,
        remaining_weight=W,
        total_candidates_verified=len(verified_cache),
        interesting_discovered=len(interesting_pool),
        total_time_sec=time.perf_counter() - t_start,
        rounds=round_logs,
    )


# ---------------------------------------------------------------------------
# Controlled-experiment benchmark (tabular DataFrame with Outcome column)
# ---------------------------------------------------------------------------

def build_synthetic_dataframe(
    n_instances: int = 20_000,
    n_noise_attrs: int = 10,
    n_rare_attrs: int = 12,
    seed: int = 42,
) -> Tuple[Any, List[Tuple[str, Itemset]]]:
    """Build a synthetic tabular DataFrame with an ``Outcome`` column in {0, 1}.

    Returns a ``pandas.DataFrame`` if pandas is installed (otherwise a minimal
    DataFrame-compatible table) together with the planted ground-truth itemsets.
    Includes 3-valued attributes (True / False / Missing), balanced noise
    attributes, and high-cardinality rare attributes.
    """
    rng = random.Random(seed)
    signal_attrs = ("A", "B", "C", "D", "E", "F", "G", "H", "A_dup")
    cols: Dict[str, List[Any]] = {name: [] for name in signal_attrs}
    for j in range(n_noise_attrs):
        cols[f"N{j}"] = []
    for j in range(n_rare_attrs):
        cols[f"R{j}"] = []
    cols["TriFlag"] = []  # 3-valued column: "True", "False", None -> "Missing"
    cols["Outcome"] = []

    tri_domain = ("True", "False", None)

    for _ in range(n_instances):
        for j in range(n_noise_attrs):
            cols[f"N{j}"].append(rng.randrange(5))
        for j in range(n_rare_attrs):
            cols[f"R{j}"].append(rng.randrange(50))
        cols["TriFlag"].append(rng.choice(tri_domain))

        vals = {
            name: (1 if rng.random() < 0.12 else 0)
            for name in ("A", "B", "C", "D", "E", "F", "G", "H")
        }
        if vals["A"] == 1 and vals["B"] == 1:
            vals["B"] = 0
        if vals["C"] == 1:
            vals["C"] = 0
        if vals["E"] == 1 and vals["F"] == 1:
            vals["F"] = 0
        if vals["G"] == 1 and vals["H"] == 1:
            vals["H"] = 0
        vals["A_dup"] = vals["A"]

        u = rng.random()
        if u < 0.095:
            vals["A"], vals["B"] = 1, 1
            vals["A_dup"] = 1 if rng.random() < 0.95 else 0
            y = 1 if rng.random() < 0.80 else 0
        elif u < 0.117:
            vals["C"], vals["D"] = 1, 1
            y = 1 if rng.random() < 0.85 else 0
        elif u < 0.255:
            vals["C"], vals["D"] = 1, 0
            y = 1 if rng.random() < 0.26 else 0
        elif u < 0.280:
            vals["E"], vals["F"] = 1, 1
            y = 1 if rng.random() < 0.34 else 0
        elif u < 0.305:
            vals["G"], vals["H"] = 1, 1
            y = 1 if rng.random() < 0.34 else 0
        else:
            y = 1 if rng.random() < 0.015 else 0

        for name in signal_attrs:
            cols[name].append(vals[name])
        cols["Outcome"].append(y)

    df = pd.DataFrame(cols) if pd is not None else _SimpleDataFrame(cols)
    planted = [
        ("S1 (dominant)", frozenset({("A", 1), ("B", 1)})),
        ("S_broad (mild)", frozenset({("C", 1)})),
        ("S_sharp (nested in S_broad)", frozenset({("C", 1), ("D", 1)})),
        ("S2 (disjoint boundary)", frozenset({("E", 1), ("F", 1)})),
        ("S3 (disjoint boundary)", frozenset({("G", 1), ("H", 1)})),
    ]
    return df, planted


def verify_miner_equivalence(ds: Dataset) -> None:
    """Assert that tabular Eclat, FP-Growth, and uncapped Apriori match identically."""
    rng = random.Random(7)
    sample = rng.choices(ds.pos_rows, k=120)
    for min_c, max_l in [(18, 3), (30, 4), (45, None)]:
        c_eclat = mine_eclat(sample, min_count=min_c, max_len=max_l)
        c_fp = mine_fpgrowth(sample, min_count=min_c, max_len=max_l)
        c_ap = mine_apriori(sample, min_count=min_c, max_len=max_l)
        assert c_eclat == c_fp, f"Eclat != FP-Growth for m={min_c}, max_len={max_l}"
        assert c_eclat == c_ap, f"Eclat != Apriori for m={min_c}, max_len={max_l}"
        # Sanity check: no valid tabular itemset ever contains two values of the same attribute.
        for it in c_eclat:
            attrs = [a for a, _ in it]
            assert len(attrs) == len(set(attrs)), f"duplicate attribute in {it}"


def run_demo() -> None:
    df, planted = build_synthetic_dataframe()
    ds = Dataset(df, outcome_col="Outcome")
    verify_miner_equivalence(ds)
    print(
        f"Miner equivalence & tabular mutual-exclusion checks passed "
        f"(pandas={'yes' if pd is not None else 'no (using fallback)'}).\n"
    )

    s = 0.02
    delta = 0.12
    k = 5
    delta_min = s * delta * ds.n_instances  # 48 excess positives

    planted_stats = [ds.verify_itemset(it) for _, it in planted]
    _, planted_opt = greedy_summarize(planted_stats, ds.n_pos, k=k)
    print(
        f"Tabular Dataset: |D|={ds.n_instances}, |D^+|={ds.n_pos}, p={ds.p:.4f}, "
        f"n={len(ds.attributes)} attrs, planted greedy optimum F={planted_opt:.1f}\n"
    )

    # Verify direct DataFrame entry point works as well as pre-built Dataset.
    smoke = adaptive_coverage_discovery(
        df, s=s, delta=delta, k=2, max_itemset_len=2, fixed_sample_size=100,
        mode="threshold", rng=random.Random(1),
    )
    assert len(smoke.summary) >= 1 and smoke.coverage > 0

    experiments = [
        (
            "6.1 Direct Eclat (l_max=3, threshold-greedy)",
            dict(
                mode="threshold",
                mining_strategy="direct",
                miner="eclat",
                max_itemset_len=3,
                fixed_sample_size=150,
                max_rounds=8,
            ),
        ),
        (
            "6.1 Direct FP-Growth (l_max=3, threshold-greedy)",
            dict(
                mode="threshold",
                mining_strategy="direct",
                miner="fpgrowth",
                max_itemset_len=3,
                fixed_sample_size=150,
                max_rounds=8,
            ),
        ),
        (
            "6.1 Direct Apriori uncapped (l_max=3, threshold-greedy)",
            dict(
                mode="threshold",
                mining_strategy="direct",
                miner="apriori",
                max_itemset_len=3,
                apriori_max_candidates=None,
                fixed_sample_size=150,
                max_rounds=8,
            ),
        ),
        (
            "6.1 Direct Apriori budgeted (max_cands=500, l_max=3)",
            dict(
                mode="threshold",
                mining_strategy="direct",
                miner="apriori",
                max_itemset_len=3,
                apriori_max_candidates=500,
                fixed_sample_size=150,
                max_rounds=8,
            ),
        ),
        (
            "6.2 Random subsampling (m_item=1 [unfiltered], B=20, L=10, w=1)",
            dict(
                mode="threshold",
                mining_strategy="random_subsampling",
                miner="eclat",
                item_min_count=1,
                max_itemset_len=3,
                n_feature_subsets=20,
                subset_attributes=10,
                n_workers=1,
                fixed_sample_size=150,
                max_rounds=8,
            ),
        ),
        (
            "6.2 Random subsampling (m_item=m [lossless], B=20, L=10, w=1)",
            dict(
                mode="threshold",
                mining_strategy="random_subsampling",
                miner="eclat",
                item_min_count=None,
                max_itemset_len=3,
                n_feature_subsets=20,
                subset_attributes=10,
                n_workers=1,
                fixed_sample_size=150,
                max_rounds=8,
            ),
        ),
        (
            "6.2 Random subsampling (m_item=m, B=20, L=10, n_workers=4)",
            dict(
                mode="threshold",
                mining_strategy="random_subsampling",
                miner="eclat",
                item_min_count=None,
                max_itemset_len=3,
                n_feature_subsets=20,
                subset_attributes=10,
                n_workers=4,
                fixed_sample_size=150,
                max_rounds=8,
            ),
        ),
    ]

    header = (
        f"{'Experiment':62s} | {'F(R)':>7s} | {'Rnds':>4s} | "
        f"{'ActAttr':>7s} | {'Verified':>8s} | {'Time(s)':>7s}"
    )
    print(header)
    print("-" * len(header))
    for label, kwargs in experiments:
        res = adaptive_coverage_discovery(
            ds,
            s=s,
            delta=delta,
            k=k,
            delta_min=delta_min,
            gamma=0.5,
            eta=0.05,
            weighting="residual",
            ceiling_buffer=0.15,
            rng=random.Random(123),
            **kwargs,
        )
        avg_attrs = (
            sum(lg.active_attrs for lg in res.rounds) / len(res.rounds)
            if res.rounds
            else 0.0
        )
        print(
            f"{label:62s} | {res.coverage:7.1f} | {len(res.rounds):4d} | "
            f"{avg_attrs:7.1f} | {res.total_candidates_verified:8d} | {res.total_time_sec:7.3f}"
        )


if __name__ == "__main__":
    run_demo()
