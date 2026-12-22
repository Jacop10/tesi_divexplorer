"""Algoritmo del prof. De Alfaro (riassunto con copertura) sui nostri dataset.

Il codice del prof. e' in divexplorer/approximate_algorithms/adaptive_divergence.py,
copiato COSI' COM'E' (versione con DataFrame, paper_short sezioni 4-6). Questo file:
  1. prende un nostro dataset, toglie le righe senza outcome (es. FPR: le righe vere
     positive), rende gli attributi stringhe e passa il DataFrame alla classe
     Dataset del prof. (i valori mancanti diventano "Missing", come fa lui);
  2. lancia adaptive_coverage_discovery con i parametri scelti da riga di comando
     (default = quelli della funzione del prof., tranne la lunghezza massima);
  3. stampa i turni, il riassunto, la copertura F(R) e i tempi;
  4. con --greedy calcola il riferimento: DivExplorer trova TUTTI i sottogruppi
     interessanti (supporto >= s, divergenza >= delta) e su questi si applica il
     greedy offline del paper (Teorema 7). Si stampa a che percentuale del greedy
     arriva l'algoritmo.

Parametri principali (vedi il README del prof.):
  --mode single | threshold        un sottogruppo per turno (sez. 5.2) oppure soglia di
                                   guadagno alta che si dimezza (sez. 5.3)
  --weighting residual | uniform | hard_exclusion
  --ceiling-buffer c               tetto adattivo ai pesi (sez. 5.3), default nessuno
  --miner eclat | fpgrowth | apriori
  --strategia direct | random_subsampling   sez. 6.1 oppure 6.2 (attributi a caso)
  --B, --L, --workers              per random_subsampling: B gruppi di L attributi
  --max-len                        lunghezza massima dei sottogruppi (sez. 6.1)

Esempi:
  python benchmarks/adaptive_coverage.py --datasets nyc_20 --greedy
  python benchmarks/adaptive_coverage.py --datasets nyc_30 --mode threshold
  python benchmarks/adaptive_coverage.py --datasets nyc_40 --strategia random_subsampling --B 20 --L 10 --workers 4

I risultati si salvano in benchmarks/results/copertura/.
"""
import argparse
import os
import random
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))          # cartella principale del repository
sys.path.insert(0, HERE)

from divexplorer.approximate_algorithms.adaptive_divergence import (  # noqa: E402
    Dataset, adaptive_coverage_discovery, format_itemset)


def prepara(df, attrs, outcome, kind):
    """Righe con outcome, outcome 0/1, attributi come stringhe (NaN resta NaN)."""
    if kind != "bool":
        raise SystemExit("per ora solo outcome booleani")
    df = df.loc[df[outcome].notna(), list(attrs) + [outcome]].reset_index(drop=True)
    for a in attrs:
        df[a] = df[a].where(df[a].isna(), df[a].astype(str))
    df[outcome] = df[outcome].astype(int)
    return df


# ---------------------------------------------------------------------------
# Riferimento: greedy offline sui sottogruppi interessanti di DivExplorer
# ---------------------------------------------------------------------------

def interessanti_divexplorer(df, attrs, outcome, s, delta):
    """Sottogruppi con supporto >= s e divergenza >= delta, come insiemi di coppie
    (attributo, valore), lo stesso formato del codice del prof."""
    from divexplorer import DivergenceExplorer
    t = time.perf_counter()
    res = DivergenceExplorer(df).get_pattern_divergence(
        min_support=s, attributes=list(attrs), boolean_outcomes=[outcome])
    res = res[(res["length"] > 0) & (res[f"{outcome}_div"] >= delta)]
    items = [frozenset(tuple(it.split("=", 1)) for it in i) for i in res["itemset"]]
    return items, time.perf_counter() - t


def _bits_to_idx(mask, n):
    b = np.frombuffer(mask.to_bytes((n + 7) // 8, "little"), dtype=np.uint8)
    return np.flatnonzero(np.unpackbits(b, bitorder="little")[:n])


def greedy_veloce(stats, n_pos, k):
    """Stesso risultato di greedy_summarize del prof. (guadagno = somma sui positivi del
    sottogruppo di max(0, ex - v(x)), a parita' vince il piu' corto), ma con numpy:
    con decine di migliaia di sottogruppi la versione in Python puro e' troppo lenta."""
    stats = [st for st in stats if st.excess_fraction > 0]
    if not stats:
        return [], 0.0
    idx = [_bits_to_idx(st.pos_mask, n_pos) for st in stats]
    lens = np.array([len(i) for i in idx])
    cols = np.concatenate(idx)
    ex = np.repeat([st.excess_fraction for st in stats], lens)
    starts = np.concatenate([[0], np.cumsum(lens)[:-1]])
    length = np.array([len(st.items) for st in stats])
    v = np.zeros(n_pos)
    chosen, total, used = [], 0.0, np.zeros(len(stats), bool)
    for _ in range(k):
        gain = np.add.reduceat(np.maximum(0.0, ex - v[cols]), starts)
        gain[used] = -1.0
        best = gain.max()
        if best <= 1e-12:
            break
        tied = np.flatnonzero(gain >= best - 1e-12)
        j = tied[np.argmin(length[tied])]
        i = idx[j]
        v[i] = np.maximum(v[i], stats[j].excess_fraction)
        used[j] = True
        chosen.append(stats[j])
        total += gain[j]
    return chosen, total


# ---------------------------------------------------------------------------

def stampa_riassunto(titolo, summary):
    print(f"  {titolo}:")
    for j, st in enumerate(summary, 1):
        print(f"    #{j:2d} sup={st.support_count:6d} tasso={st.pos_rate:.3f} "
              f"div={st.divergence:+.3f} ex={st.excess_fraction:.3f}  {format_itemset(st.items)}")


def main():
    from datasets_large import LOADERS
    from datasets_small import synthetic
    LOADERS = dict(LOADERS, synthetic_small=synthetic)

    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--datasets", nargs="+", required=True, choices=list(LOADERS))
    p.add_argument("--min-support", type=float, default=0.05, help="s")
    p.add_argument("--delta", type=float, default=0.03, help="divergenza minima")
    p.add_argument("--k", type=int, default=10, help="sottogruppi nel riassunto")
    p.add_argument("--gamma", type=float, default=0.5, help="margine (soglia = (1-gamma) q_r)")
    p.add_argument("--eta", type=float, default=0.05, help="probabilita' di fallimento")
    p.add_argument("--N", type=int, default=None,
                   help="righe positive per campione (default: N_r teorico)")
    p.add_argument("--mode", default="single", choices=["single", "threshold"])
    p.add_argument("--max-rounds", type=int, default=None,
                   help="numero massimo di turni R (default k; con threshold servono di "
                        "piu', perche' i turni senza aggiunte dimezzano la soglia)")
    p.add_argument("--weighting", default="residual",
                   choices=["residual", "uniform", "hard_exclusion"])
    p.add_argument("--ceiling-buffer", type=float, default=None,
                   help="tetto adattivo ai pesi M = min(1-p, (1+c) max ex visto)")
    p.add_argument("--max-add", type=int, default=1,
                   help="sottogruppi aggiunti per turno in modo single (b)")
    p.add_argument("--miner", default="eclat", choices=["eclat", "fpgrowth", "apriori"])
    p.add_argument("--apriori-budget", type=int, default=None,
                   help="massimo di candidati valutati da apriori")
    p.add_argument("--strategia", default="direct", choices=["direct", "random_subsampling"])
    p.add_argument("--B", type=int, default=10, help="random_subsampling: gruppi di attributi")
    p.add_argument("--L", type=int, default=None,
                   help="random_subsampling: attributi per gruppo (default meta' degli attivi)")
    p.add_argument("--workers", type=int, default=1, help="random_subsampling: processi")
    p.add_argument("--item-min-count", type=int, default=None,
                   help="pre-filtro sugli item del campione (default = soglia m)")
    p.add_argument("--max-len", type=int, default=4,
                   help="lunghezza massima dei sottogruppi (0 = nessun limite)")
    p.add_argument("--quasi-costanti", type=float, default=None,
                   help="togliere gli attributi con un valore su almeno questa frazione di righe")
    p.add_argument("--greedy", action="store_true",
                   help="calcolare anche il riferimento (DivExplorer + greedy offline)")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    max_len = args.max_len or None

    righe = []
    for name in args.datasets:
        df, attrs, outcome, kind, nome = LOADERS[name]()
        df = prepara(df, attrs, outcome, kind)
        t0 = time.perf_counter()
        ds = Dataset(df, outcome_col=outcome,
                     drop_near_constant_threshold=args.quasi_costanti)
        t_prep = time.perf_counter() - t0
        s, delta = args.min_support, args.delta
        W0 = (1 - ds.p) * ds.n_pos
        print(f"\n=== {nome}: {ds.n_instances} righe (con outcome), {len(ds.attributes)} attributi"
              f"{f' ({len(ds.dropped_attributes)} quasi costanti tolti)' if ds.dropped_attributes else ''}"
              f", {ds.n_pos} positivi, p={ds.p:.4f}", flush=True)
        print(f"  s={s}, delta={delta}, k={args.k}, gamma={args.gamma}, eta={args.eta}, "
              f"N={'teorico' if args.N is None else args.N}, max_len={max_len}, mode={args.mode}, "
              f"weighting={args.weighting}, ceiling_buffer={args.ceiling_buffer}, "
              f"miner={args.miner}, strategia={args.strategia}"
              f"{f', B={args.B}, L={args.L}, workers={args.workers}' if args.strategia == 'random_subsampling' else ''}"
              f", Delta_min={s * delta * ds.n_instances:.1f}, W0={W0:.1f}  "
              f"(preparazione {t_prep:.1f} s)", flush=True)

        res = adaptive_coverage_discovery(
            ds, s=s, delta=delta, k=args.k, gamma=args.gamma, eta=args.eta,
            fixed_sample_size=args.N, max_rounds=args.max_rounds, mode=args.mode, weighting=args.weighting,
            ceiling_buffer=args.ceiling_buffer, max_add_per_round=args.max_add,
            item_min_count=args.item_min_count, mining_strategy=args.strategia,
            miner=args.miner, max_itemset_len=max_len,
            apriori_max_candidates=args.apriori_budget, n_feature_subsets=args.B,
            subset_attributes=args.L, n_workers=args.workers,
            rng=random.Random(args.seed))
        t_alg = res.total_time_sec
        t_mine = sum(lg.mining_time_sec for lg in res.rounds)

        print(f"  Algoritmo: {t_alg:.1f} s (ricerca nel campione {t_mine:.1f} s, resto "
              f"{t_alg - t_mine:.1f} s), {len(res.rounds)} turni, "
              f"{res.total_candidates_verified} candidati verificati, "
              f"{res.interesting_discovered} interessanti visti, F(R)={res.coverage:.1f}")
        for lg in res.rounds:
            agg = ", ".join(format_itemset(x) for x in lg.added_itemsets) or "-"
            print(f"    turno {lg.round_idx:2d}: W={lg.total_weight:8.1f} q={lg.q_r:.4f} "
                  f"N={lg.sample_size:6d} m={lg.min_count:5d} attivi={lg.active_attrs:3d}/"
                  f"{lg.active_items:4d} minati={lg.candidates_mined:8d} "
                  f"nuovi={lg.new_candidates_verified:8d} ({lg.mining_time_sec:6.1f} s) "
                  f"+{lg.marginal_gain:7.1f} F={lg.cumulative_coverage:8.1f}  {agg}", flush=True)
        stampa_riassunto("Riassunto dell'algoritmo", res.summary)

        riga = {"dataset": nome, "righe": ds.n_instances, "attributi": len(ds.attributes),
                "p": ds.p, "s": s, "delta": delta, "k": args.k, "max_rounds": args.max_rounds, "gamma": args.gamma,
                "eta": args.eta, "N": args.N or "teorico", "max_len": max_len,
                "mode": args.mode, "weighting": args.weighting,
                "ceiling_buffer": args.ceiling_buffer, "max_add": args.max_add,
                "miner": args.miner, "strategia": args.strategia, "B": args.B, "L": args.L,
                "workers": args.workers, "seed": args.seed,
                "tempo_alg_s": t_alg, "tempo_ricerca_campione_s": t_mine,
                "turni": len(res.rounds), "verificati": res.total_candidates_verified,
                "interessanti_visti": res.interesting_discovered,
                "F_alg": res.coverage, "W0": W0}

        if args.greedy:
            items, t_dx = interessanti_divexplorer(df, attrs, outcome, s, delta)
            t0 = time.perf_counter()
            stats = [ds.verify_itemset(i) for i in items]
            sel_all, F_all = greedy_veloce(stats, ds.n_pos, args.k)
            corti = [st for st in stats if max_len is None or len(st.items) <= max_len]
            sel_len, F_len = greedy_veloce(corti, ds.n_pos, args.k)
            t_gr = time.perf_counter() - t0
            print(f"  Riferimento: DivExplorer {t_dx:.1f} s, {len(items)} interessanti "
                  f"({len(corti)} con lunghezza <= {max_len}), greedy {t_gr:.1f} s")
            print(f"    F greedy (tutti)          = {F_all:.1f}   -> algoritmo al "
                  f"{100 * res.coverage / max(F_all, 1e-12):.1f}%")
            print(f"    F greedy (lunghezza <= {max_len}) = {F_len:.1f}   -> algoritmo al "
                  f"{100 * res.coverage / max(F_len, 1e-12):.1f}%")
            stampa_riassunto("Riassunto del greedy (tutti)", sel_all)
            comuni = {st.items for st in res.summary} & {st.items for st in sel_all}
            print(f"    sottogruppi in comune con il greedy: {len(comuni)} su {args.k}")
            riga |= {"tempo_divexplorer_s": t_dx, "interessanti": len(items),
                     "F_greedy": F_all, "F_greedy_maxlen": F_len,
                     "rapporto_%": 100 * res.coverage / max(F_all, 1e-12),
                     "rapporto_maxlen_%": 100 * res.coverage / max(F_len, 1e-12),
                     "in_comune": len(comuni)}
        righe.append(riga)

    out_dir = os.path.join(HERE, "results", "copertura")
    os.makedirs(out_dir, exist_ok=True)
    tag = (f"k{args.k}_d{args.delta}_s{args.min_support}_L{max_len}_{args.mode}_"
           f"{args.weighting}_{args.miner}_{args.strategia}_seed{args.seed}")
    if args.gamma != 0.5:
        tag += f"_g{args.gamma}"
    if args.eta != 0.05:
        tag += f"_eta{args.eta}"
    if args.N is not None:
        tag += f"_N{args.N}"
    if args.max_rounds is not None:
        tag += f"_R{args.max_rounds}"
    if args.ceiling_buffer is not None:
        tag += f"_c{args.ceiling_buffer}"
    if args.max_add != 1:
        tag += f"_b{args.max_add}"
    if args.strategia == "random_subsampling":
        tag += f"_B{args.B}_Lat{args.L}"
    if args.item_min_count is not None:
        tag += f"_mitem{args.item_min_count}"
    if args.quasi_costanti is not None:
        tag += f"_qc{args.quasi_costanti}"
    if args.greedy:
        tag += "_greedy"
    out = os.path.join(out_dir, f"copertura_{'_'.join(args.datasets)}_{tag}.csv")
    pd.DataFrame(righe).to_csv(out, index=False)
    print(f"\nSalvato: {out}")


if __name__ == "__main__":
    main()
