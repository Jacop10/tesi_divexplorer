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

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))          # cartella principale del repository
sys.path.insert(0, HERE)

import divexplorer.approximate_algorithms.adaptive_divergence as ad  # noqa: E402
from divexplorer.approximate_algorithms.adaptive_divergence import (  # noqa: E402
    Dataset, adaptive_coverage_discovery, format_itemset)


# ---------------------------------------------------------------------------
# Scelta del migliore veloce (stesso risultato del codice del prof.)
# ---------------------------------------------------------------------------
# Nel codice del prof. la scelta del migliore a ogni turno chiama marginal_gain per
# ogni sottogruppo interessante visto, e marginal_gain scorre le righe positive una
# per una. Con molti positivi (HMDA: 93.449) e molti sottogruppi e' lentissimo.
#
# Trucco: v(x) assume pochi valori diversi (0 e gli ex dei sottogruppi scelti), quindi
# le righe positive si dividono in "livelli" (bitmask delle righe con lo stesso v) e
#     guadagno(T) = somma sui livelli di |T+ AND livello| * max(0, ex(T) - valore)
# Si sostituiscono marginal_gain e apply_itemset_to_coverage del modulo del prof.
# (il suo file non cambia): la nuova apply fa tutto quello che faceva la vecchia
# (aggiorna v e w riga per riga, quindi i pesi del campionamento sono identici) e in
# piu' aggiorna i livelli.

_marginal_gain_originale = ad.marginal_gain
_apply_originale = ad.apply_itemset_to_coverage
_LIVELLI = {}                      # id(v) -> (v, [(valore, bitmask), ...])


def _livelli(v):
    voce = _LIVELLI.get(id(v))
    if voce is None or voce[0] is not v:
        gruppi = {}
        for i, val in enumerate(v):                 # una volta sola per ogni v
            gruppi[val] = gruppi.get(val, 0) | (1 << i)
        voce = (v, sorted(gruppi.items()))
        _LIVELLI[id(v)] = voce
    return voce[1]


def marginal_gain_veloce(stats, v):
    ex = stats.excess_fraction
    if ex <= 0.0:
        return 0.0
    pm = stats.pos_mask
    g = 0.0
    for val, mask in _livelli(v):
        if ex > val:
            g += (pm & mask).bit_count() * (ex - val)
    return g


def apply_veloce(stats, v, w, one_minus_p):
    livelli = _livelli(v)                           # prima che v cambi
    gain = _apply_originale(stats, v, w, one_minus_p)
    ex, pm = stats.excess_fraction, stats.pos_mask
    nuovi, salita = [], 0
    for val, mask in livelli:
        if ex > val and mask & pm:
            salita |= mask & pm
            mask &= ~pm
        if mask:
            nuovi.append((val, mask))
    if salita:
        nuovi.append((ex, salita))
    _LIVELLI[id(v)] = (v, nuovi)
    return gain


def usa_scelta_veloce(si):
    _LIVELLI.clear()
    ad.marginal_gain = marginal_gain_veloce if si else _marginal_gain_originale
    ad.apply_itemset_to_coverage = apply_veloce if si else _apply_originale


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


def greedy_veloce(stats, n_pos, k):
    """Stesso greedy di greedy_summarize del prof. (guadagno = somma sui positivi del
    sottogruppo di max(0, ex - v(x)), a parita' vince il piu' corto), ma senza
    scorrere le righe una per una.

    Dopo j scelte, v(x) assume al massimo j + 1 valori diversi (0 e gli ex dei
    sottogruppi scelti). Si tengono le righe positive divise in "livelli" (bitmask
    delle righe con lo stesso v); il guadagno di T e' allora
        somma sui livelli di |T+ AND livello| * max(0, ex(T) - valore del livello)
    cioe' poche AND e conteggi di bit. Usa poca memoria anche con centinaia di
    migliaia di positivi (HMDA), al contrario di una versione con array numpy."""
    stats = [st for st in stats if st.excess_fraction > 0]
    livelli = [(0.0, (1 << n_pos) - 1)]          # (valore di v, righe positive)
    chosen, total, used = [], 0.0, set()
    for _ in range(k):
        best, best_g = None, 1e-12
        for j, st in enumerate(stats):
            if j in used:
                continue
            ex, pm = st.excess_fraction, st.pos_mask
            g = 0.0
            for val, mask in livelli:
                if ex > val:
                    g += (pm & mask).bit_count() * (ex - val)
            if g > best_g + 1e-12 or (best is not None and abs(g - best_g) <= 1e-12
                                      and len(st.items) < len(stats[best].items)):
                best, best_g = j, g
        if best is None:
            break
        st = stats[best]
        ex, pm = st.excess_fraction, st.pos_mask
        nuovi, salita = [], 0
        for val, mask in livelli:
            if ex > val and mask & pm:
                salita |= mask & pm
                mask &= ~pm
            if mask:
                nuovi.append((val, mask))
        nuovi.append((ex, salita))
        livelli = nuovi
        used.add(best)
        chosen.append(st)
        total += best_g
    return chosen, total


# ---------------------------------------------------------------------------
# Modo 1: T_min ricavato dai sottogruppi interessanti visti dall'algoritmo
# ---------------------------------------------------------------------------

def registra_interessanti(ds):
    """L'algoritmo del prof. chiama ds.is_interesting per ogni candidato nuovo
    verificato. Qui la si avvolge per tenere una copia dei sottogruppi interessanti
    (l'algoritmo non li restituisce). Il risultato dell'algoritmo non cambia."""
    visti = []
    originale = ds.is_interesting

    def registra(st, s, delta):
        ok = originale(st, s=s, delta=delta)
        if ok:
            visti.append(st.items)
        return ok

    ds.is_interesting = registra
    return visti


def alleggerisci(ds, s, delta):
    """L'algoritmo del prof. conserva, per OGNI candidato verificato, la bitmask delle sue
    righe positive (verified_cache). Con molti positivi (outcome invertito: quasi tutte
    le righe) e milioni di candidati la memoria non basta. La bitmask serve solo per i
    sottogruppi interessanti (scelta del migliore): per gli altri la si azzera. Il
    risultato dell'algoritmo non cambia."""
    import dataclasses
    originale = ds.verify_itemset

    def verifica(itemset):
        st = originale(itemset)
        if st.pos_mask and not (st.support_count >= s * ds.n_instances
                                and st.divergence >= delta):
            st = dataclasses.replace(st, pos_mask=0)
        return st

    ds.verify_itemset = verifica


def tmin_dai_visti(visti, df_orig, attrs, outcome, kind, nome, tau, eps, delta, max_len,
                   inverti=False):
    """Applica ai sottogruppi interessanti visti la stessa regola di T_min degli altri
    metodi (t >= tau e, togliendo un item qualsiasi, la divergenza cambia di piu' di
    eps), con l'Evaluator usato da random rows, beam e MCTS sul dataset completo.
    Poi confronta con il T_min di DivExplorer salvato da run_large.py (se c'e')."""
    import glob
    import pickle
    from divexplorer.approximate_algorithms.common import Evaluator, is_important

    t0 = time.perf_counter()
    ev = Evaluator(df_orig, attrs, outcome, kind)
    trovati = set()
    for items in visti:
        nomi = frozenset(f"{a}={v}" for a, v in items)
        try:
            ids = frozenset(ev.item_id[x] for x in nomi)
        except KeyError:                    # valore "Missing": non e' un item per gli altri
            continue
        if is_important(ev, ids, tau, eps):
            trovati.add(nomi)
    t_tmin = time.perf_counter() - t0
    print(f"  T_min dai sottogruppi visti: {len(visti)} interessanti visti -> {len(trovati)} "
          f"importanti (tau={tau}, eps={eps}), {t_tmin:.1f} s")
    out = {"tmin_visti": len(visti), "tmin_trovati": len(trovati), "tempo_tmin_s": t_tmin}

    files = glob.glob(os.path.join(HERE, "results", "*", "sottogruppi", f"{nome}__*.pkl"))
    dx = None
    for f in sorted(files, key=os.path.getmtime):
        with open(f, "rb") as fh:
            saved = pickle.load(fh)
        m = saved["metodi"].get("DivExplorer")
        if m is not None and abs(saved["eps"] - eps) < 1e-12 and abs(saved["tau"] - tau) < 1e-12:
            dx, f_dx = m["div"], os.path.basename(f)
    if dx is None:
        print("    (nessun T_min di DivExplorer salvato con lo stesso tau ed eps: "
              "niente confronto)")
        return out, trovati, None
    T = set(dx)
    # direzione cercata: div >= delta (outcome normale) oppure div <= -delta (invertito);
    # t e regola eps non cambiano invertendo l'outcome, quindi T_min e' lo stesso
    T_pos = {i for i, d in dx.items() if (-d if inverti else d) >= delta}
    T_pos_len = {i for i in T_pos if max_len is None or len(i) <= max_len}
    falsi = trovati - T
    print(f"    confronto con T_min di DivExplorer ({f_dx}): {len(T)} sottogruppi, "
          f"{len(T_pos)} con divergenza {'<= -' if inverti else '>= '}{delta}, {len(T_pos_len)} di questi con "
          f"lunghezza <= {max_len}")
    seg = "<= -" if inverti else ">= "
    for nome_r, rif in [("T_min intero", T), (f"T_min con div {seg}{delta}", T_pos),
                        (f"T_min con div {seg}{delta} e lunghezza <= {max_len}", T_pos_len)]:
        r = 100 * len(trovati & rif) / len(rif) if rif else float("nan")
        print(f"    recall su {nome_r:45s}: {len(trovati & rif):6d} / {len(rif):6d} = {r:5.1f}%")
    print(f"    trovati che non sono in T_min di DivExplorer: {len(falsi)}")
    out |= {"tmin_dx": len(T), "tmin_dx_pos": len(T_pos), "tmin_dx_pos_len": len(T_pos_len),
            "recall_tmin_%": 100 * len(trovati & T) / max(len(T), 1),
            "recall_tmin_pos_%": 100 * len(trovati & T_pos) / max(len(T_pos), 1),
            "recall_tmin_pos_len_%": 100 * len(trovati & T_pos_len) / max(len(T_pos_len), 1),
            "tmin_falsi": len(falsi)}
    return out, trovati, dx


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
    p.add_argument("--delta-min", type=float, default=None,
                   help="guadagno minimo per turno Delta_min (default s * delta * |D|)")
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
    p.add_argument("--tmin", action="store_true",
                   help="ricavare T_min dai sottogruppi interessanti visti dall'algoritmo "
                        "(t >= tau e regola eps) e confrontarlo con quello di DivExplorer "
                        "salvato da run_large.py, se c'e'")
    p.add_argument("--inverti", action="store_true",
                   help="outcome invertito (0 <-> 1): cerca i sottogruppi con tasso PIU' BASSO "
                        "della media (divergenza negativa nell'outcome originale)")
    p.add_argument("--entrambe", action="store_true",
                   help="lancia prima l'outcome normale e poi quello invertito; con --tmin "
                        "stampa anche la recall dell'unione delle due direzioni")
    p.add_argument("--tau", type=float, default=2.0, help="per --tmin")
    p.add_argument("--eps", type=float, default=None,
                   help="per --tmin (default 0.05 per outcome booleani; NYC usa 0.01)")
    p.add_argument("--scelta-originale", action="store_true",
                   help="scelta del migliore con il codice del prof. (lenta); default: "
                        "versione veloce con lo stesso risultato")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    max_len = args.max_len or None

    direzioni = [False, True] if args.entrambe else [args.inverti]
    righe = []
    for name in args.datasets:
        df_orig, attrs, outcome, kind, nome = LOADERS[name]()
        trovati_tutti, dx = set(), None
        for inv in direzioni:
            df = prepara(df_orig, attrs, outcome, kind)
            if inv:
                df[outcome] = 1 - df[outcome]
            t0 = time.perf_counter()
            ds = Dataset(df, outcome_col=outcome,
                         drop_near_constant_threshold=args.quasi_costanti)
            t_prep = time.perf_counter() - t0
            s, delta = args.min_support, args.delta
            W0 = (1 - ds.p) * ds.n_pos
            print(f"\n=== {nome}{' (OUTCOME INVERTITO)' if inv else ''}: {ds.n_instances} righe (con outcome), {len(ds.attributes)} attributi"
                  f"{f' ({len(ds.dropped_attributes)} quasi costanti tolti)' if ds.dropped_attributes else ''}"
                  f", {ds.n_pos} positivi, p={ds.p:.4f}", flush=True)
            print(f"  s={s}, delta={delta}, k={args.k}, gamma={args.gamma}, eta={args.eta}, "
                  f"N={'teorico' if args.N is None else args.N}, max_len={max_len}, mode={args.mode}, "
                  f"weighting={args.weighting}, ceiling_buffer={args.ceiling_buffer}, "
                  f"miner={args.miner}, strategia={args.strategia}"
                  f"{f', B={args.B}, L={args.L}, workers={args.workers}' if args.strategia == 'random_subsampling' else ''}"
                  f", scelta={'originale' if args.scelta_originale else 'veloce'}"
                  f", Delta_min={args.delta_min if args.delta_min is not None else s * delta * ds.n_instances:.1f}, W0={W0:.1f}  "
                  f"(preparazione {t_prep:.1f} s)", flush=True)

            usa_scelta_veloce(not args.scelta_originale)
            visti = registra_interessanti(ds)
            alleggerisci(ds, s, delta)
            res = adaptive_coverage_discovery(
                ds, s=s, delta=delta, k=args.k, delta_min=args.delta_min, gamma=args.gamma, eta=args.eta,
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

            riga = {"dataset": nome, "direzione": "-" if inv else "+", "righe": ds.n_instances, "attributi": len(ds.attributes),
                    "p": ds.p, "s": s, "delta": delta, "k": args.k, "delta_min": args.delta_min, "max_rounds": args.max_rounds, "gamma": args.gamma,
                    "eta": args.eta, "N": args.N or "teorico", "max_len": max_len,
                    "mode": args.mode, "weighting": args.weighting,
                    "ceiling_buffer": args.ceiling_buffer, "max_add": args.max_add,
                    "miner": args.miner, "strategia": args.strategia, "B": args.B, "L": args.L,
                    "workers": args.workers, "seed": args.seed,
                    "scelta": "originale" if args.scelta_originale else "veloce",
                    "tempo_alg_s": t_alg, "tempo_ricerca_campione_s": t_mine,
                    "turni": len(res.rounds), "verificati": res.total_candidates_verified,
                    "interessanti_visti": res.interesting_discovered,
                    "F_alg": res.coverage, "W0": W0}

            if args.tmin:
                eps = args.eps if args.eps is not None else 0.05
                out_t, trovati, dx = tmin_dai_visti(visti, df_orig, attrs, outcome, kind, nome,
                                                    args.tau, eps, delta, max_len, inv)
                riga |= out_t
                trovati_tutti |= trovati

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
        if args.tmin and len(direzioni) == 2 and dx is not None:
            T = set(dx)
            T_d = {i for i, d in dx.items() if abs(d) >= args.delta}
            T_dl = {i for i in T_d if max_len is None or len(i) <= max_len}
            print(f"\n  Unione delle due direzioni: {len(trovati_tutti)} importanti trovati")
            for nome_r, rif in [("T_min intero", T),
                                (f"T_min con |div| >= {args.delta}", T_d),
                                (f"T_min con |div| >= {args.delta} e lunghezza <= {max_len}", T_dl)]:
                r = 100 * len(trovati_tutti & rif) / len(rif) if rif else float("nan")
                print(f"    recall su {nome_r:47s}: {len(trovati_tutti & rif):6d} / "
                      f"{len(rif):6d} = {r:5.1f}%")
            righe.append({"dataset": nome, "direzione": "unione",
                          "tmin_trovati": len(trovati_tutti),
                          "recall_tmin_%": 100 * len(trovati_tutti & T) / max(len(T), 1),
                          "recall_tmin_absdelta_%": 100 * len(trovati_tutti & T_d) / max(len(T_d), 1),
                          "recall_tmin_absdelta_len_%": 100 * len(trovati_tutti & T_dl) / max(len(T_dl), 1)})

    out_dir = os.path.join(HERE, "results", "copertura")
    os.makedirs(out_dir, exist_ok=True)
    tag = (f"k{args.k}_d{args.delta}_s{args.min_support}_L{max_len}_{args.mode}_"
           f"{args.weighting}_{args.miner}_{args.strategia}_seed{args.seed}")
    if args.delta_min is not None:
        tag += f"_dmin{args.delta_min:g}"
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
    if args.scelta_originale:
        tag += "_sceltaorig"
    if args.tmin:
        tag += f"_tmin_eps{args.eps if args.eps is not None else 0.05:g}"
    if args.entrambe:
        tag += "_entrambe"
    elif args.inverti:
        tag += "_inv"
    if args.greedy:
        tag += "_greedy"
    out = os.path.join(out_dir, f"copertura_{'_'.join(args.datasets)}_{tag}.csv")
    pd.DataFrame(righe).to_csv(out, index=False)
    print(f"\nSalvato: {out}")


if __name__ == "__main__":
    main()
