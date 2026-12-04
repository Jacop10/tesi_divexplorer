"""Step 5: con quale probabilita' random rows (V0) trova ogni sottogruppo importante.

Un campione di random rows trova il sottogruppo S (con l condizioni) se:
  1. la riga scelta r contiene S (ha tutti gli item di S);
  2. tra gli m attributi scelti a caso ci sono tutti gli l attributi di S.
Allora nel campione ci sono anche tutti i sottoinsiemi di S, quindi S viene
riconosciuto come importante (t e ridondanza sono calcolati in modo esatto).

Probabilita' di trovare S con UN campione:
  p(S) = 1/2 * sum_{r in S} w+(r)/W+ * h(a_r, l)  +  1/2 * sum_{r in S} w-(r)/W- * h(a_r, l)
dove
  - w+, w- sono i pesi delle righe nelle due direzioni (booleano: 1 se outcome = 1 /
    se outcome = 0; numerico: y - min / max - y), W+ e W- le loro somme;
  - a_r = attributi con un valore nella riga r, m_r = min(m, a_r);
  - h(a, l) = m_r/a * (m_r-1)/(a-1) * ... * (m_r-l+1)/(a-l+1)  (0 se l > m_r)
    = probabilita' che gli m_r attributi scelti contengano gli l attributi di S.
I campioni sono indipendenti, quindi dopo k campioni:
  P(S trovato) = 1 - (1 - p(S))^k.
k non e' fisso (pazienza K): si usa il numero vero di campioni di ogni seed.

Lo script:
  - prende T_min di DivExplorer dalla cache (benchmarks/data_cache/divexplorer/,
    la stessa di --riusa-divexplorer); se non c'e', lancia DivExplorer e la salva;
  - calcola p(S) per ogni sottogruppo di T_min;
  - lancia random rows (V0) con i seed scelti e segna chi trova e quanti campioni usa;
  - confronta la recall prevista dalla formula con quella vera, per numero di
    condizioni e per fasce di probabilita' prevista (calibrazione);
  - stima quanti campioni servono per trovare il piu' difficile / tutti con
    probabilita' 95%.
Risultati in benchmarks/results/<gruppo>/probabilita/.

Esempi (dalla cartella principale del repository):
  python3 benchmarks/probabilita.py --datasets acs25
  python3 benchmarks/probabilita.py --datasets airbnb --min-support 0.02 --eps 0.05
  python3 benchmarks/probabilita.py --gruppo small --datasets synthetic --seeds 0 1
"""
import argparse
import importlib
import math
import os
import pickle
import sys
import time

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

from divexplorer.approximate_algorithms.common import Evaluator      # noqa: E402
from divexplorer.approximate_algorithms.random_rows import random_rows  # noqa: E402

FASCE = [0, 0.5, 0.9, 0.99, 0.999, 1.0000001]
NOMI_FASCE = ["< 50%", "50-90%", "90-99%", "99-99,9%", "> 99,9%"]


def pesi_righe(ev):
    """Pesi delle righe nelle due direzioni, come in random_rows (V0)."""
    y = ev.y
    if ev.kind == "bool":
        w = {+1: (y == 1).astype(float), -1: (y == 0).astype(float)}
    else:
        w = {+1: y - y.min(), -1: y.max() - y}
    return {d: v / v.sum() for d, v in w.items()}


def tabella_h(A, m, lmax):
    """h[a, l] = probabilita' che gli min(m, a) attributi scelti tra a contengano
    l attributi fissati."""
    h = np.zeros((A + 1, lmax + 1))
    for a in range(A + 1):
        mm = min(m, a)
        h[a, 0] = 1.0
        for l in range(1, lmax + 1):
            h[a, l] = h[a, l - 1] * (mm - l + 1) / (a - l + 1) if l <= mm else 0.0
    return h


def probabilita_campione(ev, T, m):
    """p(S) per ogni sottogruppo S di T (insiemi di nomi 'attributo=valore')."""
    w = pesi_righe(ev)
    peso_riga = 0.5 * (w[+1] + w[-1])          # probabilita' di scegliere la riga r
    a_r = (ev.row_items >= 0).sum(axis=1)       # attributi con un valore nella riga
    lmax = max(len(S) for S in T)
    h = tabella_h(len(ev.attributes), m, lmax)
    p = {}
    for S in T:
        ids = sorted((ev.item_id[i] for i in S), key=lambda i: len(ev.item_rows[i]))
        rows = ev.item_rows[ids[0]]
        for i in ids[1:]:
            rows = rows[ev.masks[i][rows]]
        p[S] = float((peso_riga[rows] * h[a_r[rows], len(S)]).sum())
    return p


def campioni_per_tutti(p, prob=0.95):
    """k minimo tale che P(trovati TUTTI) = prod_S (1 - (1 - p_S)^k) >= prob."""
    pv = np.array([x for x in p if x > 0])
    if len(pv) < len(p):
        return float("inf")
    def ok(k):
        return np.sum(np.log1p(-np.exp(k * np.log1p(-pv)))) >= math.log(prob)
    lo, hi = 1, 1
    while not ok(hi):
        hi *= 2
    while lo < hi:
        mid = (lo + hi) // 2
        lo, hi = (lo, mid) if ok(mid) else (mid + 1, hi)
    return lo


def riferimento(name, df, attrs, outcome, kind, args, eps):
    """T_min di DivExplorer: dalla cache, oppure lanciandolo (e salvandolo)."""
    d = os.path.join(HERE, "data_cache", "divexplorer")
    os.makedirs(d, exist_ok=True)
    cache = os.path.join(d, f"{name}_ms{args.min_support}_tau{args.tau}_eps{eps:.6g}.pkl")
    if os.path.exists(cache):
        print(f"(DivExplorer dalla cache: {os.path.basename(cache)})", flush=True)
        with open(cache, "rb") as f:
            return pickle.load(f)["div"]
    from compare_isolated import run_isolated
    print("(DivExplorer non e' in cache: lo lancio)", flush=True)
    out = run_isolated("DivExplorer", df, attrs, outcome, kind,
                       {"min_support": args.min_support, "tau": args.tau, "eps": eps},
                       args.timeout)
    if "errore" in out:
        raise SystemExit(f"DivExplorer non ha finito ({out['errore']}): serve T_min esatto.")
    with open(cache, "wb") as f:
        pickle.dump(out, f)
    return out["div"]


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gruppo", default="large", choices=["small", "medium", "large"])
    ap.add_argument("--datasets", nargs="+", required=True)
    ap.add_argument("--min-support", type=float, default=0.05)
    ap.add_argument("--tau", type=float, default=2.0)
    ap.add_argument("--eps", type=float, default=None,
                    help="default 0.05 booleani, 0.01*std numerici (come compare.py)")
    ap.add_argument("--m", type=int, default=10)
    ap.add_argument("--K", type=int, default=2000)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--timeout", type=float, default=3600,
                    help="secondi massimi per DivExplorer, se non e' in cache")
    args = ap.parse_args()
    loaders = importlib.import_module(f"datasets_{args.gruppo}").LOADERS
    out_dir = os.path.join(HERE, "results", args.gruppo, "probabilita")
    os.makedirs(out_dir, exist_ok=True)

    for ds in args.datasets:
        df, attrs, outcome, kind, name = loaders[ds]()
        eps = args.eps if args.eps is not None else (
            0.05 if kind == "bool" else 0.01 * float(df[outcome].std()))
        print(f"\n=== {name}: {len(df)} righe, {len(attrs)} attributi, "
              f"min_support={args.min_support}, tau={args.tau}, eps={eps:.4g}, "
              f"m={args.m}, K={args.K}", flush=True)
        ref_div = riferimento(name, df, attrs, outcome, kind, args, eps)
        T = list(ref_div)
        ev = Evaluator(df, attrs, outcome, kind)
        ignoti = {i for S in T for i in S} - set(ev.item_id)
        if ignoti:
            raise SystemExit(f"La cache di DivExplorer non corrisponde a questo dataset "
                             f"(item sconosciuti, es. {sorted(ignoti)[:3]}): cancella il file "
                             f"in data_cache/divexplorer/ e rilancia.")
        print(f"T_min: {len(T)} sottogruppi importanti", flush=True)

        # 1. probabilita' teorica di ogni sottogruppo con un campione
        t0 = time.perf_counter()
        p = probabilita_campione(ev, T, args.m)
        print(f"p(S) calcolate in {time.perf_counter() - t0:.1f} s", flush=True)

        # 2. random rows con piu' seed: chi trova e quanti campioni usa
        trovato, k = {}, {}
        for s in args.seeds:
            res, _, info = random_rows(df, attrs, outcome, kind, args.min_support, args.tau,
                                       eps, m=args.m, K=args.K, output="important", seed=s)
            trovato[s] = set(res["itemset"]) & set(T)
            k[s] = info["campioni"]
            print(f"  seed {s}: {k[s]} campioni, {len(trovato[s])}/{len(T)} trovati "
                  f"({100 * len(trovato[s]) / len(T):.2f}%), {info['tempo']:.1f} s", flush=True)

        # 3. tabella dei sottogruppi
        sub = pd.DataFrame({
            "itemset": [" AND ".join(sorted(S)) for S in T],
            "condizioni": [len(S) for S in T],
            "divergenza": [ref_div[S] for S in T],
            "p_campione": [p[S] for S in T],
            "campioni_attesi": [1 / p[S] if p[S] > 0 else float("inf") for S in T],
            "P_trovato_prevista": [np.mean([1 - (1 - p[S]) ** k[s] for s in args.seeds])
                                   for S in T],
            "trovato_in_seed": [sum(S in trovato[s] for s in args.seeds) for S in T],
        })
        sub["trovato_frazione"] = sub["trovato_in_seed"] / len(args.seeds)
        sub = sub.sort_values("p_campione").reset_index(drop=True)

        # 4. per numero di condizioni: recall prevista e vera
        lung = sub.groupby("condizioni").agg(
            sottogruppi=("itemset", "size"), p_media=("p_campione", "mean"),
            p_min=("p_campione", "min"),
            recall_prevista_pct=("P_trovato_prevista", "mean"),
            recall_vera_pct=("trovato_frazione", "mean")).reset_index()
        lung[["recall_prevista_pct", "recall_vera_pct"]] *= 100

        # 5. calibrazione: coppie (sottogruppo, seed) divise per probabilita' prevista
        coppie = pd.DataFrame([{"prevista": 1 - (1 - p[S]) ** k[s], "vero": S in trovato[s]}
                               for S in T for s in args.seeds])
        coppie["fascia"] = pd.cut(coppie["prevista"], FASCE, labels=NOMI_FASCE, right=False)
        cal = coppie.groupby("fascia", observed=False).agg(
            coppie=("vero", "size"), prevista_pct=("prevista", "mean"),
            trovati_pct=("vero", "mean")).reset_index()
        cal[["prevista_pct", "trovati_pct"]] *= 100

        # 6. quanti campioni servono
        p_min = sub["p_campione"].min()
        k_medio = float(np.mean(list(k.values())))
        k_tutti = campioni_per_tutti(sub["p_campione"].tolist())
        k_difficile = math.log(20) / p_min if p_min > 0 else float("inf")
        att = sub["P_trovato_prevista"].sum()
        vere = np.mean([len(trovato[s]) for s in args.seeds])

        pd.set_option("display.width", 200)
        print("\nPer numero di condizioni:")
        print(lung.to_string(index=False, float_format=lambda x: f"{x:.4g}"))
        print("\nCalibrazione (coppie sottogruppo-seed per probabilita' prevista):")
        print(cal.to_string(index=False, float_format=lambda x: f"{x:.2f}"))
        print(f"\nRecall prevista {100 * att / len(T):.2f}% "
              f"(attesi {att:.1f} trovati su {len(T)}), "
              f"recall vera media {100 * vere / len(T):.2f}% ({vere:.1f})")
        print(f"Campioni usati (media sui seed): {k_medio:.0f}")
        print(f"p minima: {p_min:.3g} -> per trovare il piu' difficile al 95% servono "
              f"circa {k_difficile:.0f} campioni (ln 20 / p_min)")
        print(f"Per trovare TUTTI i sottogruppi di T_min al 95% servono {k_tutti} campioni")
        persi = sub[sub["trovato_in_seed"] < len(args.seeds)]
        print(f"\nSottogruppi persi in almeno un seed: {len(persi)} "
              f"(posizione per p crescente: le prime righe sono i meno probabili)")
        if len(persi):
            print(persi.head(15)[["condizioni", "divergenza", "p_campione",
                                  "P_trovato_prevista", "trovato_in_seed"]]
                  .to_string(float_format=lambda x: f"{x:.3g}"))

        stem = (f"{name}_ms{args.min_support}_K{args.K}_eps{eps:.6g}_tau{args.tau}_m{args.m}"
                f"_seed{'-'.join(map(str, args.seeds))}")
        sub.to_csv(os.path.join(out_dir, f"{stem}_sottogruppi.csv"), index=False)
        lung.to_csv(os.path.join(out_dir, f"{stem}_per_condizioni.csv"), index=False)
        cal.to_csv(os.path.join(out_dir, f"{stem}_calibrazione.csv"), index=False)
        riass = {"dataset": name, "attributi": len(attrs), "min_support": args.min_support,
                 "eps": eps, "m": args.m, "K": args.K, "T_min": len(T),
                 "campioni_medi": k_medio, "recall_prevista_pct": 100 * att / len(T),
                 "recall_vera_pct": 100 * vere / len(T), "p_min": p_min,
                 "campioni_piu_difficile_95": k_difficile, "campioni_tutti_95": k_tutti}
        pd.DataFrame([riass]).to_csv(os.path.join(out_dir, f"{stem}_riassunto.csv"),
                                     index=False)
        grafico(sub, lung, cal, name, os.path.join(out_dir, f"{stem}.png"))
        print(f"\nSalvato in {out_dir}/{stem}_*", flush=True)


def grafico(sub, lung, cal, name, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
    # p(S) per numero di condizioni, trovati vs persi
    x = sub["condizioni"] + np.random.default_rng(0).uniform(-0.2, 0.2, len(sub))
    tutti = sub["trovato_frazione"] == 1
    ax[0].scatter(x[tutti], sub["p_campione"][tutti], s=6, alpha=0.4, label="trovato sempre")
    ax[0].scatter(x[~tutti], sub["p_campione"][~tutti], s=18, color="red",
                  label="perso in almeno un seed")
    ax[0].set_yscale("log")
    ax[0].set_xlabel("condizioni nel sottogruppo")
    ax[0].set_ylabel("p(S) con un campione")
    ax[0].set_title("Probabilita' di un campione")
    ax[0].legend(fontsize=8)
    # recall prevista vs vera per condizioni
    w = 0.38
    ax[1].bar(lung["condizioni"] - w / 2, lung["recall_prevista_pct"], w, label="prevista")
    ax[1].bar(lung["condizioni"] + w / 2, lung["recall_vera_pct"], w, label="vera")
    for _, r in lung.iterrows():
        ax[1].text(r["condizioni"], 102, f"n={int(r['sottogruppi'])}", ha="center", fontsize=7)
    ax[1].set_ylim(0, 110)
    ax[1].set_xlabel("condizioni nel sottogruppo")
    ax[1].set_ylabel("recall (%)")
    ax[1].set_title("Recall prevista dalla formula e vera")
    ax[1].legend(fontsize=8, loc="lower left")
    # calibrazione
    c = cal[cal["coppie"] > 0]
    ax[2].plot([0, 100], [0, 100], "--", color="grey")
    ax[2].scatter(c["prevista_pct"], c["trovati_pct"], s=30 + 3 * np.sqrt(c["coppie"]))
    righe = [f"{r['fascia']}: prevista {r['prevista_pct']:.1f}%, trovati "
             f"{r['trovati_pct']:.1f}% (n={int(r['coppie'])})" for _, r in c.iterrows()]
    ax[2].text(0.03, 0.97, "\n".join(righe), transform=ax[2].transAxes, fontsize=7,
               va="top", family="monospace")
    ax[2].set_xlabel("probabilita' prevista (%)")
    ax[2].set_ylabel("trovati davvero (%)")
    ax[2].set_title("Calibrazione")
    fig.suptitle(name)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    main()
