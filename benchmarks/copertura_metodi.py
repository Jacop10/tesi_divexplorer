"""Copertura con k sottogruppi per i metodi gia' lanciati (DivExplorer, random rows,
beam search, MCTS), per confrontarli con il riassunto del prof. De Alfaro.

Non rilancia nessun metodo: legge i sottogruppi importanti salvati da
compare_isolated.py (run_large.py / run_medium.py) in results/<gruppo>/sottogruppi/.

Per un dataset:
  1. legge i file .pkl di quel dataset (se ce ne sono piu' di uno, per ogni metodo
     prende quello piu' recente, oppure solo il file indicato con --file);
  2. prepara il dataset come adaptive_coverage.py (righe con outcome, attributi
     stringhe) e ricalcola i valori esatti di ogni sottogruppo con la classe Dataset
     del prof.;
  3. tiene i sottogruppi interessanti per la copertura: supporto >= s e divergenza
     >= delta (solo divergenza positiva, come nel metodo del prof.);
  4. sceglie k sottogruppi con il greedy (lo stesso di adaptive_coverage.py) e ne
     calcola la copertura F;
  5. riferimento: il greedy su TUTTI i sottogruppi interessanti di DivExplorer (come
     adaptive_coverage.py --greedy). Con --senza-riferimento non si lancia DivExplorer
     e le percentuali sono rispetto al metodo migliore.

Nota: nei dataset con FPR i metodi hanno calcolato il supporto su tutte le righe; qui
supporto e copertura si calcolano solo sulle righe con outcome, come nel metodo del
prof.

Esempi:
  python benchmarks/copertura_metodi.py --dataset nyc_30
  python benchmarks/copertura_metodi.py --dataset nyc_50 --senza-riferimento
  python benchmarks/copertura_metodi.py --dataset hmda30 --k 10 --delta 0.03

I risultati si salvano in benchmarks/results/copertura/.
"""
import argparse
import glob
import os
import pickle
import sys
import time

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, HERE)

from adaptive_coverage import (greedy_veloce, interessanti_divexplorer,  # noqa: E402
                               prepara, stampa_riassunto)
from divexplorer.approximate_algorithms.adaptive_divergence import Dataset  # noqa: E402


def leggi_pkl(nome, file=None):
    """Sottogruppi importanti di ogni metodo: {metodo: (insiemi di item, tempo, file)}."""
    if file:
        files = [file]
    else:
        files = glob.glob(os.path.join(HERE, "results", "*", "sottogruppi", f"{nome}__*.pkl"))
        files.sort(key=os.path.getmtime)          # dal piu' vecchio al piu' recente
    if not files:
        raise SystemExit(f"nessun file .pkl per {nome} in results/*/sottogruppi/: lanciare "
                         "prima run_large.py (o run_medium.py) su questo dataset")
    metodi = {}
    for f in files:                               # i piu' recenti sovrascrivono
        with open(f, "rb") as fh:
            saved = pickle.load(fh)
        for m, o in saved["metodi"].items():
            metodi[m] = (list(o["div"]), o["tempo"], os.path.basename(f))
    return metodi


def a_coppie(itemset):
    """{'attr=valore', ...} -> frozenset di (attr, valore), il formato del prof."""
    return frozenset(tuple(it.split("=", 1)) for it in itemset)


def main():
    from datasets_large import LOADERS
    from datasets_medium import LOADERS as MEDIUM
    from datasets_small import LOADERS as SMALL
    LOADERS = {**SMALL, **MEDIUM, **LOADERS}

    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True, choices=list(LOADERS))
    p.add_argument("--min-support", type=float, default=0.05, help="s")
    p.add_argument("--delta", type=float, default=0.03, help="divergenza minima")
    p.add_argument("--k", type=int, default=10, help="sottogruppi nel riassunto")
    p.add_argument("--file", default=None, help="usare solo questo file .pkl")
    p.add_argument("--senza-riferimento", action="store_true",
                   help="non lanciare DivExplorer (percentuali rispetto al metodo migliore)")
    args = p.parse_args()
    s, delta, k = args.min_support, args.delta, args.k

    df, attrs, outcome, kind, nome = LOADERS[args.dataset]()
    metodi = leggi_pkl(nome, args.file)
    df = prepara(df, attrs, outcome, kind)
    ds = Dataset(df, outcome_col=outcome)
    print(f"\n=== {nome}: {ds.n_instances} righe (con outcome), {len(ds.attributes)} attributi, "
          f"p={ds.p:.4f}, s={s}, delta={delta}, k={k}", flush=True)

    risultati = {}
    for m, (items, tempo, f) in metodi.items():
        t0 = time.perf_counter()
        stats = [ds.verify_itemset(a_coppie(i)) for i in items]
        inter = [st for st in stats if ds.is_interesting(st, s=s, delta=delta)]
        scelti, F = greedy_veloce(inter, ds.n_pos, k)
        risultati[m] = {"importanti": len(items), "interessanti": len(inter),
                        "F": F, "scelti": scelti, "tempo_metodo_s": tempo,
                        "tempo_copertura_s": time.perf_counter() - t0, "file": f}

    F_rif = None
    if not args.senza_riferimento:
        items, t_dx = interessanti_divexplorer(df, attrs, outcome, s, delta)
        stats = [ds.verify_itemset(i) for i in items]
        scelti, F_rif = greedy_veloce(stats, ds.n_pos, k)
        print(f"Riferimento: DivExplorer {t_dx:.1f} s, {len(items)} sottogruppi interessanti, "
              f"F greedy = {F_rif:.1f}")
        stampa_riassunto("Riassunto del riferimento", scelti)
    base = F_rif if F_rif else max((r["F"] for r in risultati.values()), default=0.0)
    nome_base = "del riferimento" if F_rif else "del metodo migliore"

    print(f"\nCopertura con k = {k} (percentuale {nome_base}):")
    print(f"  {'metodo':14s} {'importanti':>10s} {'interess.':>9s} {'F':>9s} {'%':>6s} "
          f"{'tempo metodo':>12s}  file")
    righe = []
    for m, r in risultati.items():
        perc = 100 * r["F"] / base if base > 0 else float("nan")
        print(f"  {m:14s} {r['importanti']:10d} {r['interessanti']:9d} {r['F']:9.1f} "
              f"{perc:6.1f} {r['tempo_metodo_s']:10.1f} s  {r['file']}")
        righe.append({"dataset": nome, "metodo": m, "s": s, "delta": delta, "k": k,
                      "importanti": r["importanti"], "interessanti": r["interessanti"],
                      "F": r["F"], "F_riferimento": F_rif, "percentuale": perc,
                      "tempo_metodo_s": r["tempo_metodo_s"], "file": r["file"]})
    for m, r in risultati.items():
        stampa_riassunto(f"Riassunto da {m}", r["scelti"])

    out_dir = os.path.join(HERE, "results", "copertura")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, f"metodi_{args.dataset}_k{k}_d{delta}_s{s}"
                                f"{'_senzarif' if args.senza_riferimento else ''}.csv")
    pd.DataFrame(righe).to_csv(out, index=False)
    print(f"\nSalvato: {out}")
    print("Per il metodo del prof.: python benchmarks/adaptive_coverage.py --datasets "
          f"{args.dataset} (stessi s, delta, k)")


if __name__ == "__main__":
    main()
