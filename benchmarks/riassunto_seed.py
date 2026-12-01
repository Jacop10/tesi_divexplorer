"""Stabilita' rispetto al seed: riassume le prove ripetute con seed diversi.

Le prove con --seed N salvano i risultati in file con "_seedN" nel nome (il seed 0,
quello di default, non compare nel nome). Questo script legge i CSV di
results/<gruppo>/, mette insieme i file che sono uguali a parte il seed e, per ogni
dataset e algoritmo, calcola su tutti i seed:
  - recall: media, minimo, massimo, deviazione standard;
  - tempo: media, minimo, massimo;
  - numero di seed trovati.
Si considerano solo i gruppi con almeno 2 seed. I file *_match.csv sono ignorati.

Uso (dalla cartella principale del repository):
  python3 benchmarks/riassunto_seed.py              # results/large
  python3 benchmarks/riassunto_seed.py --gruppo medium
Salva results/<gruppo>/riassunto_seed.csv.
"""
import argparse
import glob
import os
import re

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
SEED = re.compile(r"_seed(\d+)")
MS = re.compile(r"_ms([0-9.]+)_")
EPS = re.compile(r"_eps-([a-z0-9.]+)_")


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gruppo", default="large")
    args = p.parse_args()
    base = os.path.join(HERE, "results", args.gruppo)

    groups = {}
    for f in sorted(glob.glob(os.path.join(base, "*.csv"))):
        name = os.path.basename(f)
        if name.endswith("_match.csv") or name.startswith("riassunto_seed"):
            continue
        m = SEED.search(name)
        seed = int(m.group(1)) if m else 0
        key = SEED.sub("", name)
        groups.setdefault(key, []).append((seed, f))

    rows = []
    for key, files in sorted(groups.items()):
        if len({s for s, _ in files}) < 2:
            continue
        parts = []
        for seed, f in files:
            t = pd.read_csv(f)
            t["seed"] = seed
            parts.append(t)
        t = pd.concat(parts)
        if "riferimento" not in t.columns:          # run_small / run_medium: sempre DivExplorer
            t["riferimento"] = "DivExplorer"
        t = t[t["recall_%"].notna() & (t["algoritmo"] != "DivExplorer")]
        ms, eps = MS.search(key), EPS.search(key)
        for (ds, alg, ref), g in t.groupby(["dataset", "algoritmo", "riferimento"], sort=False):
            rows.append({"prova": key[:-4], "dataset": ds,
                         "supporto": ms.group(1) if ms else "",
                         "eps": eps.group(1) if eps else "",
                         "algoritmo": alg, "riferimento": ref, "seed": len(g),
                         "recall_media": g["recall_%"].mean(),
                         "recall_min": g["recall_%"].min(),
                         "recall_max": g["recall_%"].max(),
                         "recall_dev_std": g["recall_%"].std(ddof=0),
                         "tempo_medio_s": g["tempo_s"].mean(),
                         "tempo_min_s": g["tempo_s"].min(),
                         "tempo_max_s": g["tempo_s"].max()})
    if not rows:
        raise SystemExit("Nessuna prova con almeno 2 seed in " + base)
    out = pd.DataFrame(rows)
    pd.set_option("display.width", 250)
    print(out.drop(columns="prova").round(2).to_string(index=False))
    path = os.path.join(base, "riassunto_seed.csv")
    out.to_csv(path, index=False)
    print(f"\nSalvato in {path}")


if __name__ == "__main__":
    main()
