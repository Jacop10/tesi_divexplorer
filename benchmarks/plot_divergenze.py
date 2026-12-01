"""Grafici delle divergenze: quali sottogruppi importanti trova ogni metodo.

Legge i file salvati da compare_isolated.py in results/<gruppo>/sottogruppi/
(uno per dataset) e per ognuno disegna una figura con due grafici:

- se il riferimento e' T_min di DivExplorer (DivExplorer e' finito):
  a sinistra, per ogni metodo, la distribuzione della divergenza dei sottogruppi
  di T_min TROVATI (colore) e PERSI (grigio);
  a destra, la recall di ogni metodo per numero di condizioni del sottogruppo
  (1, 2, 3, ...), con il numero di sottogruppi di T_min per ogni lunghezza;
- se il riferimento e' l'unione dei metodi (DivExplorer non finisce):
  a sinistra, la distribuzione della divergenza per gruppo del match
  ("tutti", "solo random", "solo random + beam", ...), come nella tabella del match;
  a destra, quanti sottogruppi di ogni gruppo ci sono per numero di condizioni.

Uso (dalla cartella principale del repository):
  python3 benchmarks/plot_divergenze.py                       # tutti i file di results/large
  python3 benchmarks/plot_divergenze.py --gruppo medium
  python3 benchmarks/plot_divergenze.py --file results/large/sottogruppi/acs_A30__....pkl
Le figure vanno in results/<gruppo>/grafici/, con lo stesso nome del file .pkl.
Requisiti: matplotlib (pip install matplotlib).
"""
import argparse
import glob
import os
import pickle

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import warnings
warnings.filterwarnings("ignore", category=matplotlib.MatplotlibDeprecationWarning)

HERE = os.path.dirname(os.path.abspath(__file__))
METHODS = ["Random rows", "Beam search", "MCTS"]
SHORT = {"Random rows": "random", "Beam search": "beam", "MCTS": "mcts"}
COLORS = {"Random rows": "#B4501F", "Beam search": "#2F6DB4", "MCTS": "#3D9A5B"}


def match_label(I, found, methods):
    key = [m for m in methods if I in found[m]]
    if len(key) == len(methods) and len(methods) > 1:
        return "tutti"
    if not key:
        return "nessuno"
    return "solo " + " + ".join(SHORT[m] for m in key)


def plot_file(path, out_dir):
    with open(path, "rb") as f:
        d = pickle.load(f)
    ref = d["ref_div"]
    T = list(ref)
    exact = d["riferimento"] == "DivExplorer"
    methods = [m for m in METHODS if m in d["metodi"]]
    found = {m: set(d["metodi"][m]["div"]) & set(ref) for m in methods}
    divs = np.array([ref[I] for I in T])
    lens = np.array([len(I) for I in T])
    bins = np.linspace(divs.min(), divs.max(), 31) if len(T) else 10
    max_len = int(lens.max()) if len(T) else 1

    if exact:
        fig, axes = plt.subplots(len(methods), 2, figsize=(12, 3.2 * len(methods)),
                                 squeeze=False)
        for k, m in enumerate(methods):
            hit = np.array([I in found[m] for I in T])
            ax = axes[k, 0]
            ax.hist(divs[hit], bins=bins, color=COLORS[m], alpha=0.85,
                    label=f"trovati ({hit.sum()})")
            ax.hist(divs[~hit], bins=bins, color="#8A94A6", alpha=0.85,
                    label=f"persi ({(~hit).sum()})")
            ax.set_title(f"{m}: divergenza dei sottogruppi di T_min")
            ax.set_xlabel("divergenza")
            ax.set_ylabel("sottogruppi")
            ax.legend()
            ax = axes[k, 1]
            ls = np.arange(1, max_len + 1)
            rec = [100 * hit[lens == l].mean() if (lens == l).any() else np.nan for l in ls]
            ax.bar(ls, rec, color=COLORS[m])
            for l, r in zip(ls, rec):
                n = int((lens == l).sum())
                if n:
                    ax.text(l, (0 if np.isnan(r) else r) + 2, f"n={n}", ha="center",
                            fontsize=8)
            ax.set_ylim(0, 112)
            ax.set_xticks(ls)
            ax.set_title(f"{m}: recall per numero di condizioni")
            ax.set_xlabel("condizioni nel sottogruppo")
            ax.set_ylabel("recall (%)")
    else:
        labels = [match_label(I, found, methods) for I in T]
        groups = sorted(set(labels), key=lambda g: (g != "tutti", -labels.count(g)))
        fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
        data = [divs[[l == g for l in labels]] for g in groups]
        axes[0].boxplot(data, vert=False)   # etichette a parte: compatibile con ogni matplotlib
        axes[0].set_yticks(range(1, len(groups) + 1))
        axes[0].set_yticklabels([f"{g} ({len(x)})" for g, x in zip(groups, data)])
        axes[0].set_title("Divergenza per gruppo del match (riferimento: unione)")
        axes[0].set_xlabel("divergenza")
        ls = np.arange(1, max_len + 1)
        bottom = np.zeros(len(ls))
        for g in groups:
            cnt = np.array([sum(1 for I, lab in zip(T, labels) if lab == g and len(I) == l)
                            for l in ls])
            axes[1].bar(ls, cnt, bottom=bottom, label=g)
            bottom += cnt
        axes[1].set_xticks(ls)
        axes[1].set_title("Sottogruppi per numero di condizioni")
        axes[1].set_xlabel("condizioni nel sottogruppo")
        axes[1].set_ylabel("sottogruppi")
        axes[1].legend(fontsize=8)
    fig.suptitle(f"{d['dataset']} – supporto {d['min_support']}, τ = {d['tau']}, "
                 f"ε = {d['eps']:.4g} – riferimento: "
                 f"{'T_min di DivExplorer' if exact else 'unione dei metodi'} "
                 f"({len(T)} sottogruppi)")
    fig.tight_layout()
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, os.path.basename(path)[:-4] + ".png")
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--gruppo", default="large", help="cartella dei risultati (default large)")
    p.add_argument("--file", nargs="*", help="file .pkl precisi (default: tutti)")
    args = p.parse_args()
    base = os.path.join(HERE, "results", args.gruppo)
    files = args.file or sorted(glob.glob(os.path.join(base, "sottogruppi", "*.pkl")))
    if not files:
        raise SystemExit(f"Nessun file in {os.path.join(base, 'sottogruppi')}: "
                         "lancia prima run_large.py (o run_medium.py)")
    for f in files:
        print("Salvato", plot_file(f, os.path.join(base, "grafici")))


if __name__ == "__main__":
    main()
