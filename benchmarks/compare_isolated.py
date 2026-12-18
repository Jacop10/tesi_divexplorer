"""Confronto per i dataset grandi: ogni metodo gira in un PROCESSO SEPARATO.

Rispetto a compare.py:
- memoria: per ogni metodo si misura la memoria massima del suo processo (picco
  RSS, in GB). Comprende anche Python, le librerie e la copia del dataset;
- crash e tempi lunghi: se un metodo va in crash (es. memoria esaurita) o supera
  --timeout secondi, viene fermato e nella tabella compare "crash" o "timeout",
  e gli altri metodi continuano;
- riferimento: se DivExplorer finisce, la recall e' calcolata su T_min (esatta).
  Se DivExplorer non finisce (o lo si salta con --skip-divexplorer), il
  riferimento e' l'UNIONE dei sottogruppi importanti trovati dai metodi
  approssimati: ogni sottogruppo trovato e' davvero importante (i valori sono
  esatti), quindi l'unione e' un sottoinsieme di T_min e la recall rispetto
  all'unione e' una stima per eccesso.
Il processo figlio restituisce solo i sottogruppi importanti (non tutti i
frequenti), cosi' anche con milioni di frequenti il passaggio dei dati e' leggero.

Riuso di DivExplorer (--riusa-divexplorer): il risultato di DivExplorer (T_min,
tempo, memoria) dipende solo da dataset, supporto minimo, tau ed eps. Ogni volta che
DivExplorer finisce, il risultato viene salvato in benchmarks/data_cache/divexplorer/;
con --riusa-divexplorer, se c'e' gia' un risultato per la stessa combinazione, lo si
legge da li' invece di rilanciare DivExplorer. Serve per le prove sui parametri degli
algoritmi (K, m, beam, MCTS), dove il riferimento non cambia. Tempo e memoria di
DivExplorer nella tabella sono quelli della prova in cui e' stato lanciato davvero.

Match tra i metodi: per ogni dataset si stampa quanti sottogruppi importanti del
riferimento trova ogni combinazione di metodi (solo random rows, solo beam, solo
MCTS, due metodi, tutti e tre; con DivExplorer anche "nessuno" = persi da tutti).
La tabella si salva in results/<gruppo>/..._match.csv. I sottogruppi trovati da ogni
metodo (con divergenza e istante in cui sono stati trovati) si salvano in
results/<gruppo>/sottogruppi/, un file .pkl per dataset, per le analisi successive
(grafici delle divergenze, probabilita').
"""
import pickle
import multiprocessing as mp
import os
import queue
import resource
import sys
import time

import pandas as pd

from compare import HERE, add_args, result_name, run_divexplorer

METHODS = ["DivExplorer", "Random rows", "Beam search", "MCTS"]
KEY = {"random": "Random rows", "beam": "Beam search", "mcts": "MCTS"}


def _peak_memory_gb():
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return rss / (2 ** 30 if sys.platform == "darwin" else 2 ** 20)   # macOS: byte, Linux: KB


def _run_method(method, df, attrs, outcome, kind, p):
    """Gira nel processo figlio. Restituisce tempo, numero di frequenti e, per i soli
    sottogruppi importanti, divergenza e momento in cui sono stati trovati."""
    from divexplorer.approximate_algorithms.beam_search import beam_search
    from divexplorer.approximate_algorithms.common import Evaluator, important_itemsets
    from divexplorer.approximate_algorithms.mcts import mcts
    from divexplorer.approximate_algorithms.random_rows import random_rows

    if method == "DivExplorer":
        res, t = run_divexplorer(df, attrs, outcome, kind, p["min_support"])
        info = {"tempo": t}
        ev = Evaluator(df, attrs, outcome, kind)
    elif method == "Random rows":
        res, ev, info = random_rows(df, attrs, outcome, kind, p["min_support"], p["tau"],
                                    p["eps"], m=p["m"], K=p["K"], evaluation=p["evaluation"],
                                    output=p["output"],
                                    seed=p["seed"], riga=p["riga"],
                                    attributi=p["attributi"])
    elif method == "Beam search":
        res, ev, info = beam_search(df, attrs, outcome, kind, p["min_support"], p["tau"],
                                    p["eps"], beam_width=p["beam_width"], alpha=p["alpha"],
                                    K=p["K_beam"], time_budget=p["budget"])
    else:
        res, ev, info = mcts(df, attrs, outcome, kind, p["min_support"], p["tau"], p["eps"],
                             c=p["ucb_c"], K=p["K_mcts"], time_budget=p["budget"],
                             seed=p["seed"])
    if info.get("output") == "important":  # random rows ha gia' tenuto solo gli importanti
        T = set(res["itemset"])
    else:
        T = important_itemsets(res, outcome, p["tau"], p["eps"], ev) if len(res) else set()
    imp = res[res["itemset"].isin(T)]
    t_found = (dict(zip(imp["itemset"], imp["t_found"])) if "t_found" in imp.columns
               else {i: info["tempo"] for i in imp["itemset"]})
    return {"tempo": info["tempo"],
            "frequenti": len(res) if info.get("output") != "important" else float("nan"),
            "div": dict(zip(imp["itemset"], imp[f"{outcome}_div"])), "t_found": t_found,
            "note": ", ".join(f"{k}={v}" for k, v in info.items() if k != "tempo")}


def _worker(q, method, df, attrs, outcome, kind, p):
    try:
        out = _run_method(method, df, attrs, outcome, kind, p)
        out["mem_gb"] = _peak_memory_gb()
        q.put(out)
    except MemoryError:
        q.put({"errore": "memoria esaurita"})
    except Exception as e:                       # noqa: BLE001
        q.put({"errore": f"{type(e).__name__}: {e}"})


def run_isolated(method, df, attrs, outcome, kind, p, timeout):
    """Lancia un metodo in un processo separato; si ferma dopo `timeout` secondi."""
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    proc = ctx.Process(target=_worker, args=(q, method, df, attrs, outcome, kind, p))
    t0 = time.perf_counter()
    proc.start()
    out = None
    while out is None:
        try:
            out = q.get(timeout=2)
        except queue.Empty:
            if time.perf_counter() - t0 > timeout:
                proc.kill()
                out = {"errore": f"timeout ({timeout:.0f} s)"}
            elif not proc.is_alive():
                try:
                    out = q.get(timeout=2)
                except queue.Empty:
                    out = {"errore": f"crash (codice {proc.exitcode}, memoria esaurita?)"}
    proc.join(timeout=10)
    return out


def _dx_cache_path(name, args, eps):
    d = os.path.join(HERE, "data_cache", "divexplorer")
    os.makedirs(d, exist_ok=True)
    return os.path.join(d, f"{name}_ms{args.min_support}_tau{args.tau}_eps{eps:.6g}.pkl")


APPROX = ["Random rows", "Beam search", "MCTS"]
SHORT = {"Random rows": "random", "Beam search": "beam", "MCTS": "mcts"}


def match_rows(name, outs, T_ref, exact):
    """Per ogni combinazione di metodi approssimati: quanti sottogruppi del riferimento
    sono trovati ESATTAMENTE da quei metodi (e non dagli altri)."""
    methods = [m for m in APPROX if m in outs and "errore" not in outs[m]]
    found = {m: set(outs[m]["div"]) & T_ref for m in methods}
    counts = {}
    for I in T_ref:
        key = tuple(m for m in methods if I in found[m])
        counts[key] = counts.get(key, 0) + 1
    rows = []
    combos = [()] if exact else []          # "nessuno" ha senso solo con T_min esatto
    for r in range(1, len(methods) + 1):
        from itertools import combinations
        combos += list(combinations(methods, r))
    for key in combos:
        label = "nessuno" if not key else (
            "tutti" if len(key) == len(methods) and len(methods) > 1
            else "solo " + " + ".join(SHORT[m] for m in key))
        n = counts.get(key, 0)
        rows.append({"dataset": name, "riferimento": "DivExplorer" if exact else "unione",
                     "trovati_da": label, "sottogruppi": n,
                     "percentuale": 100 * n / max(len(T_ref), 1)})
    return rows


def main(group, loaders, doc):
    import argparse
    p = argparse.ArgumentParser(description=doc,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    add_args(p, loaders)
    p.add_argument("--timeout", type=float, default=1800,
                   help="secondi massimi per ogni metodo (default 1800 = 30 minuti)")
    p.add_argument("--skip-divexplorer", action="store_true",
                   help="non lanciare DivExplorer (riferimento = unione dei metodi)")
    p.add_argument("--riusa-divexplorer", action="store_true",
                   help="usa il risultato di DivExplorer salvato da una prova precedente "
                        "con stesso dataset, supporto, tau ed eps (se c'e')")
    args = p.parse_args()

    rows, match = [], []
    sub_dir = os.path.join(HERE, "results", group, "sottogruppi")
    stem = result_name(args, "_noDX" if args.skip_divexplorer else "")[:-4]
    for ds in args.datasets:
        df, attrs, outcome, kind, name = loaders[ds]()
        eps = args.eps if args.eps is not None else (
            0.05 if kind == "bool" else 0.01 * float(df[outcome].std()))
        print(f"\n=== {name}: {len(df)} righe, {len(attrs)} attributi, outcome {outcome} "
              f"({kind}), min_support={args.min_support}, tau={args.tau}, eps={eps:.4g}",
              flush=True)
        params = {"min_support": args.min_support, "tau": args.tau, "eps": eps, "m": args.m,
                  "K": args.K, "K_beam": args.K_beam, "K_mcts": args.K_mcts,
                  "evaluation": args.evaluation, "output": args.output, "beam_width": args.beam_width,
                  "alpha": args.alpha, "ucb_c": args.ucb_c, "seed": args.seed, "riga": args.riga,
                  "attributi": args.attributi,
                  "budget": args.budget or 600.0}
        methods = ([] if args.skip_divexplorer else ["DivExplorer"]) + \
                  [KEY[a] for a in ["random", "beam", "mcts"] if a in args.algorithms]
        outs = {}
        for method in methods:
            cache = _dx_cache_path(name, args, eps) if method == "DivExplorer" else None
            if cache and args.riusa_divexplorer and os.path.exists(cache):
                with open(cache, "rb") as f:
                    out = pickle.load(f)
                out["note"] = "risultato salvato, non rilanciato"
                print(f"(DivExplorer dalla cache: {os.path.basename(cache)})", flush=True)
            else:
                out = run_isolated(method, df, attrs, outcome, kind, params, args.timeout)
                if cache and "errore" not in out:
                    with open(cache, "wb") as f:
                        pickle.dump(out, f)
            outs[method] = out
            if "errore" in out:
                print(f"{method:12s}: {out['errore']}", flush=True)
                continue
            print(f"{method:12s}: {out['tempo']:.1f} s, {out['mem_gb']:.2f} GB, "
                  f"{out['frequenti']} frequenti, {len(out['div'])} importanti", flush=True)
            if method == "Random rows" and not args.budget:
                params["budget"] = 10 * out["tempo"]      # limite di sicurezza per beam/MCTS

        # riferimento: T_min di DivExplorer, oppure unione dei metodi
        exact = "DivExplorer" in outs and "errore" not in outs["DivExplorer"]
        if exact:
            ref_div = outs["DivExplorer"]["div"]
        else:
            ref_div = {}
            for out in outs.values():
                if "errore" not in out:
                    ref_div.update(out["div"])
        T_ref = set(ref_div)
        top10 = set(sorted(T_ref, key=lambda i: abs(ref_div[i]), reverse=True)[:10])
        print(f"(riferimento: {'T_min di DivExplorer' if exact else 'unione dei metodi'}, "
              f"{len(T_ref)} sottogruppi importanti)", flush=True)

        for method, out in outs.items():
            row = {"dataset": name, "algoritmo": method,
                   "riferimento": "DivExplorer" if exact else "unione"}
            if "errore" in out:
                row["note"] = out["errore"]
                rows.append(row)
                continue
            T = set(out["div"])
            found = T & T_ref
            row.update({"tempo_s": out["tempo"],
                        "t_ultimo_s": max((out["t_found"][i] for i in found), default=float("nan")),
                        "mem_GB": out["mem_gb"], "frequenti": out["frequenti"],
                        "importanti": len(found), "importanti_su": len(T_ref),
                        "recall_%": 100 * len(found) / max(len(T_ref), 1),
                        "top10_%": 100 * len(found & top10) / max(len(top10), 1),
                        "falsi": len(T - T_ref) if exact else float("nan"),
                        "note": out["note"]})
            rows.append(row)

        # match tra i metodi e sottogruppi salvati per le analisi successive
        m_rows = match_rows(name, outs, T_ref, exact)
        match += m_rows
        print("\nMatch (" + ("su T_min di DivExplorer" if exact else "sull'unione") + "):")
        for r in m_rows:
            print(f"  {r['trovati_da']:28s} {r['sottogruppi']:7d}  ({r['percentuale']:.1f}%)")
        os.makedirs(sub_dir, exist_ok=True)
        saved = {"dataset": name, "riferimento": "DivExplorer" if exact else "unione",
                 "eps": eps, "tau": args.tau, "min_support": args.min_support,
                 "ref_div": ref_div,
                 "metodi": {m: {"div": o["div"], "t_found": o["t_found"], "tempo": o["tempo"]}
                            for m, o in outs.items() if "errore" not in o}}
        path = os.path.join(sub_dir, f"{name}__{stem}.pkl")
        with open(path, "wb") as f:
            pickle.dump(saved, f)

    table = pd.DataFrame(rows)
    cols = ["dataset", "algoritmo", "riferimento", "tempo_s", "t_ultimo_s", "mem_GB",
            "frequenti", "importanti", "importanti_su", "recall_%", "top10_%", "falsi", "note"]
    table = table.reindex(columns=cols)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_colwidth", 60)
    print("\n" + table.drop(columns="note").round(3).to_string(index=False))
    print("\nNote:\n" + "\n".join(f"  {r.dataset} / {r.algoritmo}: {r.note}"
                                   for r in table.itertuples() if isinstance(r.note, str)))
    out_dir = os.path.join(HERE, "results", group)
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, result_name(args, "_noDX" if args.skip_divexplorer else ""))
    table.to_csv(out, index=False)
    print(f"\nSalvato in {out}")
    if match:
        out_m = out[:-4] + "_match.csv"
        pd.DataFrame(match).to_csv(out_m, index=False)
        print(f"Match salvato in {out_m}")
        print(f"Sottogruppi salvati in {sub_dir}")
