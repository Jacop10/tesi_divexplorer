"""Algoritmo 1: esplorazione random delle righe (matrice compatta + pazienza K).

Ripeti:
  1. scegli la direzione (+ divergenza positiva, - negativa) a caso;
  2. scegli una riga r con probabilita' proporzionale al suo peso
     (booleano: 1 se outcome = 1 per +, se outcome = 0 per -;
      numerico: y - min per +, max - y per -);
  3. scegli m attributi a caso (nuovi a ogni campione);
  4. itemset campionato I_r = valori della riga r su quegli m attributi;
  5. matrice compatta: per ogni riga del dataset il codice c (bit j = 1 se la riga
     ha lo stesso valore di r sull'attributo j), istogramma H[c] = (righe, w1, w2),
     poi S = Z^T H con Z[c, J] = 1 se J e' contenuto in c. S[J] sono le statistiche
     di TUTTI i 2^m - 1 sottogruppi di I_r;
  6. salva i sottogruppi frequenti nuovi; se tra questi c'e' un sottogruppo
     importante (t >= tau e non ridondante) azzera il contatore.
Si ferma dopo K campioni di fila senza nuovi sottogruppi importanti.

riga (scelta della riga ai passi 1-2):
- "pesata" (default, V0): direzione a caso e riga scelta con il peso sopra
  (prior: si parte da righe che spingono la divergenza in quella direzione);
- "uniforme" (V1, nessun prior): niente direzione, riga scelta in modo uniforme
  tra TUTTE le righe del dataset. Un sottogruppo viene colpito con probabilita'
  proporzionale al suo supporto invece che ai suoi positivi/negativi;
- "tasso" (V2a): come "pesata", ma il peso della riga si moltiplica per la media
  dei tassi dei suoi item (prior sul tasso degli item, vedi sotto): le righe con
  valori piu' "sospetti" vengono scelte piu' spesso;
- "nessuna" (V3): nessuna riga. Gli m item si pescano direttamente tra tutti gli
  item frequenti (supporto >= min_support), al massimo uno per attributo, con
  probabilita' proporzionale al tasso (attributi="tasso"), alla sua radice
  ("tasso-sqrt") o uniforme ("uniforme"). Con "tasso" e' la proposta originale
  del prof. De Alfaro ("sample item i with probability proportional to P_i/N_i").
  Gli item pescati possono non comparire mai insieme: i sottogruppi che ne
  derivano sono semplicemente non frequenti e vengono scartati.

attributi (scelta degli m attributi al passo 3):
- "uniforme" (default, V0): m attributi a caso;
- "tasso" (V2b): attributi scelti senza ripetizioni con probabilita' proporzionale
  al tasso del valore che la riga ha su quell'attributo;
- "tasso-sqrt" (V2 radice): come "tasso" ma con probabilita' proporzionale alla
  radice del tasso, cioe' una preferenza piu' morbida per i valori "sospetti".

Prior sul tasso degli item (proposto dal prof. De Alfaro, 30/11): per ogni item i,
  direzione +: (P_i + 1) / (N_i + 2), direzione -: (N_i - P_i + 1) / (N_i + 2),
con N_i = righe che hanno l'item e contano per l'outcome (booleano: outcome 0 o 1)
e P_i = quelle con outcome 1 (per l'FPR, P_i / N_i e' l'FPR dell'item). Per gli
outcome numerici: media del voto dell'item riscalato tra 0 e 1 (direzione +) e
1 meno questa (direzione -). Lo smoothing +1/+2 evita che un item con pochi casi
abbia tasso 0 o 1.

Due scelte per tenere bassi memoria e tempo (come in random_explorer.py):
- ogni sottogruppo frequente e' salvato come un intero (un bit per item) e le sue
  statistiche in tre array di double: circa 100 byte per sottogruppo;
- la chiave di un sottogruppo si ottiene da quella del sottogruppo con un item in
  meno con un solo OR, senza ricostruire l'insieme da zero.

evaluation:
- "matrix" (default, baseline): S = Z^T H, costo O(4^m) per campione;
- "zeta" (ottimizzazione): somma sui superinsiemi un item alla volta, O(m 2^m).
I risultati sono identici.

output:
- "all" (default): si salvano TUTTI i sottogruppi frequenti trovati, come
  DivExplorer. Serve per lo Shapley globale e per usare DivergencePatternProcessor
  sul risultato. La memoria cresce con il numero di frequenti (milioni sui dataset
  grandi);
- "important": si salvano SOLO i sottogruppi importanti. Basta, perche' un
  sottogruppo si riconosce come importante dentro il campione (ci sono tutti i suoi
  sottoinsiemi) e la pazienza conta solo gli importanti nuovi. Risultati identici
  sugli importanti, memoria molto piu' bassa; non si ha la lista dei frequenti.
"""
import time
from array import array

import numpy as np
import pandas as pd

from .common import Evaluator, measures

_Z = {}


def zeta_matrix(m):
    """Z[c, J] = 1 se il sottogruppo J (in bit) e' contenuto nella combinazione c."""
    if m not in _Z:
        idx = np.arange(2 ** m, dtype=np.int64)
        _Z[m] = ((idx[:, None] & idx[None, :]) == idx[None, :]).astype(np.float64)
    return _Z[m]


def superset_sum(H, m):
    """Trucco (fast zeta transform): G[J] = somma di H[c] per ogni c che contiene J.
    Stesso risultato di zeta_matrix(m).T @ H."""
    G = H.copy()
    for j in range(m):
        G = G.reshape(-1, 2, 2 ** j, H.shape[-1])
        G[:, 0, :, :] += G[:, 1, :, :]
        G = G.reshape(-1, H.shape[-1])
    return G


def random_rows(df, attributes, outcome, kind, min_support, tau=2.0, eps=0.05,
                m=10, K=2000, max_samples=None, time_budget=None,
                evaluation="matrix", output="all", seed=0, verbose=False,
                riga="pesata", attributi="uniforme"):
    assert evaluation in ("matrix", "zeta")
    assert riga in ("pesata", "uniforme", "tasso", "nessuna")
    assert attributi in ("uniforme", "tasso", "tasso-sqrt")
    assert output in ("all", "important")
    t0 = time.perf_counter()
    rng = np.random.default_rng(seed)
    ev = Evaluator(df, attributes, outcome, kind)
    n, A = ev.n, len(attributes)
    m = min(m, A)

    # item di ogni riga per ogni attributo (-1 se il valore manca)
    row_items = -np.ones((n, A), dtype=np.int64)
    for i, (a, mk) in enumerate(zip(ev.item_attr, ev.masks)):
        row_items[mk, a] = i
    item_rows = [np.nonzero(mk)[0] for mk in ev.masks]     # righe di ogni item

    # pesi per scegliere le righe nelle due direzioni
    y = ev.y
    if kind == "bool":
        weights = {+1: (y == 1).astype(float), -1: (y == 0).astype(float)}
    else:
        weights = {+1: y - y.min(), -1: y.max() - y}
    # prior sul tasso degli item: rate[d][i] per ogni item i e direzione d
    rate = None
    if riga == "tasso" or attributi != "uniforme":
        if kind == "bool":
            pos, cnt = (y == 1).astype(float), ((y == 0) | (y == 1)).astype(float)
            P = np.array([pos[mk].sum() for mk in ev.masks])
            N = np.array([cnt[mk].sum() for mk in ev.masks])
            rate = {+1: (P + 1) / (N + 2), -1: (N - P + 1) / (N + 2)}
        else:
            yn = (y - y.min()) / max(y.max() - y.min(), 1e-12)
            mean = np.array([yn[mk].mean() if mk.any() else 0.5 for mk in ev.masks])
            rate = {+1: mean, -1: 1 - mean}
    if riga == "tasso":
        valid = row_items >= 0
        for d in (+1, -1):
            r_items = rate[d][np.where(valid, row_items, 0)]
            score = (r_items * valid).sum(axis=1) / np.maximum(valid.sum(axis=1), 1)
            weights[d] = weights[d] * score

    # V3: item frequenti candidati e loro pesi nelle due direzioni
    if riga == "nessuna":
        supp_i = np.array([mk.sum() for mk in ev.masks]) / n
        cand = np.flatnonzero(supp_i >= min_support)
        cand_attr = np.array(ev.item_attr)[cand]
        cand_w = {}
        for d in (+1, -1):
            if attributi == "uniforme":
                w = np.ones(len(cand))
            else:
                w = rate[d][cand]
                if attributi == "tasso-sqrt":
                    w = np.sqrt(w)
            cand_w[d] = np.log(np.maximum(w, 1e-300))

    samplers = {}
    for d, w in weights.items():
        rows = np.nonzero(w > 0)[0]
        cdf = np.cumsum(w[rows])
        samplers[d] = (rows, cdf / cdf[-1])

    # memoria compatta: chiave intera -> posizione negli array delle statistiche
    # (output="all": tutti i frequenti; output="important": solo gli importanti)
    index = {}
    cnt_a, w1_a, w2_a = array("d"), array("d"), array("d")
    t_a = array("d")                                   # quando e' stato trovato
    samples, since_new, n_important = 0, 0, 0
    stopped_by = "pazienza"
    while since_new < K:
        if max_samples is not None and samples >= max_samples:
            stopped_by = "max_samples"
            break
        if time_budget is not None and time.perf_counter() - t0 > time_budget:
            stopped_by = "tempo"
            break
        samples += 1
        since_new += 1

        # 1-4. direzione, riga, attributi -> itemset campionato
        if riga == "nessuna":                          # V3: item pescati direttamente
            d = +1 if rng.random() < 0.5 else -1
            # estrazione pesata senza ripetizioni (Gumbel-top-k), un item per attributo
            keys = cand_w[d] + rng.gumbel(size=len(cand))
            items, used = [], set()
            for j in np.argsort(-keys):
                a = int(cand_attr[j])
                if a not in used:
                    used.add(a)
                    items.append(int(cand[j]))
                    if len(items) == m:
                        break
            mm = len(items)
            if mm == 0:
                continue
        elif riga == "uniforme":                       # V1: nessun prior sulla riga
            if attributi != "uniforme":                # la direzione serve ai pesi
                d = +1 if rng.random() < 0.5 else -1
            r = int(rng.integers(n))
        else:                                          # V0 / V2a: riga pesata
            d = +1 if rng.random() < 0.5 else -1
            rows, cdf = samplers[d]
            r = rows[min(int(np.searchsorted(cdf, rng.random(), side="right")),
                         len(rows) - 1)]
        if riga != "nessuna":
            avail = np.nonzero(row_items[r] >= 0)[0]
            mm = min(m, len(avail))
            if mm == 0:
                continue
            if attributi != "uniforme":                # V2b / V2 radice: attributi pesati
                pw = rate[d][row_items[r, avail]]
                if attributi == "tasso-sqrt":
                    pw = np.sqrt(pw)
                chosen = rng.choice(avail, size=mm, replace=False, p=pw / pw.sum())
            else:                                      # V0: attributi uniformi
                chosen = rng.choice(avail, size=mm, replace=False)
            items = [int(i) for i in row_items[r, chosen]]

        # 5. matrice compatta: codici, istogramma, statistiche di tutti i sottogruppi
        code = np.zeros(n, dtype=np.int64)
        for j, it in enumerate(items):
            code[item_rows[it]] |= 1 << j
        H = np.stack([np.bincount(code, weights=ev.W[:, k], minlength=2 ** mm)
                      for k in range(3)], axis=1)
        S = zeta_matrix(mm).T @ H if evaluation == "matrix" else superset_sum(H, mm)

        # 6. frequenti e importanti (t >= tau e non ridondanti)
        codes = np.arange(2 ** mm, dtype=np.int64)
        meas = measures(S, ev.root, n, kind)
        div = np.where(codes == 0, 0.0, np.nan_to_num(meas["div"]))
        freq = (meas["support"] >= min_support) & (codes > 0)
        nonred = np.ones(len(codes), dtype=bool)
        for j in range(mm):
            has = (codes >> j) & 1 == 1
            nonred &= ~has | (np.abs(div - div[codes ^ (1 << j)]) > eps)
        imp = freq & (np.nan_to_num(meas["t"]) >= tau) & nonred

        bits = [1 << it for it in items]
        if output == "all":
            # chiavi: si scorrono i codici in ordine crescente, cosi' c senza il suo
            # bit piu' basso (un sottoinsieme, quindi anch'esso frequente) e' gia'
            # calcolato
            keys = [0] * (2 ** mm)
            todo = []
            for c in np.nonzero(freq)[0].tolist():
                low = c & -c
                keys[c] = keys[c ^ low] | bits[low.bit_length() - 1]
                todo.append((c, keys[c]))
        else:
            # solo gli importanti: la chiave si costruisce bit per bit (al massimo m)
            todo = []
            for c in np.nonzero(imp)[0].tolist():
                k, cc = 0, c
                while cc:
                    low = cc & -cc
                    k |= bits[low.bit_length() - 1]
                    cc ^= low
                todo.append((c, k))
        for c, k in todo:
            if k not in index:
                index[k] = len(cnt_a)
                cnt_a.append(S[c, 0])
                w1_a.append(S[c, 1])
                w2_a.append(S[c, 2])
                t_a.append(time.perf_counter() - t0)
                if imp[c]:
                    n_important += 1
                    since_new = 0
        if verbose and samples % 500 == 0:
            print(f"  {samples} campioni, {len(index)} sottogruppi salvati, "
                  f"{time.perf_counter() - t0:.1f}s", flush=True)

    # output nel formato di DivExplorer
    def decode(k):
        names = []
        while k:
            low = k & -k
            names.append(ev.items[low.bit_length() - 1])
            k ^= low
        return frozenset(names)

    itemsets = [decode(k) for k in index]              # stesso ordine degli array
    n_frequent = len(index)
    del index
    S_all = np.stack([np.frombuffer(a, dtype=float) for a in (cnt_a, w1_a, w2_a)], axis=1)
    meas = measures(S_all, ev.root, n, kind) if n_frequent else \
        {"support": [], "value": [], "div": [], "t": []}
    res = pd.DataFrame({"support": meas["support"], "itemset": itemsets,
                        outcome: meas["value"], f"{outcome}_div": meas["div"],
                        f"{outcome}_t": meas["t"],
                        "length": [len(i) for i in itemsets],
                        "t_found": np.frombuffer(t_a, dtype=float)})
    info = {"tempo": time.perf_counter() - t0, "campioni": samples,
            "frequenti": n_frequent if output == "all" else None,
            "importanti_trovati": n_important,
            "fermato_da": stopped_by, "evaluation": evaluation, "output": output,
            "riga": riga, "attributi": attributi}
    return res, ev, info
