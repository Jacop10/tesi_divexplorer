"""US Census 1990: censimento USA, campione dell'1% (2.458.285 persone, 68 attributi).

Dati: UCI Machine Learning Repository, dataset 116,
https://archive.ics.uci.edu/dataset/116/us+census+data+1990
Scaricare lo zip, estrarre e mettere il file in
datasets/census1990/USCensus1990.data.txt

Tutti gli attributi sono gia' categorici (codici interi): le poche variabili continue
(eta', reddito, ore lavorate, ...) sono gia' discretizzate e non ci sono mancanti.

Preparazione (stesso schema di ACS, vedi datasets_acs.py):
- persone con reddito personale > 0 (dRpincome >= 1);
- campione casuale di n_rows persone (default 100.000, seed 0);
- target: reddito personale alto, dRpincome >= 4 (circa il 21% delle persone con
  reddito). dRpincome e' il reddito personale discretizzato: 0 = nessun reddito,
  poi classi crescenti da 1 a 5;
- un random forest addestrato in cross-validation a 5 fold (ogni predizione e' fatta
  su dati non visti) su TUTTI gli attributi candidati: cosi' l'outcome e' lo stesso
  per tutte le versioni (census90_30, _40, ...), che cambiano solo per gli attributi
  mostrati agli algoritmi;
- outcome "fp" come in DivExplorer: 1 = falso positivo, 0 = vero negativo,
  NaN = classe reale positiva (non conta per l'FPR).

Attributi: i 68, tranne
- caseid (identificativo) e dPwgt1 (peso statistico);
- le variabili di reddito, che rivelerebbero il target: dIncome1..dIncome8,
  dRpincome, dRearning, dPoverty.
Restano 56 attributi. Con n_attrs si tengono i primi n_attrs in ordine di entropia
decrescente (i piu' "informativi"), come in ACS.

Il dataset preparato viene salvato in benchmarks/data_cache/ e riusato.
Requisiti: pip install scikit-learn
"""
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE_DIR = os.path.join(HERE, "data_cache")
DATA_FILE = os.path.join(os.path.dirname(HERE), "datasets", "census1990",
                         "USCensus1990.data.txt")

EXCLUDE = ["caseid", "dPwgt1", "dRpincome", "dRearning", "dPoverty"] + \
          [f"dIncome{i}" for i in range(1, 9)]


def _fp_outcome(y_true, y_pred):
    return np.where(y_true == 0, (y_pred == 1).astype(float), np.nan)


def _entropy(s):
    p = s.value_counts(normalize=True).to_numpy()
    return float(-(p * np.log2(p)).sum())


def _prepare(n_rows, seed):
    """Tutti i 56 attributi candidati (stringhe) + fp, per n_rows persone."""
    name = f"census1990_n{n_rows}_rf_seed{seed}"
    os.makedirs(CACHE_DIR, exist_ok=True)
    cache = os.path.join(CACHE_DIR, name + ".pkl")
    if os.path.exists(cache):
        print(f"Dataset Census 1990 dalla cache: {cache}")
        return pd.read_pickle(cache)

    if not os.path.exists(DATA_FILE):
        raise SystemExit(f"Manca il file {DATA_FILE}: scaricalo da UCI (dataset 116), "
                         "vedi la descrizione in cima a datasets_census1990.py")
    print("Leggo USCensus1990.data.txt (2,4 milioni di righe, circa un minuto)...", flush=True)
    raw = pd.read_csv(DATA_FILE, dtype=np.int16)
    raw = raw[raw["dRpincome"] >= 1].reset_index(drop=True)
    if n_rows and n_rows < len(raw):
        raw = raw.sample(n_rows, random_state=seed).reset_index(drop=True)
    y = (raw["dRpincome"] >= 4).astype(int).to_numpy()

    cand = [c for c in raw.columns if c not in EXCLUDE]
    X = raw[cand]
    print(f"  {len(raw)} persone, {len(cand)} attributi candidati, "
          f"positivi reali {y.mean():.3f}", flush=True)

    from sklearn.ensemble import RandomForestClassifier
    from sklearn.model_selection import cross_val_predict
    feats = pd.get_dummies(X.astype(str), dtype=np.float32)
    model = RandomForestClassifier(n_estimators=100, min_samples_leaf=5, n_jobs=-1,
                                   random_state=seed)
    print("  addestramento del random forest (5 fold, qualche minuto)...", flush=True)
    y_pred = cross_val_predict(model, feats, y, cv=5)
    print(f"  accuratezza {np.mean(y_pred == y):.3f}, "
          f"FPR {np.mean(y_pred[y == 0] == 1):.3f}")

    df = X.astype(str)
    df["fp"] = _fp_outcome(y, y_pred)
    df.to_pickle(cache)
    return df


def census1990(n_attrs=None, n_rows=100_000, seed=0):
    """Loader: (df, attributi, outcome, tipo, nome). n_attrs=None -> tutti i 56."""
    full = _prepare(n_rows, seed)
    cand = [c for c in full.columns if c != "fp"]
    order = sorted(cand, key=lambda c: _entropy(full[c]), reverse=True)
    attrs = order if n_attrs is None else order[:n_attrs]
    label = "all" if n_attrs is None else n_attrs
    print(f"  Census 1990: {len(attrs)} attributi: {attrs}")
    return full[attrs + ["fp"]], attrs, "fp", "bool", f"census1990_A{label}"
