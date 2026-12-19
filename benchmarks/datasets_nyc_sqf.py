"""NYC Stop, Question and Frisk 2012: fermi in strada della polizia di New York.

Dati: NYPD, https://www.nyc.gov/site/nypd/stats/reports-analysis/stopfrisk.page
Scaricare lo zip del 2012, estrarre e mettere il file in datasets/nyc_sqf/2012.csv
(532.911 fermi, 112 colonne).

Outcome: arresto effettuato (arstmade = Y), circa il 6% dei fermi. E' un tasso reale,
come "denied" in HMDA: non serve un modello. Domanda: in quali sottogruppi di fermi la
probabilita' di arresto e' diversa dalla media?

Attributi (circa 70):
- tutte le colonne sì/no del modulo: motivi del fermo (cs_*), circostanze aggiuntive
  (ac_*), perquisizione e suoi motivi (frisked, searched, rf_*, sb_*), uso della forza
  (pf_*), armi o contrabbando trovati, agente in divisa, radio, ...;
- dati della persona: sesso, etnia, corporatura, capelli, occhi, e discretizzati a mano
  eta', altezza, peso;
- contesto: quartiere (city), dentro/fuori edificio, tipo di luogo, tipo di
  identificazione, forza usata (forceuse), mese, fascia oraria, minuti di osservazione
  prima del fermo, durata del fermo.
Esclusi: identificativi, indirizzi e coordinate, distretto (pct, 76 valori), testo libero
(crimsusp, premname), codici amministrativi, colonne vuote o costanti, e cio' che e' un
altro esito o viene dopo l'arresto (arstoffn, sumissue, sumoffen).
I valori mancanti diventano il valore "NA" (un item come gli altri).

Con n_attrs si tengono i primi n_attrs attributi in ordine di entropia decrescente,
come in ACS e Census 1990. Si usa un campione casuale di n_rows fermi (default 100.000).
Il dataset preparato viene salvato in benchmarks/data_cache/ e riusato.
"""
import os

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
CACHE_DIR = os.path.join(HERE, "data_cache")
DATA_FILE = os.path.join(os.path.dirname(HERE), "datasets", "nyc_sqf", "2012.csv")

# colonne sì/no (Y/N) tenute cosi' come sono
YN = ["explnstp", "othpers", "offunif", "frisked", "searched", "contrabn", "pistol",
      "riflshot", "asltweap", "knifcuti", "machgun", "othrweap",
      "pf_hands", "pf_wall", "pf_grnd", "pf_drwep", "pf_ptwep", "pf_baton", "pf_hcuff",
      "pf_pepsp", "pf_other", "radio",
      "ac_rept", "ac_inves", "ac_proxm", "ac_evasv", "ac_assoc", "ac_cgdir", "ac_incid",
      "ac_time", "ac_stsnd", "ac_other",
      "rf_vcrim", "rf_othsw", "rf_attir", "rf_vcact", "rf_rfcmp", "rf_verbl", "rf_knowl",
      "rf_furt", "rf_bulg",
      "cs_objcs", "cs_descr", "cs_casng", "cs_lkout", "cs_cloth", "cs_drgtr", "cs_furtv",
      "cs_vcrim", "cs_bulge", "cs_other",
      "sb_hdobj", "sb_outln", "sb_admis", "sb_other"]
# categoriche tenute cosi' come sono (pochi valori)
CAT = ["inout", "trhsloc", "typeofid", "sex", "race", "haircolr", "eyecolor", "build",
       "city", "forceuse"]
# flag con un solo valore (V / S) o mancante
FLAG = ["offverb", "offshld"]


def _num(s):
    return pd.to_numeric(s.str.strip(), errors="coerce")


def _bins(x, edges, labels, valid):
    out = pd.cut(x, edges, labels=labels, right=False).astype(str)
    return out.where(valid & x.notna(), "NA")


def _entropy(s):
    p = s.value_counts(normalize=True).to_numpy()
    return float(-(p * np.log2(p)).sum())


def _prepare(n_rows, seed):
    name = f"nyc_sqf2012_n{n_rows}_seed{seed}"
    os.makedirs(CACHE_DIR, exist_ok=True)
    cache = os.path.join(CACHE_DIR, name + ".pkl")
    if os.path.exists(cache):
        print(f"Dataset NYC Stop-and-Frisk dalla cache: {cache}")
        return pd.read_pickle(cache)
    if not os.path.exists(DATA_FILE):
        raise SystemExit(f"Manca il file {DATA_FILE}: scarica il 2012 dal sito NYPD, "
                         "vedi la descrizione in cima a datasets_nyc_sqf.py")

    print("Leggo 2012.csv (circa 530.000 fermi)...", flush=True)
    raw = pd.read_csv(DATA_FILE, dtype=str, encoding="latin-1", keep_default_na=False)
    raw = raw.apply(lambda s: s.str.strip())
    if n_rows and n_rows < len(raw):
        raw = raw.sample(n_rows, random_state=seed).reset_index(drop=True)

    df = pd.DataFrame(index=raw.index)
    for c in YN:
        df[c] = raw[c].where(raw[c].isin(["Y", "N"]), "NA")
    for c in CAT:
        df[c] = raw[c].replace("", "NA")
    for c in FLAG:
        df[c] = np.where(raw[c] != "", "Y", "N")

    age = _num(raw["age"])
    df["age"] = _bins(age, [0, 18, 25, 35, 45, 200], ["<18", "18-24", "25-34", "35-44", "45+"],
                      (age >= 10) & (age <= 100))
    height = _num(raw["ht_feet"]) * 12 + _num(raw["ht_inch"])
    df["height"] = _bins(height, [0, 66, 70, 73, 200], ["<5'6", "5'6-5'9", "5'10-6'0", "6'1+"],
                         (height >= 48) & (height <= 90))
    weight = _num(raw["weight"])
    df["weight"] = _bins(weight, [0, 140, 170, 200, 1000], ["<140", "140-169", "170-199", "200+"],
                         (weight >= 70) & (weight <= 400))
    hhmm = _num(raw["timestop"])
    df["hour"] = _bins(hhmm // 100, [0, 6, 12, 18, 24], ["0-5", "6-11", "12-17", "18-23"],
                       (hhmm >= 0) & (hhmm < 2400))
    date = raw["datestop"].str.zfill(8)                       # MMDDYYYY
    month = _num(date.str[:2])
    df["month"] = month.where(month.between(1, 12)).map(
        lambda m: "NA" if pd.isna(m) else str(int(m)))
    perobs = _num(raw["perobs"])
    df["perobs"] = _bins(perobs, [0, 2, 6, 16, 1e9], ["0-1", "2-5", "6-15", "16+"], perobs >= 0)
    perstop = _num(raw["perstop"])
    df["perstop"] = _bins(perstop, [0, 6, 11, 21, 1e9], ["0-5", "6-10", "11-20", "21+"],
                          perstop >= 0)

    # niente colonne con un solo valore
    df = df[[c for c in df.columns if df[c].nunique() > 1]]
    y = (raw["arstmade"] == "Y").astype(float).to_numpy()
    print(f"  {len(df)} fermi, {df.shape[1]} attributi, arresti {y.mean():.3f}", flush=True)
    df["arresto"] = y
    df.to_pickle(cache)
    return df


def nyc_sqf(n_attrs=None, n_rows=100_000, seed=0):
    """Loader: (df, attributi, outcome, tipo, nome). n_attrs=None -> tutti."""
    full = _prepare(n_rows, seed)
    cand = [c for c in full.columns if c != "arresto"]
    order = sorted(cand, key=lambda c: _entropy(full[c]), reverse=True)
    attrs = order if n_attrs is None else order[:n_attrs]
    label = "all" if n_attrs is None else n_attrs
    print(f"  NYC Stop-and-Frisk: {len(attrs)} attributi: {attrs}")
    return full[attrs + ["arresto"]], attrs, "arresto", "bool", f"nyc_sqf_A{label}"
