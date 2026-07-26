import numpy as np
import pandas as pd
import os

from config import FEATURES_CACHE, CACHE_DIR

TRANSITION_METALS = {"Sc","Ti","V","Cr","Mn","Fe","Co","Ni","Cu","Zn",
                     "Y","Zr","Nb","Mo","Tc","Ru","Rh","Pd","Ag","Cd",
                     "Hf","Ta","W","Re","Os","Ir","Pt","Au","Hg"}
ALKALI_METALS = {"Li","Na","K","Rb","Cs","Fr"}
HALOGENS = {"F","Cl","Br","I","At"}
NOBLE_GASES = {"He","Ne","Ar","Kr","Xe","Rn"}
METALLOIDS = {"B","Si","Ge","As","Sb","Te"}
ALKALINE_EARTH = {"Be","Mg","Ca","Sr","Ba","Ra"}
LANTHANIDES = {"La","Ce","Pr","Nd","Pm","Sm","Eu","Gd","Tb","Dy","Ho","Er","Tm","Yb","Lu"}
ACTINIDES = {"Ac","Th","Pa","U","Np","Pu","Am","Cm","Bk","Cf","Es","Fm","Md","No","Lr"}

SKEWED_FEATURE_PATTERNS = [
    "MeltingT", "AtomicWeight", "GSvolume_pa", "GSbandgap",
]

VARIANCE_THRESHOLD = 0.001

PRUNE_ELEMENT_COLS = {"Fr","Ra","Ac","Pa","Np","Pu","Am","Cm","Bk","Cf",
                      "Es","Fm","Md","No","Lr","At","Rn","Po","Tc"} | ACTINIDES

PERIOD_MAP = {}

def _build_period_map(element_cols):
    global PERIOD_MAP
    if PERIOD_MAP:
        return
    for c in element_cols:
        if c in {"Rb","Sr","Y","Zr","Nb","Mo","Tc","Ru","Rh","Pd","Ag","Cd",
                 "In","Sn","Sb","Te","I","Xe"}:
            PERIOD_MAP[c] = 5
        elif c in {"Cs","Ba","La","Ce","Pr","Nd","Pm","Sm","Eu","Gd","Tb","Dy",
                   "Ho","Er","Tm","Yb","Lu"}:
            PERIOD_MAP[c] = 6
        elif c in {"Hf","Ta","W","Re","Os","Ir","Pt","Au","Hg","Tl","Pb","Bi","Po","At","Rn"}:
            PERIOD_MAP[c] = 6
        elif c in ACTINIDES:
            PERIOD_MAP[c] = 7
        elif c in {"K","Ca"}:
            PERIOD_MAP[c] = 4
        elif c in {"Na","Mg","Al","Si","P","S","Cl","Ar"}:
            PERIOD_MAP[c] = 3
        elif c in {"Li","Be","B","C","N","O","F","Ne"}:
            PERIOD_MAP[c] = 2
        elif c in {"H","He"}:
            PERIOD_MAP[c] = 1
        else:
            PERIOD_MAP[c] = 0


def _log_transform_skewed(df):
    for col in df.columns:
        if df[col].dtype not in (np.float64, np.float32, np.int64, np.int32):
            continue
        for pattern in SKEWED_FEATURE_PATTERNS:
            if pattern in col:
                series = df[col]
                if series.min() >= 0:
                    df[col] = np.log1p(series)
                break
    return df


def _add_chemistry_features(df, element_cols):
    chem_groups = {
        "n_transition_metals": TRANSITION_METALS,
        "n_alkali": ALKALI_METALS,
        "n_alkaline_earth": ALKALINE_EARTH,
        "n_halogens": HALOGENS,
        "n_noble_gases": NOBLE_GASES,
        "n_metalloids": METALLOIDS,
        "n_lanthanides": LANTHANIDES,
        "n_actinides": ACTINIDES,
    }

    for name, group in chem_groups.items():
        active = [c for c in element_cols if c in group]
        if active:
            df[name] = df[active].sum(axis=1).astype(np.float32)
        else:
            df[name] = np.float32(0)

    _build_period_map(element_cols)
    present = df[element_cols]
    weighted_sum = present * present.columns.map(lambda c: PERIOD_MAP.get(c, 0))
    total_elements = present.sum(axis=1).replace(0, 1)
    df["avg_period"] = (weighted_sum.sum(axis=1) / total_elements).astype(np.float32)

    return df


def _prune_and_cast(df):
    to_drop = []
    for col in df.columns:
        if df[col].dtype in (np.int64, np.float64, "int64", "float64"):
            try:
                var = df[col].var()
                if var < VARIANCE_THRESHOLD:
                    to_drop.append(col)
            except Exception:
                pass
    if to_drop:
        df = df.drop(columns=to_drop)

    for col in df.select_dtypes(include=[np.int64]).columns:
        df[col] = df[col].astype(np.int32)
    for col in df.select_dtypes(include=[np.float64]).columns:
        df[col] = df[col].astype(np.float32)

    return df


def _prune_rare_elements(df, element_cols):
    rare = [c for c in element_cols if c in PRUNE_ELEMENT_COLS and c in df.columns]
    if rare:
        df = df.drop(columns=rare)
    return df


def engineer_features(df):
    if os.path.exists(FEATURES_CACHE):
        df = pd.read_parquet(FEATURES_CACHE)
        return df

    os.makedirs(CACHE_DIR, exist_ok=True)

    element_cols = []
    for col in df.columns:
        if col.isalpha() and col[0].isupper() and len(col) <= 2:
            if col not in {"a", "b", "c", "v"}:
                element_cols.append(col)

    df = _log_transform_skewed(df)
    df = _add_chemistry_features(df, element_cols)
    df = _prune_rare_elements(df, element_cols)
    element_cols = [c for c in element_cols if c in df.columns]
    df = _prune_and_cast(df)

    df.to_parquet(FEATURES_CACHE, index=False)
    print(f"  Features cached to {FEATURES_CACHE}")

    return df
