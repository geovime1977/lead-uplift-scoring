from pathlib import Path

import pandas as pd

RAIZ = Path(__file__).resolve().parents[2]
ARMS = {"No E-Mail": 0, "Mens E-Mail": 1, "Womens E-Mail": 2}
ARM_NAMES = {1: "Mens", 2: "Womens"}


def load(path=RAIZ / "data" / "hillstrom.csv"):
    df = pd.read_csv(path)
    df["arm"] = df["segment"].map(ARMS)
    assert df["arm"].notna().all()
    return df


def features(df):
    # only pre-treatment columns: visit, conversion and spend are outcomes
    x = df[["recency", "history", "mens", "womens", "newbie"]].astype(float).copy()
    for col, vals in {"zip_code": ["Rural", "Surburban", "Urban"],
                      "channel": ["Multichannel", "Phone", "Web"]}.items():
        assert set(df[col]) <= set(vals)
        for v in vals:
            x[f"{col}_{v}"] = (df[col] == v).astype(float)
    return x
