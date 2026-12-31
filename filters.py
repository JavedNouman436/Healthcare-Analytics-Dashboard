"""Data loading, cleaning and sidebar filters."""
from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).parent


def find_csv():
    cleaned = ROOT / "data" / "healthcare_cleaned.csv.zip"

    if cleaned.exists():
        return cleaned

    files = [
        f for f in ROOT.rglob("*.csv")
        if "missing_values_report" not in f.name.lower()
    ]

    return max(files, key=lambda f: f.stat().st_size) if files else None

    return max(files, key=lambda f: f.stat().st_size) if files else None

@st.cache_data(show_spinner="Loading data...")
def load(path):
    report = {"Rows before": len(df), "Columns before": df.shape[1]}
    df = df.drop_duplicates()
    report["Duplicates removed"] = report["Rows before"] - len(df)
    df = df.dropna(axis=1, how="all")
    report["Empty columns removed"] = report["Columns before"] - df.shape[1]
    for c in df.select_dtypes(include=["object", "string"]):
        df[c] = df[c].str.strip()
    for c in ["DataValue", "LowConfidenceLimit", "HighConfidenceLimit"]:
        df[c] = pd.to_numeric(df[c], errors="coerce")
    report["Rows without DataValue removed"] = int(df["DataValue"].isna().sum())
    df = df.dropna(subset=["DataValue"])
    for c in ["DataValueType", "StratificationCategory1", "Stratification1"]:
        df[c] = df[c].fillna("Unknown")
    report["Rows after"] = len(df)
    return df, report


def apply_filters(df):
    n = st.session_state.setdefault("reset", 0)
    side = st.sidebar

    def reset():
        st.session_state["reset"] += 1

    side.button("Reset all filters", on_click=reset)
    side.header("Indicator")
    for col, label in [("Topic", "Topic"), ("Question", "Question"), ("DataValueType", "Value type")]:
        choice = side.selectbox(label, sorted(df[col].unique()), key=f"{col}{n}")
        df = df[df[col] == choice]

    side.header("Filters")
    lo, hi = int(df["YearStart"].min()), int(df["YearStart"].max())
    if lo < hi:
        a, b = side.slider("Year range", lo, hi, (lo, hi), key=f"year{n}{lo}{hi}")
        df = df[df["YearStart"].between(a, b)]
    cat = side.multiselect("Category (empty = all)", sorted(df["StratificationCategory1"].unique()), key=f"cat{n}")
    if cat:
        df = df[df["StratificationCategory1"].isin(cat)]
    states = side.multiselect("States (empty = all)", sorted(df["LocationDesc"].unique()), key=f"states{n}")
    if states:
        df = df[df["LocationDesc"].isin(states)]
    if len(df):
        lo, hi = float(df["DataValue"].min()), float(df["DataValue"].max())
        if lo < hi:
            a, b = side.slider("Value range", lo, hi, (lo, hi), key=f"value{n}{lo}{hi}")
            df = df[df["DataValue"].between(a, b)]
    word = side.text_input("Search state or group", key=f"search{n}")
    if word:
        text = df["LocationDesc"] + " " + df["Stratification1"]
        df = df[text.str.contains(word, case=False, regex=False)]
    return df.assign(IntervalWidth=np.subtract(df["HighConfidenceLimit"], df["LowConfidenceLim