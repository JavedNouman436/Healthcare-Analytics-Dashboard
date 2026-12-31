
"""Data loading, cleaning and sidebar filters."""

from pathlib import Path
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).parent


def find_csv():
    """Find the compressed cleaned dataset first."""

    cleaned_zip = ROOT / "data" / "healthcare_cleaned.csv.zip"
    cleaned_csv = ROOT / "data" / "healthcare_cleaned.csv"

    if cleaned_zip.exists():
        return cleaned_zip

    if cleaned_csv.exists():
        return cleaned_csv

    files = [
        f for f in ROOT.rglob("*.csv")
        if "missing_values_report" not in f.name.lower()
    ]

    return max(files, key=lambda f: f.stat().st_size) if files else None


@st.cache_data(show_spinner="Loading healthcare dataset...")
def load(path):
    """Load and clean healthcare data."""

    path = Path(path)

    if path.suffix.lower() == ".zip":
        df = pd.read_csv(path, compression="zip", low_memory=False)
    else:
        df = pd.read_csv(path, low_memory=False)

    report = {
        "Rows before cleaning": len(df),
        "Columns before cleaning": df.shape[1]
    }

    # Remove duplicate records
    before = len(df)
    df = df.drop_duplicates()
    report["Duplicates removed"] = before - len(df)

    # Remove completely empty columns
    before = df.shape[1]
    df = df.dropna(axis=1, how="all")
    report["Empty columns removed"] = before - df.shape[1]

    # Clean text columns
    for col in df.select_dtypes(include=["object", "string"]).columns:
        df[col] = df[col].str.strip()

    # Convert numeric columns
    for col in [
        "DataValue",
        "LowConfidenceLimit",
        "HighConfidenceLimit",
        "YearStart"
    ]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # Remove rows without DataValue
    if "DataValue" in df.columns:
        before = len(df)
        df = df.dropna(subset=["DataValue"])
        report["Rows without DataValue removed"] = before - len(df)

    # Fill missing category values
    for col in [
        "DataValueType",
        "StratificationCategory1",
        "Stratification1"
    ]:
        if col in df.columns:
            df[col] = df[col].fillna("Unknown")

    report["Rows after cleaning"] = len(df)

    return df, report


def apply_filters(df):

    n = st.session_state.setdefault("reset", 0)
    side = st.sidebar

    def reset():
        st.session_state["reset"] += 1

    side.button("Reset all filters", on_click=reset)

    # Indicator filters
    side.header("Indicator")

    for col, label in [
        ("Topic", "Topic"),
        ("Question", "Question"),
        ("DataValueType", "Value type")
    ]:
        if col in df.columns:
            choices = sorted(df[col].dropna().unique().tolist())

            if choices:
                choice = side.selectbox(
                    label,
                    choices,
                    key=f"{col}{n}"
                )
                df = df[df[col] == choice]

    # Other filters
    side.header("Filters")

    if "YearStart" in df.columns and not df.empty:
        years = df["YearStart"].dropna()

        if not years.empty:
            lo, hi = int(years.min()), int(years.max())

            if lo < hi:
                a, b = side.slider(
                    "Year range",
                    lo,
                    hi,
                    (lo, hi),
                    key=f"year{n}"
                )
                df = df[df["YearStart"].between(a, b)]

    if "StratificationCategory1" in df.columns:
        categories = sorted(df["StratificationCategory1"].dropna().unique())

        cat = side.multiselect(
            "Category (empty = all)",
            categories,
            key=f"cat{n}"
        )

        if cat:
            df = df[df["StratificationCategory1"].isin(cat)]

    if "LocationDesc" in df.columns:
        states = sorted(df["LocationDesc"].dropna().unique())

        selected_states = side.multiselect(
            "States (empty = all)",
            states,
            key=f"states{n}"
        )

        if selected_states:
            df = df[df["LocationDesc"].isin(selected_states)]

    if "DataValue" in df.columns and not df.empty:
        lo = float(df["DataValue"].min())
        hi = float(df["DataValue"].max())

        if lo < hi:
            a, b = side.slider(
                "Value range",
                lo,
                hi,
                (lo, hi),
                key=f"value{n}"
            )
            df = df[df["DataValue"].between(a, b)]

    word = side.text_input(
        "Search state or group",
        key=f"search{n}"
    )

    if word:
        location = (
            df["LocationDesc"].fillna("").astype(str)
            if "LocationDesc" in df.columns
            else ""
        )

        group = (
            df["Stratification1"].fillna("").astype(str)
            if "Stratification1" in df.columns
            else ""
        )

        if isinstance(location, pd.Series):
            text = location + " " + group
            df = df[text.str.contains(word, case=False, regex=False)]

    # Confidence interval width
    if (
        "HighConfidenceLimit" in df.columns
        and "LowConfidenceLimit" in df.columns
    ):
        df = df.assign(
            IntervalWidth=(
                df["HighConfidenceLimit"]
                - df["LowConfidenceLimit"]
            )
        )
    else:
        df = df.assign(IntervalWidth=np.nan)

    return df

