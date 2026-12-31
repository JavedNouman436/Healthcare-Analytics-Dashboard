
"""Healthcare dataset loading, cleaning and sidebar filters."""

from pathlib import Path
import zipfile

import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent


# --------------------------------------------------
# 1. FIND DATASET
# --------------------------------------------------

def find_csv():
    """Find the cleaned ZIP dataset or a CSV fallback."""

    data_folder = ROOT / "data"

    preferred_files = [
        data_folder / "healthcare_cleaned.csv.zip",
        data_folder / "healthcare_cleaned.zip",
        data_folder / "healthcare_cleaned.csv",
    ]

    for file_path in preferred_files:
        if file_path.exists():
            return file_path

    if data_folder.exists():
        csv_files = [
            file for file in data_folder.rglob("*.csv")
            if "missing_values_report" not in file.name.lower()
        ]

        if csv_files:
            return max(csv_files, key=lambda file: file.stat().st_size)

    return None


# --------------------------------------------------
# 2. LOAD AND CLEAN DATA
# --------------------------------------------------

@st.cache_data(show_spinner="Loading healthcare dataset...")
def load(path):

    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"Dataset not found: {path}")

    if path.suffix.lower() == ".zip":

        with zipfile.ZipFile(path, "r") as archive:
            csv_files = [
                name for name in archive.namelist()
                if name.lower().endswith(".csv")
                and not name.startswith("__MACOSX/")
            ]

            if not csv_files:
                raise ValueError("ZIP file does not contain a CSV file.")

            # Read the first CSV file inside the ZIP.
            with archive.open(csv_files[0]) as file:
                df = pd.read_csv(file, low_memory=False)

    else:
        df = pd.read_csv(path, low_memory=False)

    report = {}

    report["Rows before cleaning"] = len(df)
    report["Columns before cleaning"] = df.shape[1]

    # Remove duplicate rows.
    old_rows = len(df)
    df = df.drop_duplicates()
    report["Duplicates removed"] = old_rows - len(df)

    # Remove completely empty columns.
    old_columns = df.shape[1]
    df = df.dropna(axis=1, how="all")
    report["Empty columns removed"] = old_columns - df.shape[1]

    # Clean text columns.
    text_columns = df.select_dtypes(
        include=["object", "string"]
    ).columns

    for column in text_columns:
        df[column] = df[column].str.strip()

    # Convert numerical columns.
    numeric_columns = [
        "DataValue",
        "DataValueAlt",
        "LowConfidenceLimit",
        "HighConfidenceLimit",
        "YearStart",
        "YearEnd"
    ]

    for column in numeric_columns:
        if column in df.columns:
            df[column] = pd.to_numeric(
                df[column],
                errors="coerce"
            )

    # Remove records without DataValue.
    if "DataValue" in df.columns:
        old_rows = len(df)
        df = df.dropna(subset=["DataValue"])
        report["Rows without DataValue removed"] = old_rows - len(df)

    # Fill missing categorical values.
    category_columns = [
        "DataValueType",
        "StratificationCategory1",
        "Stratification1"
    ]

    for column in category_columns:
        if column in df.columns:
            df[column] = df[column].fillna("Unknown")

    report["Rows after cleaning"] = len(df)
    report["Columns after cleaning"] = df.shape[1]

    return df, report


# --------------------------------------------------
# 3. SIDEBAR FILTERS
# --------------------------------------------------

def apply_filters(df):

    df = df.copy()

    # Reset mechanism.
    reset_number = st.session_state.setdefault("reset", 0)

    def reset_filters():
        st.session_state["reset"] += 1

    st.sidebar.button(
        "Reset all filters",
        on_click=reset_filters
    )

    st.sidebar.header("Indicator")

    # Topic filter.
    if "Topic" in df.columns:
        choices = sorted(
            df["Topic"].dropna().unique().tolist()
        )

        if choices:
            selected = st.sidebar.selectbox(
                "Topic",
                choices,
                key=f"topic_{reset_number}"
            )
            df = df[df["Topic"] == selected]

    # Question filter.
    if "Question" in df.columns:
        choices = sorted(
            df["Question"].dropna().unique().tolist()
        )

        if choices:
            selected = st.sidebar.selectbox(
                "Question",
                choices,
                key=f"question_{reset_number}"
            )
            df = df[df["Question"] == selected]

    # Data value type filter.
    if "DataValueType" in df.columns:
        choices = sorted(
            df["DataValueType"].dropna().unique().tolist()
        )

        if choices:
            selected = st.sidebar.selectbox(
                "Value type",
                choices,
                key=f"value_type_{reset_number}"
            )
            df = df[df["DataValueType"] == selected]

    st.sidebar.header("Filters")

    # Year range filter.
    if "YearStart" in df.columns and not df.empty:

        years = df["YearStart"].dropna()

        if not years.empty:

            low_year = int(years.min())
            high_year = int(years.max())

            if low_year < high_year:

                selected_years = st.sidebar.slider(
                    "Year range",
                    min_value=low_year,
                    max_value=high_year,
                    value=(low_year, high_year),
                    key=f"year_{reset_number}"
                )

                df = df[
                    df["YearStart"].between(
                        selected_years[0],
                        selected_years[1]
                    )
                ]

    # Category filter.
    if "StratificationCategory1" in df.columns:

        categories = sorted(
            df["StratificationCategory1"].dropna().unique().tolist()
        )

        selected_categories = st.sidebar.multiselect(
            "Category (empty = all)",
            categories,
            key=f"category_{reset_number}"
        )

        if selected_categories:
            df = df[
                df["StratificationCategory1"].isin(
                    selected_categories
                )
            ]

    # State filter.
    if "LocationDesc" in df.columns:

        states = sorted(
            df["LocationDesc"].dropna().unique().tolist()
        )

        selected_states = st.sidebar.multiselect(
            "States (empty = all)",
            states,
            key=f"states_{reset_number}"
        )

        if selected_states:
            df = df[
                df["LocationDesc"].isin(selected_states)
            ]

    # Data value range filter.
    if "DataValue" in df.columns and not df.empty:

        minimum = float(df["DataValue"].min())
        maximum = float(df["DataValue"].max())

        if minimum < maximum:

            selected_values = st.sidebar.slider(
                "Value range",
                min_value=minimum,
                max_value=maximum,
                value=(minimum, maximum),
                key=f"data_value_{reset_number}"
            )

            df = df[
                df["DataValue"].between(
                    selected_values[0],
                    selected_values[1]
                )
            ]

    # Search state or group.
    search = st.sidebar.text_input(
        "Search state or group",
        key=f"search_{reset_number}"
    )

    if search:

        location = (
            df["LocationDesc"].fillna("").astype(str)
            if "LocationDesc" in df.columns
            else pd.Series("", index=df.index)
        )

        group = (
            df["Stratification1"].fillna("").astype(str)
            if "Stratification1" in df.columns
            else pd.Series("", index=df.index)
        )

        search_text = location + " " + group

        df = df[
            search_text.str.contains(
                search,
                case=False,
                regex=False
            )
        ]

    # Confidence interval width.
    if (
        "HighConfidenceLimit" in df.columns
        and "LowConfidenceLimit" in df.columns
    ):

        df["IntervalWidth"] = (
            df["HighConfidenceLimit"]
            - df["LowConfidenceLimit"]
        )

    else:
        df["IntervalWidth"] = np.nan

    return df
