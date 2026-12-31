
"""Healthcare EDA Dashboard: Data loading, cleaning and filters."""

from pathlib import Path
import zipfile

import numpy as np
import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"


# ==================================================
# 1. FIND DATASET
# ==================================================

def find_csv():
    """Find the cleaned healthcare dataset."""

    preferred_names = [
        "healthcare_cleaned.csv.zip",
        "healthcare_cleaned.zip",
        "healthcare_cleaned.csv",
    ]

    # Check the expected data directory first.
    for name in preferred_names:
        candidate = DATA_DIR / name

        if candidate.is_file():
            return candidate

    # Search the complete project directory.
    if not DATA_DIR.exists():
        return None

    files = list(DATA_DIR.rglob("*"))

    # Prefer the cleaned ZIP dataset.
    for file in files:
        if (
            file.is_file()
            and file.suffix.lower() == ".zip"
            and "healthcare_cleaned" in file.name.lower()
        ):
            return file

    # Prefer the cleaned CSV dataset.
    for file in files:
        if (
            file.is_file()
            and file.suffix.lower() == ".csv"
            and "healthcare_cleaned" in file.name.lower()
        ):
            return file

    # Fall back to another CSV.
    csv_files = [
        file for file in files
        if file.is_file()
        and file.suffix.lower() == ".csv"
        and "missing_values_report" not in file.name.lower()
    ]

    return (
        max(csv_files, key=lambda file: file.stat().st_size)
        if csv_files else None
    )


# ==================================================
# 2. LOAD AND CLEAN DATA
# ==================================================

@st.cache_data(show_spinner="Loading healthcare dataset...")
def load(path):

    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset file does not exist: {path}"
        )

    # Load ZIP dataset.
    if zipfile.is_zipfile(path):

        with zipfile.ZipFile(path, "r") as archive:

            csv_files = [
                name for name in archive.namelist()
                if name.lower().endswith(".csv")
                and not name.startswith("__MACOSX/")
            ]

            if not csv_files:
                raise ValueError(
                    "The ZIP archive does not contain a CSV file."
                )

            # Prefer healthcare_cleaned.csv inside the ZIP.
            selected_file = next(
                (
                    name for name in csv_files
                    if Path(name).name.lower() == "healthcare_cleaned.csv"
                ),
                csv_files[0]
            )

            with archive.open(selected_file) as file:
                df = pd.read_csv(file, low_memory=False)

    else:
        df = pd.read_csv(path, low_memory=False)

    report = {}

    report["Rows before cleaning"] = len(df)
    report["Columns before cleaning"] = df.shape[1]

    # Remove duplicate records.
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

    # Convert important numerical columns.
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

        report["Rows without DataValue removed"] = (
            old_rows - len(df)
        )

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


# ==================================================
# 3. APPLY SIDEBAR FILTERS
# ==================================================

def apply_filters(df):

    df = df.copy()

    reset_number = st.session_state.setdefault("reset", 0)

    def reset_filters():
        st.session_state["reset"] += 1

    st.sidebar.button(
        "Reset all filters",
        on_click=reset_filters
    )

    # ----------------------------------------------
    # Indicator filters
    # ----------------------------------------------

    st.sidebar.header("Indicator")

    indicator_filters = [
        ("Topic", "Topic"),
        ("Question", "Question"),
        ("DataValueType", "Value type")
    ]

    for column, label in indicator_filters:

        if column not in df.columns:
            continue

        choices = sorted(
            df[column].dropna().unique().tolist()
        )

        if choices:

            selected = st.sidebar.selectbox(
                label,
                choices,
                key=f"{column}_{reset_number}"
            )

            df = df[df[column] == selected]

    # ----------------------------------------------
    # Other filters
    # ----------------------------------------------

    st.sidebar.header("Filters")

    # Year range.
    if "YearStart" in df.columns and not df.empty:

        years = df["YearStart"].dropna()

        if not years.empty:

            low_year = int(years.min())
            high_year = int(years.max())

            if low_year < high_year:

                year_range = st.sidebar.slider(
                    "Year range",
                    min_value=low_year,
                    max_value=high_year,
                    value=(low_year, high_year),
                    key=f"year_{reset_number}"
                )

                df = df[
                    df["YearStart"].between(
                        year_range[0],
                        year_range[1]
                    )
                ]

    # Category filter.
    if "StratificationCategory1" in df.columns:

        categories = sorted(
            df["StratificationCategory1"]
            .dropna()
            .unique()
            .tolist()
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

    # Data value range.
    if "DataValue" in df.columns and not df.empty:

        min_value = float(df["DataValue"].min())
        max_value = float(df["DataValue"].max())

        if min_value < max_value:

            value_range = st.sidebar.slider(
                "Value range",
                min_value=min_value,
                max_value=max_value,
                value=(min_value, max_value),
                key=f"value_{reset_number}"
            )

            df = df[
                df["DataValue"].between(
                    value_range[0],
                    value_range[1]
                )
            ]

    # Search state or group.
    search_text = st.sidebar.text_input(
        "Search state or group",
        key=f"search_{reset_number}"
    )

    if search_text:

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

        searchable = location + " " + group

        df = df[
            searchable.str.contains(
                search_text,
                case=False,
                regex=False
            )
        ]

    # ----------------------------------------------
    # Confidence interval width
    # ----------------------------------------------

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
