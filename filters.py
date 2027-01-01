

"""Healthcare EDA Dashboard: efficient data loading, cleaning and filters."""

from pathlib import Path
import zipfile

import numpy as np
import pandas as pd
import streamlit as st


ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"


def find_csv():
    """Find the cleaned healthcare dataset."""

    preferred_names = [
        "healthcare_cleaned.csv.zip",
        "healthcare_cleaned.zip",
        "healthcare_cleaned.csv",
    ]

    for name in preferred_names:
        candidate = DATA_DIR / name
        if candidate.is_file():
            return candidate

    if not DATA_DIR.exists():
        return None

    for file in DATA_DIR.rglob("*"):
        if (
            file.is_file()
            and file.suffix.lower() in [".zip", ".csv"]
            and "healthcare_cleaned" in file.name.lower()
        ):
            return file

    return None


@st.cache_data(max_entries=1, show_spinner="Loading healthcare dataset...")
def load(path, modified_time=None):
    """Load and clean the healthcare dataset."""

    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"Dataset file does not exist: {path}")

    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path, "r") as archive:
            csv_files = [
                name for name in archive.namelist()
                if name.lower().endswith(".csv")
                and not name.startswith("__MACOSX/")
            ]

            if not csv_files:
                raise ValueError("ZIP archive does not contain a CSV file.")

            selected_file = next(
                (
                    name for name in csv_files
                    if Path(name).name.lower() == "healthcare_cleaned.csv"
                ),
                csv_files[0]
            )

            with archive.open(selected_file) as file:
                df = pd.read_csv(file, low_memory=True)

    else:
        df = pd.read_csv(path, low_memory=True)

    report = {}

    report["Rows before cleaning"] = len(df)
    report["Columns before cleaning"] = df.shape[1]

    old_rows = len(df)
    df = df.drop_duplicates()
    report["Duplicates removed"] = old_rows - len(df)

    old_columns = df.shape[1]
    df = df.dropna(axis=1, how="all")
    report["Empty columns removed"] = old_columns - len(df.columns)

    text_columns = df.select_dtypes(
        include=["object", "string"]
    ).columns

    for column in text_columns:
        df[column] = df[column].str.strip()

    numeric_columns = [
        "DataValue",
        "DataValueAlt",
        "LowConfidenceLimit",
        "HighConfidenceLimit",
        "YearStart",
        "YearEnd",
    ]

    for column in numeric_columns:
        if column in df.columns:
            df[column] = pd.to_numeric(
                df[column].astype("string").str.replace(
                    ",", "", regex=False
                ),
                errors="coerce"
            )

    if "DataValue" in df.columns:
        old_rows = len(df)
        df = df.dropna(subset=["DataValue"])
        report["Rows without DataValue removed"] = old_rows - len(df)

    category_columns = [
        "DataValueType",
        "StratificationCategory1",
        "Stratification1",
    ]

    for column in category_columns:
        if column in df.columns:
            df[column] = df[column].fillna("Unknown")

    report["Rows after cleaning"] = len(df)
    report["Columns after cleaning"] = len(df.columns)

    return df, report




def apply_filters(df):
    """Apply cascading sidebar filters without incompatible selections."""

    reset_number = st.session_state.setdefault("reset", 0)

    def reset_filters():
        st.session_state["reset"] += 1

    st.sidebar.button(
        "Reset all filters",
        on_click=reset_filters
    )

    mask = np.ones(len(df), dtype=bool)

    def current_data():
        return df.loc[mask]

    def apply_selection(column, selected):
        nonlocal mask
        mask &= df[column].eq(selected).fillna(False).to_numpy()

    # INDICATOR FILTERS: cascading dropdowns
    st.sidebar.header("Indicator")

    indicator_filters = [
        ("Topic", "Topic"),
        ("Question", "Question"),
        ("DataValueType", "Value type"),
    ]

    for column, label in indicator_filters:
        if column not in df.columns:
            continue

        available = current_data()[column].dropna().unique().tolist()
        choices = sorted(available, key=str)

        if choices:
            selected = st.sidebar.selectbox(
                label,
                choices,
                key=f"{column}_{reset_number}"
            )
            apply_selection(column, selected)

    # OTHER FILTERS
    st.sidebar.header("Filters")

    if "YearStart" in df.columns:
        years = pd.to_numeric(
            current_data()["YearStart"],
            errors="coerce"
        ).dropna()

        if not years.empty:
            low_year = int(years.min())
            high_year = int(years.max())

            if low_year < high_year:
                year_range = st.sidebar.slider(
                    "Year range",
                    low_year,
                    high_year,
                    (low_year, high_year),
                    key=f"year_{reset_number}"
                )

                mask &= pd.to_numeric(
                    df["YearStart"],
                    errors="coerce"
                ).between(*year_range).fillna(False).to_numpy()

    if "StratificationCategory1" in df.columns:
        categories = sorted(
            current_data()["StratificationCategory1"]
            .dropna().unique().tolist(),
            key=str
        )

        selected_categories = st.sidebar.multiselect(
            "Category (empty = all)",
            categories,
            key=f"category_{reset_number}"
        )

        if selected_categories:
            mask &= df["StratificationCategory1"].isin(
                selected_categories
            ).to_numpy()

    if "LocationDesc" in df.columns:
        states = sorted(
            current_data()["LocationDesc"].dropna().unique().tolist(),
            key=str
        )

        selected_states = st.sidebar.multiselect(
            "States (empty = all)",
            states,
            key=f"states_{reset_number}"
        )

        if selected_states:
            mask &= df["LocationDesc"].isin(
                selected_states
            ).to_numpy()

    if "DataValue" in df.columns:
        values = pd.to_numeric(
            current_data()["DataValue"],
            errors="coerce"
        ).dropna()

        if not values.empty:
            min_value = float(values.min())
            max_value = float(values.max())

            if min_value < max_value:
                value_range = st.sidebar.slider(
                    "Value range",
                    min_value,
                    max_value,
                    (min_value, max_value),
                    key=f"value_{reset_number}"
                )

                mask &= pd.to_numeric(
                    df["DataValue"],
                    errors="coerce"
                ).between(*value_range).fillna(False).to_numpy()

    search_text = st.sidebar.text_input(
        "Search state or group",
        key=f"search_{reset_number}"
    )

    if search_text:
        searchable = pd.Series(
            "",
            index=df.index,
            dtype="object"
        )

        for column in ["LocationDesc", "Stratification1"]:
            if column in df.columns:
                searchable = (
                    searchable
                    + " "
                    + df[column].fillna("").astype(str)
                )

        mask &= searchable.str.contains(
            search_text,
            case=False,
            regex=False
        ).to_numpy()

    filtered_df = df.loc[mask].copy()

    if (
        "HighConfidenceLimit" in filtered_df.columns
        and "LowConfidenceLimit" in filtered_df.columns
    ):
        filtered_df["IntervalWidth"] = (
            filtered_df["HighConfidenceLimit"]
            - filtered_df["LowConfidenceLimit"]
        )
    else:
        filtered_df["IntervalWidth"] = np.nan

    st.sidebar.caption(
        f"{len(filtered_df):,} records match your filters."
    )

    return filtered_df
