"""Healthcare Analytics Dashboard - Streamlit application."""

import matplotlib.pyplot as plt
import streamlit as st

from charts import SECTIONS
from filters import apply_filters, find_csv, load


st.set_page_config(
    page_title="Healthcare Analytics Dashboard",
    page_icon="🏥",
    layout="wide",
)

st.title("Healthcare Analytics Dashboard")

st.write(
    "Explore chronic disease indicators across US states. "
    "Choose an indicator, then apply filters to explore the data."
)


# LOAD DATASET

path = find_csv()

if path is None:
    st.error("No healthcare dataset found inside the data folder.")
    st.stop()

try:
    data, report = load(str(path), path.stat().st_mtime)
except Exception as error:
    st.error(f"Unable to load the dataset: {error}")
    st.stop()

if data.empty:
    st.error("The dataset contains no usable records.")
    st.stop()


# SIDEBAR FILTERS

df = apply_filters(data)

if df.empty:
    st.warning(
        "No records match these filters. "
        "Change your filters or press Reset all filters."
    )
    st.stop()


# KPI CARDS

st.header("Key Performance Indicators")

k = st.columns(5)

k[0].metric("Records", f"{len(df):,}")
k[1].metric("Median value", f"{df['DataValue'].median():,.1f}")
k[2].metric("Highest value", f"{df['DataValue'].max():,.1f}")
k[3].metric("Lowest value", f"{df['DataValue'].min():,.1f}")
k[4].metric("Average value", f"{df['DataValue'].mean():,.1f}")


# DISPLAY ONE CHART SECTION AT A TIME

st.header("Data Visualizations")

section_name = st.selectbox(
    "Choose visualization section",
    list(SECTIONS.keys()),
)

chart_functions = SECTIONS[section_name]
columns = st.columns(2)

for index, chart_function in enumerate(chart_functions):
    with columns[index % 2]:
        fig = None

        try:
            fig = chart_function(df)
            fig.tight_layout()

            st.pyplot(
                fig,
                width="stretch",
                clear_figure=True,
            )

        except Exception as error:
            st.warning(
                f"Could not display "
                f"{chart_function.__name__}: {error}"
            )

        finally:
            if fig is not None:
                plt.close(fig)


# DATA CLEANING REPORT

with st.expander("Data Cleaning Report"):
    st.subheader("Dataset cleaning summary")

    report_rows = [
        {"Step": step, "Count": value}
        for step, value in report.items()
    ]

    st.dataframe(
        report_rows,
        hide_index=True,
        width="stretch",
    )


# FILTERED DATA PREVIEW

with st.expander("Filtered Data Preview"):
    st.write(
        f"Showing up to 100 rows from {len(df):,} filtered records."
    )

    st.dataframe(
        df.head(100),
        width="stretch",
        height=400,
    )


# FOOTER

st.divider()

st.caption(
    "Healthcare Analytics Dashboard | "
    "Exploratory Data Analysis Project"
)