
import matplotlib.pyplot as plt
import streamlit as st

from charts import SECTIONS
from filters import apply_filters, find_csv, load

st.set_page_config(
    page_title="Healthcare Analytics Dashboard",
    layout="wide"
)

st.title("Healthcare Analytics Dashboard")
st.write(
    "Explore chronic disease indicators across US states. "
    "Choose an indicator, then filter."
)

path = find_csv()

if path is None:
    st.error("No CSV file found inside this project folder.")
    st.stop()

data, report = load(str(path))

if data.empty:
    st.error("The dataset contains no usable records.")
    st.stop()

df = apply_filters(data)

if df.empty:
    st.warning("No records match these filters. Change them or press Reset.")
    st.stop()

k = st.columns(5)
k[0].metric("Records", f"{len(df):,}")
k[1].metric("Median value", f"{df['DataValue'].median():,.1f}")
k[2].metric("Highest value", f"{df['DataValue'].max():,.1f}")
k[3].metric("Lowest value", f"{df['DataValue'].min():,.1f}")
k[4].metric("Average value", f"{df['DataValue'].mean():,.1f}")

for name, functions in SECTIONS.items():
    st.header(name)
    cols = st.columns(2)

    for i, make in enumerate(functions):
        fig = make(df)
        fig.tight_layout()
        cols[i % 2].pyplot(fig)
        plt.close(fig)

with st.expander("Data cleaning report"):
    st.table({
        "Step": list(report),
        "Count": list(report.values())
    })

with st.expander("Filtered data preview"):
    st.dataframe(df.head(100), use_container_width=True)


