
import streamlit as st
import pandas as pd
from pathlib import Path

# Page configuration
st.set_page_config(
    page_title="Healthcare Analytics Dashboard",
    page_icon="🏥",
    layout="wide"
)

# Dashboard title
st.title("🏥 Healthcare Analytics Dashboard")
st.subheader("Healthcare Data Analysis | 2015–2023")

# Dataset location
DATA_PATH = Path(__file__).parent / "data" / "healthcare_cleaned.csv"

# Load dataset
@st.cache_data
def load_data():
    return pd.read_csv(DATA_PATH)

# Check and load dataset
if DATA_PATH.exists():

    df = load_data()

    st.success("Healthcare dataset loaded successfully!")

    # Dataset information
    st.header("Dataset Overview")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric("Total Records", f"{len(df):,}")

    with col2:
        st.metric("Total Columns", len(df.columns))

    with col3:
        st.metric(
            "Year Range",
            f"{int(df['YearStart'].min())}–{int(df['YearStart'].max())}"
        )

    # Dataset preview
    st.header("Healthcare Dataset Preview")

    st.dataframe(df.head(10), use_container_width=True)

else:
    st.error("Dataset file not found. Please check the data folder.")

