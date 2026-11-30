import streamlit as st
import pandas as pd

st.set_page_config(
    page_title="StrokeDQ",
    layout="wide"
)

st.title("Stroke Data Quality Dashboard")

uploaded_file = st.file_uploader(
    "Upload dataset", type=["csv"]
)

if uploaded_file is not None:
    df = pd.read_csv(uploaded_file)

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Records", len(df))
    col2.metric("Total Features", len(df.columns))
    col3.metric("Missing Values", int(df.isna().sum().sum()))

    st.subheader("Data Preview")
    st.dataframe(df)