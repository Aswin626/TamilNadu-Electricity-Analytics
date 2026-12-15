from gemini_assistant import show_gemini_assistant
import streamlit as st
from dashboard import show_dashboard
from forecasting import show_forecasting

st.set_page_config(
    page_title="Tamil Nadu Electricity Analytics",
    page_icon="⚡",
    layout="wide"
)

st.title("⚡ Tamil Nadu Electricity Analytics")
st.subheader(
    "AI-Powered Electricity Consumption Analysis and Forecasting"
)

st.sidebar.title("Navigation")

page = st.sidebar.radio(
    "Select a Page",
    [
        "Home",
        "Electricity Dashboard",
        "ML Forecasting",
        "Gemini AI Assistant"
    ]
)

if page == "Home":

    st.header("Project Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric("Historical Records", "470")
    col2.metric("Forecast Period", "15 Days")
    col3.metric("Selected ML Model", "Linear Regression")

    st.info(
        "This platform analyzes Tamil Nadu electricity "
        "consumption and predicts future electricity demand."
    )

elif page == "Electricity Dashboard":

    show_dashboard()

elif page == "ML Forecasting":

    show_forecasting()

elif page == "Gemini AI Assistant":

    show_gemini_assistant()

st.divider()

st.caption(
    "Tamil Nadu Electricity Analytics | "
    "Python | DuckDB | Scikit-learn | Gemini AI | Streamlit"
)
