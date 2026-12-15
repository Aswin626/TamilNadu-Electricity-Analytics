
import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

FORECAST_PATH = (
    BASE_DIR
    / "data"
    / "processed"
    / "15_Day_Electricity_Forecast.csv"
)

@st.cache_data
def load_forecast():

    df = pd.read_csv(FORECAST_PATH)

    df["Date"] = pd.to_datetime(df["Date"])

    return df


def show_forecasting():

    st.title("⚡ Electricity Demand Forecasting")

    df = load_forecast()

    # Forecast KPIs
    average = df["Predicted Energy Met (MU)"].mean()

    highest = df["Predicted Energy Met (MU)"].max()

    lowest = df["Predicted Energy Met (MU)"].min()

    highest_date = df.loc[
        df["Predicted Energy Met (MU)"].idxmax(), "Date"
    ]

    lowest_date = df.loc[
        df["Predicted Energy Met (MU)"].idxmin(), "Date"
    ]

    col1, col2, col3 = st.columns(3)

    col1.metric("Average Forecast", f"{average:.2f} MU")

    col2.metric("Highest Forecast", f"{highest:.2f} MU")

    col3.metric("Lowest Forecast", f"{lowest:.2f} MU")

    st.divider()

    # Forecast chart
    st.subheader("15-Day Electricity Consumption Forecast")

    fig = px.line(
        df,
        x="Date",
        y="Predicted Energy Met (MU)",
        markers=True,
        title="Predicted Electricity Consumption (MU)"
    )

    st.plotly_chart(fig, use_container_width=True)

    st.divider()

    # Highest and lowest dates
    col1, col2 = st.columns(2)

    col1.write("**Highest Consumption Date**")
    col1.write(highest_date.strftime("%d %B %Y"))

    col2.write("**Lowest Consumption Date**")
    col2.write(lowest_date.strftime("%d %B %Y"))

    st.divider()

    # Forecast table
    st.subheader("Forecast Results")

    display_df = df.copy()
    display_df["Date"] = display_df["Date"].dt.strftime("%d-%m-%Y")

    st.dataframe(
        display_df,
        use_container_width=True,
        hide_index=True
    )

    # Download
    csv = df.to_csv(index=False).encode("utf-8")

    st.download_button(
        label="Download Forecast CSV",
        data=csv,
        file_name="15_Day_Electricity_Forecast.csv",
        mime="text/csv"
    )
