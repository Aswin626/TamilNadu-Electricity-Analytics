
import streamlit as st
import pandas as pd
import plotly.express as px
from pathlib import Path

# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = (
    BASE_DIR
    / "data"
    / "cleaned"
    / "TamilNadu_Electricity_Cleaned.csv"
)

@st.cache_data
def load_data():
    df = pd.read_csv(DATA_PATH)
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date")
    return df

def show_dashboard():

    st.title("⚡ Tamil Nadu Electricity Dashboard")

    df = load_data()

    st.subheader("Historical Electricity Consumption")

    # Date filter
    min_date = df["Date"].min().date()
    max_date = df["Date"].max().date()

    date_range = st.date_input(
        "Select Date Range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date
    )

    if isinstance(date_range, tuple) and len(date_range) == 2:
        start_date, end_date = date_range

        filtered_df = df[
            (df["Date"].dt.date >= start_date)
            & (df["Date"].dt.date <= end_date)
        ]
    else:
        filtered_df = df.copy()

    if filtered_df.empty:
        st.warning("No data available for this date range.")
        return

    # KPIs
    total_records = len(filtered_df)
    average_consumption = filtered_df["Energy Met (MU)"].mean()
    maximum_consumption = filtered_df["Energy Met (MU)"].max()
    minimum_consumption = filtered_df["Energy Met (MU)"].min()

    col1, col2, col3, col4 = st.columns(4)

    col1.metric("Total Records", f"{total_records}")
    col2.metric("Average Consumption", f"{average_consumption:.2f} MU")
    col3.metric("Maximum Consumption", f"{maximum_consumption:.2f} MU")
    col4.metric("Minimum Consumption", f"{minimum_consumption:.2f} MU")

    st.divider()

    # Daily consumption
    st.subheader("Daily Electricity Consumption")

    daily_chart = px.line(
        filtered_df,
        x="Date",
        y="Energy Met (MU)",
        title="Daily Energy Met (MU)",
        markers=True
    )

    st.plotly_chart(daily_chart, use_container_width=True)

    # Monthly average
    st.subheader("Monthly Average Electricity Consumption")

    monthly_df = filtered_df.copy()
    monthly_df["Month"] = monthly_df["Date"].dt.to_period("M").astype(str)

    monthly_avg = (
        monthly_df.groupby("Month")["Energy Met (MU)"]
        .mean()
        .reset_index()
    )

    monthly_chart = px.bar(
        monthly_avg,
        x="Month",
        y="Energy Met (MU)",
        title="Monthly Average Energy Met (MU)"
    )

    st.plotly_chart(monthly_chart, use_container_width=True)

    # Maximum demand
    st.subheader("Maximum Electricity Demand")

    demand_chart = px.line(
        filtered_df,
        x="Date",
        y="Maximum Demand (MW)",
        title="Daily Maximum Demand (MW)",
        markers=True
    )

    st.plotly_chart(demand_chart, use_container_width=True)

    # Data table
    st.subheader("Electricity Data Records")

    st.dataframe(
        filtered_df,
        use_container_width=True,
        hide_index=True
    )
