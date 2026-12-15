
import os
from pathlib import Path

import pandas as pd
import streamlit as st
from dotenv import load_dotenv
from google import genai


# Project paths
BASE_DIR = Path(__file__).resolve().parent.parent

load_dotenv(BASE_DIR / ".env")

HISTORICAL_FILE = (
    BASE_DIR / "data" / "cleaned" /
    "TamilNadu_Electricity_Cleaned.csv"
)

FORECAST_FILE = (
    BASE_DIR / "data" / "processed" /
    "15_Day_Electricity_Forecast.csv"
)


@st.cache_data
def load_electricity_data():

    historical = pd.read_csv(HISTORICAL_FILE)
    forecast = pd.read_csv(FORECAST_FILE)

    historical["Date"] = pd.to_datetime(
        historical["Date"]
    )

    forecast["Date"] = pd.to_datetime(
        forecast["Date"]
    )

    historical = historical.sort_values("Date")
    forecast = forecast.sort_values("Date")

    return historical, forecast


def create_data_context():

    historical, forecast = load_electricity_data()

    average = historical["Energy Met (MU)"].mean()
    maximum = historical["Energy Met (MU)"].max()
    minimum = historical["Energy Met (MU)"].min()

    max_date = historical.loc[
        historical["Energy Met (MU)"].idxmax(), "Date"
    ].strftime("%d-%m-%Y")

    min_date = historical.loc[
        historical["Energy Met (MU)"].idxmin(), "Date"
    ].strftime("%d-%m-%Y")

    monthly_average = (
        historical.assign(
            Month=historical["Date"].dt.to_period("M").astype(str)
        )
        .groupby("Month")["Energy Met (MU)"]
        .mean()
        .round(2)
    )

    recent_data = historical.tail(10)[
        ["Date", "Energy Met (MU)", "Maximum Demand (MW)"]
    ].copy()

    recent_data["Date"] = recent_data["Date"].dt.strftime("%d-%m-%Y")

    forecast_data = forecast[
        ["Date", "Predicted Energy Met (MU)"]
    ].copy()

    forecast_data["Date"] = (
        forecast_data["Date"].dt.strftime("%d-%m-%Y")
    )

    context = f"""
    You are an Electricity Analytics AI Assistant.

    Answer questions using ONLY the electricity data below.
    Do not invent values or claim unsupported facts.
    If information is unavailable, clearly say so.
    Explain answers in simple English.
    Electricity consumption is measured in MU.

    HISTORICAL DATA SUMMARY

    Total historical records: {len(historical)}
    Data start date: {historical['Date'].min().date()}
    Data end date: {historical['Date'].max().date()}

    Average daily consumption: {average:.2f} MU
    Highest consumption: {maximum:.2f} MU
    Highest consumption date: {max_date}
    Lowest consumption: {minimum:.2f} MU
    Lowest consumption date: {min_date}

    MONTHLY AVERAGE CONSUMPTION:
    {monthly_average.to_string()}

    LAST 10 HISTORICAL RECORDS:
    {recent_data.to_string(index=False)}

    15-DAY ML FORECAST:
    {forecast_data.to_string(index=False)}

    IMPORTANT:
    The forecast values are model predictions, not actual consumption.
    Do not describe predicted values as actual values.
    """

    return context


def show_gemini_assistant():

    st.header("Gemini AI Electricity Assistant")

    st.write(
        "Ask questions about Tamil Nadu electricity "
        "consumption, historical trends and ML forecasts."
    )

    api_key = os.getenv("GEMINI_API_KEY")

    if not api_key:
        st.error(
            "Gemini API key not found. "
            "Please check your .env file."
        )
        return

    try:
        historical, forecast = load_electricity_data()
        data_context = create_data_context()

    except Exception as e:
        st.error(f"Unable to load electricity data: {e}")
        return

    st.success(
        f"Connected to electricity data: "
        f"{len(historical)} historical records and "
        f"{len(forecast)} forecast records."
    )

    if "gemini_messages" not in st.session_state:
        st.session_state.gemini_messages = []

    # Display previous conversation
    for message in st.session_state.gemini_messages:

        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # Suggested questions
    with st.expander("Example questions"):

        st.write("1. What is the average electricity consumption?")
        st.write("2. Which date recorded the highest consumption?")
        st.write("3. Explain the monthly electricity trend.")
        st.write("4. What is the predicted consumption for 15 days?")
        st.write("5. What is the highest predicted consumption?")
        st.write("6. Give me important insights from this dataset.")

    user_question = st.chat_input(
        "Ask something about electricity consumption..."
    )

    if user_question:

        st.session_state.gemini_messages.append(
            {
                "role": "user",
                "content": user_question
            }
        )

        with st.chat_message("user"):
            st.markdown(user_question)

        with st.chat_message("assistant"):

            with st.spinner("Gemini is analyzing your data..."):

                try:

                    client = genai.Client(api_key=api_key)

                    conversation = ""

                    for message in st.session_state.gemini_messages:

                        role = (
                            "User"
                            if message["role"] == "user"
                            else "Assistant"
                        )

                        conversation += (
                            f"\n{role}: {message['content']}\n"
                        )

                    prompt = f"""
                    {data_context}

                    CONVERSATION:
                    {conversation}

                    Answer the latest user question based on the data.
                    """

                    response = client.models.generate_content(
                        model="gemini-3.5-flash-lite",
                        contents=prompt
                    )

                    answer = response.text

                    if not answer:
                        answer = "Gemini did not return a text response."

                    st.markdown(answer)

                    st.session_state.gemini_messages.append(
                        {
                            "role": "assistant",
                            "content": answer
                        }
                    )

                except Exception as e:

                    st.error(f"Gemini API error: {e}")


    if st.button("Clear Chat"):
        st.session_state.gemini_messages = []
        st.rerun()
