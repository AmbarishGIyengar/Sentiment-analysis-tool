"""
Stock Sentiment Analysis Kiosk Mode

A version of the app for wall displays, with no controls.
Run with: NEWS_API_KEY=... KIOSK_TICKER=AAPL streamlit run kiosk.py
"""

import os
from datetime import datetime

import plotly.graph_objects as go
import streamlit as st

from stock_sentiment_analysis import NewsError, StockSentimentAnalyzer, label_for

TICKER = os.getenv("KIOSK_TICKER", "AAPL")
NEWS_QUERY = os.getenv("KIOSK_NEWS_QUERY")
REFRESH_SECONDS = 300
COLORS = {"Positive": "#4CAF50", "Negative": "#F44336", "Neutral": "#FFC107", "No data": "#9E9E9E"}
ICONS = {"Positive": "🟢", "Negative": "🔴", "Neutral": "⚪"}

st.set_page_config(page_title="Stock Sentiment Kiosk", page_icon="📈", layout="wide",
                   initial_sidebar_state="collapsed")
st.markdown("""
<style>
    #MainMenu, header, footer {visibility: hidden;}
    .stApp {background-color: #000000;}
    .stApp h1, .stApp h2, .stApp h3, .stApp p {color: white; text-align: center;}
</style>
""", unsafe_allow_html=True)


@st.fragment(run_every=REFRESH_SECONDS)
def dashboard():
    analyzer = StockSentimentAnalyzer(TICKER)
    prices = analyzer.fetch_stock_data("1d", "5m")
    error = None
    try:
        news = analyzer.fetch_news_sentiment(query=NEWS_QUERY)
    except NewsError as e:
        news, error = [], str(e)
    summary = analyzer.summarize(news)

    st.title(analyzer.ticker)
    st.write(f"Last updated: {datetime.now():%Y-%m-%d %H:%M:%S}")
    left, right = st.columns([3, 1])
    with left:
        if prices.empty:
            st.write("No price data available")
        else:
            fig = go.Figure(go.Scatter(x=prices.index, y=prices["Close"], mode="lines",
                                       line=dict(color="#1E88E5", width=3)))
            fig.update_layout(height=500, margin=dict(l=0, r=0, t=10, b=0),
                              paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                              font=dict(color="white"), yaxis_title="Price (local currency)")
            st.plotly_chart(fig, theme=None)
    with right:
        label = summary["sentiment_label"]
        score = f"{summary['overall_sentiment']:+.2f}" if news else ""
        st.markdown(f"<h1 style='color: {COLORS[label]};'>{label}<br>{score}</h1>", unsafe_allow_html=True)
        if error:
            st.error(error)
        for article in news[:3]:
            st.text(f"{ICONS[label_for(article['compound_score'])]} {article['title']}")


dashboard()
