"""
Stock Sentiment Analysis Interactive App

Run with: streamlit run app.py
"""

from datetime import datetime

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from stock_sentiment_analysis import VALID_INTERVALS, NewsError, StockSentimentAnalyzer, label_for

REFRESH_SECONDS = 300
PERIODS = {
    "1 Day": "1d",
    "5 Days": "5d",
    "1 Month": "1mo",
    "3 Months": "3mo",
    "6 Months": "6mo",
    "1 Year": "1y",
}
ICONS = {"Positive": "🟢", "Negative": "🔴", "Neutral": "⚪"}

st.set_page_config(page_title="Stock Sentiment Analyzer", page_icon="📈", layout="wide")
st.title("Stock Sentiment Analyzer")
st.write("Recent news headlines for a stock, scored with FinBERT and shown next to its price.")

with st.sidebar:
    st.header("Settings")
    ticker = st.text_input("Stock ticker symbol", "AAPL").strip().upper()
    query = st.text_input("News search words", placeholder="Defaults to the ticker",
                          help="A company name usually finds more relevant news than a ticker.")
    period = PERIODS[st.selectbox("Time period", list(PERIODS))]
    interval = st.selectbox("Interval", VALID_INTERVALS[period])
    news_api_key = st.text_input("NewsAPI key", type="password",
                                 help="Leave blank to use the NEWS_API_KEY environment variable.")
    use_sample = st.checkbox("Use made-up sample headlines (no key needed)")
    analyze = st.button("Analyze sentiment", type="primary", disabled=not ticker)
    auto_refresh = st.checkbox("Refresh every 5 minutes")


def run_analysis():
    analyzer = StockSentimentAnalyzer(ticker)
    result = {"ticker": ticker, "period": period, "interval": interval, "sample": use_sample,
              "news": [], "error": None, "time": datetime.now()}
    with st.spinner(f"Fetching prices for {ticker}..."):
        result["prices"] = analyzer.fetch_stock_data(period, interval)
    with st.spinner("Scoring headlines with FinBERT (the first run downloads the model)..."):
        try:
            result["news"] = (analyzer.sample_news() if use_sample
                              else analyzer.fetch_news_sentiment(news_api_key, query))
        except NewsError as e:
            result["error"] = str(e)
    result["summary"] = analyzer.summarize(result["news"])
    st.session_state.result = result


def show(result):
    if result["sample"]:
        st.warning("These headlines are made up for demonstration. They are not real news.")
    if result["error"]:
        st.error(result["error"])

    left, right = st.columns([2, 1])
    with left:
        st.subheader(f"{result['ticker']} price")
        prices = result["prices"]
        if prices.empty:
            st.info("Yahoo Finance returned no prices for this ticker.")
        else:
            fig = go.Figure(go.Scatter(x=prices.index, y=prices["Close"], mode="lines"))
            fig.update_layout(height=400, margin=dict(l=0, r=0, t=10, b=0), hovermode="x unified",
                              yaxis_title="Price (local currency)")
            st.plotly_chart(fig)

        st.subheader("Headlines")
        if not result["news"] and not result["error"]:
            st.info("No recent news found. Try the company name as the search words.")
        for article in result["news"]:
            score = article["compound_score"]
            st.text(f"{ICONS[label_for(score)]} {score:+.2f}  {article['title']}")
            if article["url"].startswith(("https://", "http://")):
                st.link_button("Read more", article["url"])

    with right:
        summary = result["summary"]
        st.subheader("Overall sentiment")
        st.metric(f"Average of {summary['article_count']} headlines", summary["sentiment_label"],
                  f"{summary['overall_sentiment']:+.2f}" if result["news"] else None,
                  delta_color="off")
        if result["news"]:
            counts = pd.Series([label_for(a["compound_score"]) for a in result["news"]]).value_counts()
            fig = px.pie(values=counts.values, names=counts.index, color=counts.index, hole=0.4,
                         height=260, color_discrete_map={"Positive": "#4CAF50", "Neutral": "#FFC107",
                                                         "Negative": "#F44336"})
            fig.update_layout(margin=dict(l=0, r=0, t=10, b=0))
            st.plotly_chart(fig)
        st.caption(f"Updated {result['time']:%Y-%m-%d %H:%M:%S}")


@st.fragment(run_every=REFRESH_SECONDS if auto_refresh else None)
def refresh_when_due():
    last = st.session_state.get("result")
    if auto_refresh and last and (datetime.now() - last["time"]).total_seconds() >= REFRESH_SECONDS - 1:
        run_analysis()
        st.rerun()


if analyze:
    run_analysis()
if "result" in st.session_state:
    show(st.session_state.result)
refresh_when_due()

st.divider()
st.caption("Prices: Yahoo Finance. News: NewsAPI. Scores: FinBERT. Not investment advice.")
