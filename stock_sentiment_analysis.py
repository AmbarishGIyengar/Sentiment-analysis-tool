"""
Stock Sentiment Analysis Tool

Fetches stock prices from Yahoo Finance and recent headlines from NewsAPI,
and scores the headlines with FinBERT.
"""

import os
from datetime import datetime, timezone
from functools import lru_cache

import pandas as pd
import requests
import yfinance as yf

MODEL_NAME = "ProsusAI/finbert"
NEWS_URL = "https://newsapi.org/v2/everything"

# Yahoo only serves short intervals for recent dates, so each period lists the
# intervals that work for it. The first one is the default.
VALID_INTERVALS = {
    "1d": ["5m", "1m", "15m", "30m", "1h"],
    "5d": ["15m", "1m", "5m", "30m", "1h", "1d"],
    "1mo": ["1h", "5m", "15m", "30m", "1d"],
    "3mo": ["1d", "1h"],
    "6mo": ["1d", "1h"],
    "1y": ["1d", "1h"],
}


class NewsError(Exception):
    """News could not be fetched. The message is safe to show to users."""


@lru_cache(maxsize=1)
def load_finbert():
    """Load FinBERT once per process; every analyzer shares it."""
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME)
    model.eval()
    return tokenizer, model


def score_text(text):
    """
    Score one piece of text with FinBERT.

    Returns:
        dict: positive, negative and neutral probabilities, plus
        compound = positive - negative, which runs from -1 to 1
    """
    import torch

    tokenizer, model = load_finbert()
    inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
    with torch.no_grad():
        probabilities = model(**inputs).logits[0].softmax(dim=-1).tolist()

    # Take the label order from the model's own config instead of assuming it
    scores = {model.config.id2label[i].lower(): p for i, p in enumerate(probabilities)}
    scores["compound"] = scores["positive"] - scores["negative"]
    return scores


def label_for(score):
    if score > 0.2:
        return "Positive"
    if score < -0.2:
        return "Negative"
    return "Neutral"


class StockSentimentAnalyzer:
    def __init__(self, ticker_symbol):
        """
        Args:
            ticker_symbol (str): Stock ticker symbol (e.g., 'AAPL', 'RELIANCE.NS')
        """
        self.ticker = ticker_symbol.strip().upper()

    def fetch_stock_data(self, period="1d", interval="5m"):
        """
        Fetch prices from Yahoo Finance.

        Returns:
            pandas.DataFrame: Price data; empty if Yahoo has none for this ticker
        """
        if interval not in VALID_INTERVALS.get(period, []):
            raise ValueError(f"Yahoo Finance has no {interval} data for a period of {period}")
        try:
            return yf.Ticker(self.ticker).history(period=period, interval=interval)
        except Exception as e:
            print(f"Error fetching stock data: {e}")
            return pd.DataFrame()

    def fetch_news_sentiment(self, api_key=None, query=None):
        """
        Fetch recent headlines from NewsAPI and score them with FinBERT.

        Args:
            api_key (str): NewsAPI key. Defaults to the NEWS_API_KEY environment variable.
            query (str): Search words. Defaults to the ticker; a company name finds more.

        Returns:
            list: Articles with their scores

        Raises:
            NewsError: if there is no key, or NewsAPI refuses or can't be reached
        """
        api_key = api_key or os.getenv("NEWS_API_KEY")
        if not api_key:
            raise NewsError("No NewsAPI key. Set NEWS_API_KEY or pass api_key.")

        try:
            response = requests.get(
                NEWS_URL,
                params={
                    "q": query or self.ticker,
                    "language": "en",
                    "sortBy": "publishedAt",
                    "pageSize": 10,
                },
                headers={"X-Api-Key": api_key},
                timeout=10,
            )
        except requests.RequestException as e:
            raise NewsError("Could not reach NewsAPI.") from e
        if response.status_code == 401:
            raise NewsError("NewsAPI rejected the key.")
        if response.status_code == 429:
            raise NewsError("NewsAPI's request limit has been reached. Try again later.")
        if not response.ok:
            raise NewsError(f"NewsAPI returned an error ({response.status_code}).")

        return self.score_articles(response.json().get("articles", []))

    def score_articles(self, articles):
        """Score a list of NewsAPI articles. Articles with no text are skipped."""
        scored = []
        for article in articles:
            # NewsAPI sends null for missing fields
            title = article.get("title") or ""
            description = article.get("description") or ""
            text = f"{title}. {description}".strip(". ")
            if not text:
                continue
            sentiment = score_text(text)
            scored.append({
                "title": title or description,
                "url": article.get("url") or "",
                "publishedAt": article.get("publishedAt") or "",
                "sentiment": sentiment,
                "compound_score": sentiment["compound"],
            })
        return scored

    def sample_news(self):
        """Made-up headlines for trying the app without a key. FinBERT still scores them."""
        now = datetime.now(timezone.utc).isoformat()
        titles = [
            f"{self.ticker} reports strong quarterly earnings, beating expectations",
            f"Analysts cut {self.ticker} rating after weak guidance",
            f"{self.ticker} to hold its annual shareholder meeting next month",
        ]
        return self.score_articles([{"title": t, "publishedAt": now} for t in titles])

    @staticmethod
    def summarize(news):
        """
        Average the article scores.

        Returns:
            dict: overall_sentiment, sentiment_label and article_count
        """
        if not news:
            return {"overall_sentiment": 0.0, "sentiment_label": "No data", "article_count": 0}
        average = sum(a["compound_score"] for a in news) / len(news)
        return {
            "overall_sentiment": average,
            "sentiment_label": label_for(average),
            "article_count": len(news),
        }

    def visualize_sentiment_vs_price(self, stock_data, news, output_file=None):
        """Plot the price above each article's score, at the time it was published."""
        import matplotlib.pyplot as plt

        if stock_data is None or stock_data.empty:
            print("No stock data available for visualization")
            return

        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
        ax1.plot(stock_data.index, stock_data["Close"], label="Close Price")
        ax1.set_ylabel("Price")
        ax1.set_title(f"{self.ticker}: price and news sentiment")
        ax1.legend(loc="upper left")
        ax1.grid(True)

        dated = [a for a in news or [] if a["publishedAt"]]
        if dated:
            times = pd.to_datetime([a["publishedAt"] for a in dated], utc=True)
            scores = [a["compound_score"] for a in dated]
            ax2.scatter(times, scores, c=["g" if s > 0 else "r" for s in scores])
        ax2.axhline(y=0, color="k", alpha=0.3)
        ax2.set_ylim(-1, 1)
        ax2.set_ylabel("Sentiment score")
        ax2.set_xlabel("Time")
        ax2.grid(True)
        plt.tight_layout()

        if output_file:
            plt.savefig(output_file)
            print(f"Visualization saved to {output_file}")
        else:
            plt.show()
        plt.close(fig)


def main():
    analyzer = StockSentimentAnalyzer("AAPL")
    try:
        news = analyzer.fetch_news_sentiment(query="Apple stock")
    except NewsError as e:
        print(f"{e} Using made-up sample headlines instead.")
        news = analyzer.sample_news()

    summary = analyzer.summarize(news)
    print(f"\n{analyzer.ticker}: {summary['sentiment_label']} ({summary['overall_sentiment']:.2f}) "
          f"from {summary['article_count']} headlines")
    for article in news:
        print(f"  {article['compound_score']:+.2f}  {article['title']}")

    analyzer.visualize_sentiment_vs_price(analyzer.fetch_stock_data("5d", "15m"), news)


if __name__ == "__main__":
    main()
