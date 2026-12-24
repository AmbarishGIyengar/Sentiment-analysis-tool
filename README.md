# Stock Sentiment Analysis Tool

Scores recent news headlines about a stock with FinBERT, a BERT model trained on financial text, and shows the result next to the stock's price.

- **Prices** come from Yahoo Finance.
- **Headlines** come from NewsAPI.
- **Scores** come from the pretrained [ProsusAI/finbert](https://huggingface.co/ProsusAI/finbert) model.
- **Interface:** a Streamlit app, plus a kiosk version for wall displays.

## Setup

```bash
pip install -r requirements.txt
export NEWS_API_KEY=your-key   # free from https://newsapi.org
```

On Windows PowerShell, use `$env:NEWS_API_KEY="your-key"`. Don't put the key in the code. To check it, run `python check_newsapi.py`.

## Run it

```bash
streamlit run app.py
```

No key? Tick "Use made-up sample headlines". The app marks them clearly as made up, and FinBERT still scores them.

For the kiosk version:

```bash
KIOSK_TICKER=AAPL KIOSK_NEWS_QUERY="Apple stock" streamlit run kiosk.py
```

Both download the FinBERT model on first use.

## Use it from Python

```python
from stock_sentiment_analysis import StockSentimentAnalyzer

analyzer = StockSentimentAnalyzer("AAPL")
prices = analyzer.fetch_stock_data(period="5d", interval="15m")
news = analyzer.fetch_news_sentiment(query="Apple stock")
print(analyzer.summarize(news))
```

## How the score works

1. FinBERT gives each headline and its description three probabilities: positive, negative and neutral.
2. The article's score is positive minus negative, from -1 to 1.
3. The overall score is the average across articles. Above 0.2 is Positive, below -0.2 is Negative, and anything between is Neutral.

## Limits

- It covers news only. Twitter/X and Reddit are not connected.
- It shows sentiment next to price. It does not measure correlation or predict prices, and it is not investment advice.
- NewsAPI's free plan limits the number of requests and delays articles.

## Tests

```bash
pytest
```

The tests use a stand-in model and need no key or network.
