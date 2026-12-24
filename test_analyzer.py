from types import SimpleNamespace

import pandas as pd
import pytest
import torch
from streamlit.testing.v1 import AppTest

import stock_sentiment_analysis as ssa


class Response:
    def __init__(self, status_code=200, body=None):
        self.status_code = status_code
        self.ok = status_code < 400
        self.body = body or {}

    def json(self):
        return self.body


@pytest.fixture
def finbert(monkeypatch):
    """A stand-in for FinBERT with its real label order: positive, negative, neutral."""
    class Model:
        config = SimpleNamespace(id2label={0: "positive", 1: "negative", 2: "neutral"})

        def __call__(self, text):
            logits = [0.0, 4.0, 0.0] if "loss" in text else [4.0, 0.0, 0.0]
            return SimpleNamespace(logits=torch.tensor([logits]))

    monkeypatch.setattr(ssa, "load_finbert", lambda: (lambda text, **_: {"text": text}, Model()))


def test_labels_come_from_the_model(finbert):
    assert ssa.score_text("record profit")["compound"] > 0.9
    assert ssa.score_text("record loss")["compound"] < -0.9


def test_null_fields_and_empty_articles(finbert):
    scored = ssa.StockSentimentAnalyzer("aapl").score_articles([
        {"title": "Profit up", "description": None, "url": None, "publishedAt": None},
        {"title": None, "description": None},
    ])
    assert [a["title"] for a in scored] == ["Profit up"]


def test_news_failures_are_reported_not_faked(monkeypatch):
    monkeypatch.delenv("NEWS_API_KEY", raising=False)
    analyzer = ssa.StockSentimentAnalyzer("AAPL")
    with pytest.raises(ssa.NewsError, match="No NewsAPI key"):
        analyzer.fetch_news_sentiment()
    monkeypatch.setattr(ssa.requests, "get", lambda *a, **k: Response(401))
    with pytest.raises(ssa.NewsError, match="rejected"):
        analyzer.fetch_news_sentiment("bad")


def test_key_is_sent_as_a_header_not_in_the_url(monkeypatch, finbert):
    seen = {}

    def get(url, **kwargs):
        seen.update(kwargs)
        return Response(body={"articles": [{"title": "Profit up"}]})

    monkeypatch.setattr(ssa.requests, "get", get)
    assert len(ssa.StockSentimentAnalyzer("AAPL").fetch_news_sentiment("k")) == 1
    assert seen["headers"] == {"X-Api-Key": "k"}
    assert "apiKey" not in seen["params"]


def test_summary():
    news = [{"compound_score": 0.8}, {"compound_score": 0.2}]
    summary = ssa.StockSentimentAnalyzer.summarize(news)
    assert summary["overall_sentiment"] == pytest.approx(0.5)
    assert summary["sentiment_label"] == "Positive"
    assert ssa.StockSentimentAnalyzer.summarize([])["sentiment_label"] == "No data"


def test_impossible_interval_is_refused():
    with pytest.raises(ValueError):
        ssa.StockSentimentAnalyzer("AAPL").fetch_stock_data("1y", "1m")


@pytest.fixture
def prices(monkeypatch):
    data = pd.DataFrame({"Close": [1.0, 2.0]}, index=pd.date_range("2026-01-01", periods=2, tz="UTC"))
    monkeypatch.setattr(ssa.yf, "Ticker", lambda t: SimpleNamespace(history=lambda **k: data))


def test_chart_uses_the_real_scores(prices, tmp_path):
    analyzer = ssa.StockSentimentAnalyzer("AAPL")
    out = tmp_path / "chart.png"
    news = [{"publishedAt": "2026-01-01T12:00:00Z", "compound_score": 0.4}]
    analyzer.visualize_sentiment_vs_price(analyzer.fetch_stock_data(), news, out)
    assert out.stat().st_size > 0


def test_app(prices, finbert, monkeypatch):
    monkeypatch.delenv("NEWS_API_KEY", raising=False)
    at = AppTest.from_file("app.py", default_timeout=30).run()
    at.sidebar.button[0].click().run()
    assert not at.exception
    assert "No NewsAPI key" in at.error[0].value
    at.sidebar.checkbox[0].check()
    at.sidebar.button[0].click().run()
    assert not at.exception
    assert "made up" in at.warning[0].value
    assert at.metric[0].value == "Positive"


def test_kiosk(prices, finbert, monkeypatch):
    monkeypatch.setenv("NEWS_API_KEY", "k")
    monkeypatch.setattr(ssa.requests, "get",
                        lambda *a, **k: Response(body={"articles": [{"title": "Profit up"}]}))
    at = AppTest.from_file("kiosk.py", default_timeout=30).run()
    assert not at.exception
    assert any("Profit up" in t.value for t in at.text)
