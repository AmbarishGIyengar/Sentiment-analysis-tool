"""Check that a NewsAPI key works. Run with: NEWS_API_KEY=... python check_newsapi.py [search words]"""

import os
import sys
from getpass import getpass

import requests


def check(api_key, query):
    response = requests.get(
        "https://newsapi.org/v2/everything",
        params={"q": query, "language": "en", "pageSize": 3},
        headers={"X-Api-Key": api_key},
        timeout=10,
    )
    data = response.json()
    if not response.ok:
        print(f"Error {response.status_code}: {data.get('message', 'Unknown error')}")
        return False
    print(f"The key works. Latest headlines for '{query}':")
    for article in data.get("articles", []):
        print(f"- {article['title']} ({article['source']['name']})")
    return True


if __name__ == "__main__":
    key = os.getenv("NEWS_API_KEY") or getpass("NewsAPI key: ")
    sys.exit(0 if check(key, " ".join(sys.argv[1:]) or "Apple") else 1)
