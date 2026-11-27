"""Download de candles diários da Binance (API pública, sem chave) com cache local.

O notebook original dependia de CSVs do Kaggle que não estavam no repositório;
agora qualquer pessoa reproduz a análise com um comando.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import requests

URL = "https://data-api.binance.vision/api/v3/klines"
CACHE = Path(__file__).resolve().parents[1] / "data" / "crypto_daily.csv.gz"

COINS = {
    "BTCUSDT": "Bitcoin",
    "ETHUSDT": "Ethereum",
    "XRPUSDT": "XRP",
    "ADAUSDT": "Cardano",
    "SOLUSDT": "Solana",
    "DOGEUSDT": "Dogecoin",
    "LTCUSDT": "Litecoin",
    "LINKUSDT": "Chainlink",
    "DOTUSDT": "Polkadot",
    "XMRUSDT": "Monero",
}


def fetch_symbol(symbol: str, session: requests.Session | None = None) -> pd.DataFrame:
    """Todos os candles diários de um par, paginando de 1000 em 1000."""
    session = session or requests.Session()
    rows, start = [], 0
    while True:
        resp = session.get(URL, params={"symbol": symbol, "interval": "1d", "limit": 1000, "startTime": start}, timeout=20)
        resp.raise_for_status()
        batch = resp.json()
        if not batch:
            break
        rows.extend(batch)
        start = batch[-1][0] + 1
        if len(batch) < 1000:
            break
    df = pd.DataFrame([r[:6] for r in rows], columns=["date", "open", "high", "low", "close", "volume"])
    df["date"] = pd.to_datetime(df["date"], unit="ms")
    df[["open", "high", "low", "close", "volume"]] = df[["open", "high", "low", "close", "volume"]].astype(float)
    df.insert(0, "coin", COINS.get(symbol, symbol))
    return df.iloc[:-1]  # descarta o candle do dia corrente, ainda aberto


def load(refresh: bool = False, end: str | None = None) -> pd.DataFrame:
    """Carrega o dataset (baixa e salva em cache na primeira vez)."""
    if refresh or not CACHE.exists():
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        df = pd.concat([fetch_symbol(s) for s in COINS], ignore_index=True)
        df.to_csv(CACHE, index=False)
    df = pd.read_csv(CACHE, parse_dates=["date"])
    if end:
        df = df[df["date"] <= end]
    return df.sort_values(["coin", "date"]).reset_index(drop=True)
