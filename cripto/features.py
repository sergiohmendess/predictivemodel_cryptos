"""Engenharia de features **por moeda** e sem vazamento de informação do futuro.

Correções em relação à versão original:
- indicadores calculados com ``groupby("coin")`` (antes a média móvel "atravessava"
  de uma moeda para outra no DataFrame concatenado);
- todas as features usam só dados até o fechamento do dia *t*; o alvo é o dia *t+1*;
- features relativas (retornos, distâncias percentuais), que são comparáveis entre
  moedas de preços muito diferentes — dispensando normalizar o preço;
- nenhum ``fit`` de normalização antes da divisão treino/teste.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

FEATURES = [
    "ret_1d",
    "ret_7d",
    "ret_30d",
    "vol_14d",
    "rsi_14",
    "dist_sma_7",
    "dist_sma_30",
    "range_pct",
    "volume_z",
    "btc_ret_1d",
]


def rsi(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    return 100 - 100 / (1 + gain / loss.replace(0, np.nan))


def _per_coin(g: pd.DataFrame) -> pd.DataFrame:
    g = g.sort_values("date").copy()
    c = g["close"]
    g["ret_1d"] = c.pct_change()
    g["ret_7d"] = c.pct_change(7)
    g["ret_30d"] = c.pct_change(30)
    g["vol_14d"] = g["ret_1d"].rolling(14).std()
    g["rsi_14"] = rsi(c)
    g["dist_sma_7"] = c / c.rolling(7).mean() - 1
    g["dist_sma_30"] = c / c.rolling(30).mean() - 1
    g["range_pct"] = (g["high"] - g["low"]) / c
    log_vol = np.log1p(g["volume"])
    g["volume_z"] = (log_vol - log_vol.rolling(30).mean()) / log_vol.rolling(30).std()
    # Alvo: retorno e direção do DIA SEGUINTE
    g["target_ret"] = c.shift(-1) / c - 1
    g["target_up"] = (g["target_ret"] > 0).astype(float).where(g["target_ret"].notna())
    return g


def build(df: pd.DataFrame) -> pd.DataFrame:
    out = pd.concat([_per_coin(g) for _, g in df.groupby("coin")], ignore_index=True)
    # Retorno do BTC no mesmo dia: o "humor" do mercado como feature para todas as moedas
    btc = out.loc[out["coin"] == "Bitcoin", ["date", "ret_1d"]].rename(columns={"ret_1d": "btc_ret_1d"})
    out = out.merge(btc, on="date", how="left")
    return out.sort_values(["date", "coin"]).reset_index(drop=True)


def model_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Linhas com todas as features e alvo disponíveis."""
    return df.dropna(subset=[*FEATURES, "target_up"]).reset_index(drop=True)
