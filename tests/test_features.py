import numpy as np
import pandas as pd
import pytest

from cripto.features import FEATURES, build, model_frame


def fake(coin, n=120, seed=0, price=100.0):
    rng = np.random.default_rng(seed)
    close = price * np.exp(np.cumsum(rng.normal(0, 0.03, n)))
    return pd.DataFrame(
        {
            "coin": coin,
            "date": pd.date_range("2022-01-01", periods=n, freq="D"),
            "open": close,
            "high": close * 1.02,
            "low": close * 0.98,
            "close": close,
            "volume": rng.uniform(1e3, 1e4, n),
        }
    )


@pytest.fixture()
def raw():
    return pd.concat([fake("Bitcoin", seed=1, price=30000), fake("Dogecoin", seed=2, price=0.1)], ignore_index=True)


def test_indicadores_nao_misturam_moedas(raw):
    """A primeira linha de cada moeda não pode ter retorno calculado com o preço de outra."""
    out = build(raw)
    firsts = out.sort_values("date").groupby("coin").head(1)
    assert firsts["ret_1d"].isna().all()


def test_sem_vazamento_do_futuro(raw):
    """Mudar o preço de amanhã não altera nenhuma feature de hoje."""
    a = build(raw)
    altered = raw.copy()
    last_day = altered["date"].max()
    altered.loc[altered["date"] == last_day, "close"] *= 10
    b = build(altered)
    day_before = a["date"] == last_day - pd.Timedelta(days=1)
    pd.testing.assert_frame_equal(a.loc[day_before, FEATURES], b.loc[day_before, FEATURES])
    # ...mas o alvo de ontem muda, como esperado
    assert not a.loc[day_before, "target_ret"].equals(b.loc[day_before, "target_ret"])


def test_features_independem_da_escala_do_preco(raw):
    scaled = raw.copy()
    scaled[["open", "high", "low", "close"]] *= 1000
    a, b = model_frame(build(raw)), model_frame(build(scaled))
    pd.testing.assert_frame_equal(a[FEATURES], b[FEATURES], atol=1e-9)


def test_alvo_e_o_dia_seguinte(raw):
    out = build(raw)
    btc = out[out["coin"] == "Bitcoin"].reset_index(drop=True)
    assert btc.loc[0, "target_ret"] == pytest.approx(btc.loc[1, "close"] / btc.loc[0, "close"] - 1)
    assert np.isnan(btc["target_up"].iloc[-1])


def test_btc_ret_e_igual_para_todas_as_moedas_no_mesmo_dia(raw):
    out = build(raw)
    day = out[out["date"] == "2022-03-01"]
    assert day["btc_ret_1d"].nunique() == 1
