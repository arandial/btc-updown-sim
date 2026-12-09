"""Convierte velas de 1m en mercados "Up/Down" de 15 minutos y puntos de decisión.

Cada ventana alineada (:00, :15, :30, :45) es un mercado. "Up" paga $1 si el cierre del
minuto 15 >= apertura del minuto 0. El bot decide tras cerrar cada minuto k = 1..14,
con m = 15 - k minutos restantes. Todo lo que usa el bot en k es información pasada.
"""
import numpy as np
import pandas as pd

N = 15          # minutos por mercado
K = N - 1       # puntos de decisión por mercado


def build_windows(df: pd.DataFrame, vol_span=60, mm_win=30, flow_win=5) -> dict:
    lr = np.log(df["close"]).diff()
    frame = pd.DataFrame({
        "open": df["open"],
        "close": df["close"],
        # volatilidad por minuto vista por el bot (EWMA) y por el formador de mercado (ventana simple)
        "sig": lr.ewm(span=vol_span, min_periods=vol_span).std(),
        "sig_mm": lr.rolling(mm_win, min_periods=mm_win).std(),
        # flujo de órdenes: proporción de compras agresivas en los últimos 5 min, en [-1, 1]
        "flow": df["taker_buy_base"].rolling(flow_win).sum() / df["volume"].rolling(flow_win).sum() * 2 - 1,
    })
    t = frame.index
    wstart = t.floor("15min")
    frame["wstart"] = wstart
    frame["minute"] = ((t - wstart).total_seconds() // 60).astype(int)

    g = frame.groupby("wstart")["minute"]
    complete = (g.transform("size") == N) & (g.transform("nunique") == N)
    frame = frame[complete].sort_values(["wstart", "minute"])
    W = len(frame) // N

    def grid(col):
        return frame[col].to_numpy().reshape(W, N)

    close = grid("close")
    s0 = grid("open")[:, 0]
    sk = close[:, :K]                                   # precio tras cerrar el minuto k
    w = {
        "wstart": frame["wstart"].to_numpy().reshape(W, N)[:, 0],
        "r": np.log(sk / s0[:, None]),                  # retorno log acumulado en la ventana
        "rem": np.log(close[:, K:K + 1] / sk),          # retorno restante (solo para entrenar/evaluar)
        "m": np.broadcast_to(np.arange(N - 1, 0, -1, dtype=float), (W, K)).copy(),
        "sig": np.maximum(grid("sig")[:, :K], 1e-5),
        "sig_mm": np.maximum(grid("sig_mm")[:, :K], 1e-5),
        "flow": np.nan_to_num(grid("flow")[:, :K]),
        "up": close[:, K] >= s0,
    }
    w["hour"] = pd.DatetimeIndex(w["wstart"]).hour.to_numpy()

    ok = ~np.isnan(grid("sig")[:, :K]).any(1) & ~np.isnan(grid("sig_mm")[:, :K]).any(1)
    return subset(w, ok)


def subset(w: dict, mask) -> dict:
    return {k: v[mask] for k, v in w.items()}
