"""Descarga y carga de velas de 1 minuto de BTCUSDT desde data.binance.vision (público, sin API key)."""
import io
import urllib.request
import zipfile
from datetime import date
from pathlib import Path

import pandas as pd

BASE = "https://data.binance.vision/data/spot/monthly/klines/{sym}/1m/{sym}-1m-{ym}.zip"
COLS = ["open_time", "open", "high", "low", "close", "volume", "close_time",
        "quote_volume", "trades", "taker_buy_base", "taker_buy_quote", "ignore"]


def last_complete_months(n, today=None):
    today = today or date.today()
    y, m = today.year, today.month
    out = []
    for _ in range(n):
        m -= 1
        if m == 0:
            y, m = y - 1, 12
        out.append(f"{y:04d}-{m:02d}")
    return out[::-1]


def _download(sym, ym, raw_dir: Path) -> Path:
    path = raw_dir / f"{sym}-1m-{ym}.zip"
    if not path.exists():
        url = BASE.format(sym=sym, ym=ym)
        req = urllib.request.Request(url, headers={"User-Agent": "btc-updown-sim"})
        print(f"  descargando {url}")
        with urllib.request.urlopen(req, timeout=180) as r:
            path.write_bytes(r.read())
    return path


def _read_zip(path: Path) -> pd.DataFrame:
    with zipfile.ZipFile(path) as z:
        raw = z.read(z.namelist()[0])
    df = pd.read_csv(io.BytesIO(raw), header=None, names=COLS)
    df["open_time"] = pd.to_numeric(df["open_time"], errors="coerce")
    df = df.dropna(subset=["open_time"])  # descarta fila de encabezado si existe
    ts = df["open_time"].astype("int64")
    unit = "us" if ts.max() > 1e14 else "ms"  # Binance spot usa microsegundos desde 2025
    df.index = pd.to_datetime(ts, unit=unit, utc=True)
    keep = ["open", "close", "volume", "taker_buy_base"]
    return df[keep].astype(float)


def load(sym="BTCUSDT", months=6, data_dir="data") -> pd.DataFrame:
    data_dir = Path(data_dir)
    raw_dir = data_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    yms = last_complete_months(months)
    cache = data_dir / f"{sym}_{yms[0]}_{yms[-1]}.pkl"
    if cache.exists():
        return pd.read_pickle(cache)
    frames = [_read_zip(_download(sym, ym, raw_dir)) for ym in yms]
    df = pd.concat(frames).sort_index()
    df = df[~df.index.duplicated()]
    df.to_pickle(cache)
    return df
