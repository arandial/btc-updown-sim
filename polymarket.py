"""Datos reales de Polymarket para los mercados "Bitcoin Up or Down" de 15 minutos (API pública, solo lectura).

- Metadatos y resultado real:  gamma-api /markets?closed=true&slug=btc-updown-15m-<inicio unix>
- Precio histórico del token Up: clob /prices-history (≈ un punto por minuto; precio medio, no libro completo)

Alineación SIN mirar al futuro: el bot decide con la vela de Binance que cierra en t_k = inicio + 60·k
y opera con el PRIMER precio de Polymarket publicado después de t_k (dentro del minuto siguiente).
Así la información del bot nunca es más nueva que la cotización contra la que opera.
"""
import gzip
import json
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from features import K
from market import Book

GAMMA = "https://gamma-api.polymarket.com/markets"
CLOB = "https://clob.polymarket.com/prices-history"
UA = {"User-Agent": "btc-updown-sim", "Accept-Encoding": "gzip"}


def _get(url, tries=5):
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                body = r.read()
                if r.headers.get("Content-Encoding") == "gzip":
                    body = gzip.decompress(body)
                return json.loads(body)
        except Exception:
            if i == tries - 1:
                raise
            time.sleep(2 ** i)


def unix_starts(w):
    """Inicios de ventana en segundos unix (independiente de la resolución interna de pandas)."""
    return pd.DatetimeIndex(w["wstart"]).as_unit("s").asi8.astype(np.int64)


def _slug(start_unix):
    return f"btc-updown-15m-{start_unix}"


def load_markets(starts, cache_dir="data/polymarket", batch=40, workers=8):
    """starts: inicios de ventana en segundos unix. Devuelve {start: meta} con resultado real y precios."""
    cache_dir = Path(cache_dir)
    (cache_dir / "prices").mkdir(parents=True, exist_ok=True)
    meta_path = cache_dir / "markets.json"
    meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}

    # vuelve a pedir los que no existían o que se guardaron sin condition_id (caché antigua)
    todo = [s for s in starts if str(s) not in meta or (meta[str(s)] and "condition" not in meta[str(s)])]
    chunks = [todo[i:i + batch] for i in range(0, len(todo), batch)]

    def fetch_meta(chunk):
        q = "&".join("slug=" + urllib.parse.quote(_slug(s)) for s in chunk)
        return _get(f"{GAMMA}?closed=true&limit={len(chunk)}&{q}")

    if chunks:
        print(f"  metadatos: {len(todo):,} mercados en {len(chunks)} llamadas")
        with ThreadPoolExecutor(workers) as ex:
            for res in ex.map(fetch_meta, chunks):
                for m in res:
                    s = int(m["slug"].rsplit("-", 1)[1])
                    meta[str(s)] = dict(
                        condition=m["conditionId"],
                        up_token=json.loads(m["clobTokenIds"])[0],
                        outcome_up=json.loads(m["outcomePrices"])[0],
                        volume=float(m.get("volumeNum") or 0),
                        fee=m.get("feeSchedule"),
                        twap=(m.get("cryptoMarketConfig") or {}).get("twapEnabled"),
                    )
        for s in todo:                       # marca los que no existen para no volver a pedirlos
            if not meta.get(str(s)) or "condition" not in meta[str(s)]:
                meta[str(s)] = None
        meta_path.write_text(json.dumps(meta))

    def fetch_prices(s):
        path = cache_dir / "prices" / f"{_slug(s)}.json"
        if path.exists():
            return
        m = meta.get(str(s))
        if not m:
            return
        h = _get(f"{CLOB}?market={m['up_token']}&startTs={s - 60}&endTs={s + 900}&fidelity=1")
        path.write_text(json.dumps(h.get("history", [])))

    need = [s for s in starts if meta.get(str(s)) and not (cache_dir / "prices" / f"{_slug(s)}.json").exists()]
    if need:
        print(f"  precios: {len(need):,} mercados")
        with ThreadPoolExecutor(workers) as ex:
            for i, _ in enumerate(ex.map(fetch_prices, need), 1):
                if i % 500 == 0:
                    print(f"    {i:,}/{len(need):,}")

    out = {}
    for s in starts:
        m = meta.get(str(s))
        p = cache_dir / "prices" / f"{_slug(s)}.json"
        if m and p.exists():
            out[s] = dict(m, history=json.loads(p.read_text()))
    return out


TRADES = "https://data-api.polymarket.com/v2/trades"
TRADE_COLS = ["wallet", "start", "outcome", "side", "price", "size", "t"]


def load_trades(markets, cache_dir="data/polymarket/trades", batch=20, workers=8):
    """Todas las operaciones (lado taker y maker) de cada mercado, vía /v2/trades. Caché por lote.

    Columnas: wallet, start (inicio del mercado, unix), outcome (0=Up, 1=Down), side (+1 BUY, -1 SELL),
    price, size (acciones), t (unix).
    """
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cond2start = {m["condition"]: s for s, m in markets.items()}
    conds = sorted(cond2start, key=cond2start.get)
    chunks = [conds[i:i + batch] for i in range(0, len(conds), batch)]

    def fetch(ix):
        path = cache_dir / f"batch_{ix:04d}.pkl"
        if path.exists():
            return path
        base = f"{TRADES}?condition={','.join(chunks[ix])}&taker_only=false&limit=1000"
        rows, cur = [], None
        while True:
            r = _get(base + (f"&cursor={urllib.parse.quote(cur)}" if cur else ""))
            for x in r["data"]:
                rows.append((x["proxy_wallet"], cond2start[x["condition_id"]], x["outcome_index"],
                             1 if x["side"] == "BUY" else -1, x["price"], x["size"], x["timestamp"]))
            cur = r["pagination"]["next_cursor"]
            if not cur:
                break
        df = pd.DataFrame(rows, columns=TRADE_COLS)
        df["wallet"] = df["wallet"].astype("category")
        df.to_pickle(path)
        return path

    pending = [i for i in range(len(chunks)) if not (cache_dir / f"batch_{i:04d}.pkl").exists()]
    if pending:
        print(f"  operaciones: {len(pending)} lotes de {batch} mercados")
        with ThreadPoolExecutor(workers) as ex:
            for n, _ in enumerate(ex.map(fetch, pending), 1):
                if n % 25 == 0:
                    print(f"    {n}/{len(pending)} lotes")
    frames = [pd.read_pickle(cache_dir / f"batch_{i:04d}.pkl") for i in range(len(chunks))]
    df = pd.concat(frames, ignore_index=True)
    df["wallet"] = df["wallet"].astype("category")
    return df


def real_book(test, markets, half_spread=0.005, depth=1000.0, lookahead=False):
    """Libro (W, 14) a partir del precio real. Sin precio en el minuto siguiente -> sin cotización.

    lookahead=True usa el ÚLTIMO precio publicado ANTES de t_k (el bot ve BTC más nuevo que la
    cotización): es el error típico que infla backtests; se incluye solo como diagnóstico.
    """
    starts = unix_starts(test)
    W = len(starts)
    mid = np.full((W, K), np.nan)
    has = np.zeros(W, bool)
    up_real = np.zeros(W, bool)
    for i, s in enumerate(starts):
        m = markets.get(int(s))
        if not m or not m["history"] or m["outcome_up"] not in ("0", "1"):
            continue
        has[i] = True
        up_real[i] = m["outcome_up"] == "1"
        t = np.array([h["t"] for h in m["history"]], dtype=np.int64)
        p = np.array([h["p"] for h in m["history"]], dtype=float)
        order = np.argsort(t)
        t, p = t[order], p[order]
        for k in range(K):
            tk = s + 60 * (k + 1)            # cierre de la vela k (k+1 minutos transcurridos)
            if lookahead:
                j = np.searchsorted(t, tk, side="right") - 1
                ok = j >= 0 and t[j] > tk - 60
            else:
                j = np.searchsorted(t, tk, side="right")
                ok = j < len(t) and t[j] <= tk + 60
            if ok:
                mid[i, k] = p[j]
    bid = np.where(np.isnan(mid), 0.0, np.clip(mid - half_spread, 0.001, 0.998))
    ask = np.where(np.isnan(mid), 1.0, np.clip(mid + half_spread, 0.002, 0.999))
    dep = np.where(np.isnan(mid), 0.0, depth)
    return Book(bid, ask, dep), mid, has, up_real
