"""Copy trading en mercados "lentos" de Polymarket (deportes y política), con operaciones reales.

Diseño sin mirar al futuro:
- Formación: mercados binarios resueltos entre FORM_A y FORM_B. Ahí se mide el PnL de cada billetera
  y se eligen las mejores. Todo eso se conoce al cierre de FORM_B.
- Evaluación: mercados resueltos entre EVAL_A y EVAL_B. Solo se copian compras hechas DESPUÉS de EVAL_A
  (es decir, después de haber elegido a quién copiar).
- Copia: por la primera compra de la billetera en cada (mercado, resultado), el copiador compra $STAKE del
  mismo token al precio de la siguiente operación real tras el retraso (+ medio spread + comisión del
  mercado si la tiene) y mantiene hasta la resolución.

Uso:  python slowcopy.py
"""
import json
import random
import sys
import urllib.parse
from pathlib import Path

import numpy as np
import pandas as pd

import polymarket
from copytrade import wallet_market_pnl, wallet_stats

FORM_A, FORM_B = "2026-08-01", "2026-09-30"
EVAL_A, EVAL_B = "2026-10-01", "2026-11-30"
TAGS = ["sports", "politics"]
VOL_MIN, VOL_MAX = 20_000, 2_000_000
SAMPLE = 300                       # mercados por (categoría, periodo), para acotar la descarga
MIN_MKTS = 10
STAKE = 100.0
SLIP = 0.005
DELAYS = {"1 min": 60, "10 min": 600, "1 h": 3600, "6 h": 21600, "24 h": 86400}
DATA = Path("data/slow")
EVENTS = "https://gamma-api.polymarket.com/events/keyset"


def ts(day, end=False):
    return int(pd.Timestamp(day + ("T23:59:59" if end else "T00:00:00"), tz="UTC").timestamp())


def list_markets(tag, a, b):
    base = (f"{EVENTS}?closed=true&tag_slug={tag}&end_date_min={a}T00:00:00Z&end_date_max={b}T23:59:59Z"
            f"&volume_min={VOL_MIN}&limit=100")
    out, cur = {}, None
    while True:
        d = polymarket._get(base + (f"&after_cursor={urllib.parse.quote(cur)}" if cur else ""))
        for e in d["events"]:
            for m in e.get("markets") or []:
                prices = m.get("outcomePrices")
                closed = m.get("closedTime") or m.get("endDate")
                vol = float(m.get("volumeNum") or 0)
                if prices not in ('["1", "0"]', '["0", "1"]') or not closed or not m.get("conditionId"):
                    continue
                if not (VOL_MIN <= vol < VOL_MAX):
                    continue
                if closed.endswith("+00"):              # formato "2026-12-06 03:30:25.6+00"
                    closed += ":00"
                closed_t = int(pd.Timestamp(closed.replace(" ", "T")).timestamp())
                if not (ts(a) <= closed_t <= ts(b, True)):
                    continue
                fs = m.get("feeSchedule") or {}
                out[int(m["id"])] = dict(
                    condition=m["conditionId"], tag=tag, closed_t=closed_t, slug=m["slug"],
                    outcome0_won=prices == '["1", "0"]', volume=vol,
                    fee_rate=float(fs.get("rate") or 0) if m.get("feesEnabled") else 0.0,
                    fee_exp=float(fs.get("exponent") or 1))
        cur = d.get("next_cursor")
        if not cur or not d["events"]:
            break
    return out


def load_universe():
    DATA.mkdir(parents=True, exist_ok=True)
    path = DATA / "markets.json"
    if path.exists():
        return {int(k): v for k, v in json.loads(path.read_text()).items()}
    rng = random.Random(7)
    chosen = {}
    for tag in TAGS:
        for period, (a, b) in [("form", (FORM_A, FORM_B)), ("eval", (EVAL_A, EVAL_B))]:
            ms = list_markets(tag, a, b)
            ms = {k: v for k, v in ms.items() if k not in chosen}
            keys = sorted(ms)
            pick = rng.sample(keys, min(SAMPLE, len(keys)))
            print(f"  {tag:8s} {period}: {len(ms):,} mercados elegibles -> muestra {len(pick)}")
            for k in pick:
                chosen[k] = dict(ms[k], period=period)
    path.write_text(json.dumps(chosen))
    return chosen


def copy_sim(tr, mk, wallets, delay, since):
    """Copia primeras compras posteriores a `since`, ejecutando en la siguiente operación tras el retraso."""
    tr = tr[tr["outcome"].isin([0, 1])]
    keys = np.array(sorted(mk))
    kidx = {k: i for i, k in enumerate(keys)}
    closed = np.array([mk[k]["closed_t"] for k in keys], dtype=np.int64)
    won0 = np.array([mk[k]["outcome0_won"] for k in keys])
    frate = np.array([mk[k]["fee_rate"] for k in keys])
    fexp = np.array([mk[k]["fee_exp"] for k in keys])

    mi = tr["start"].map(kidx).to_numpy(np.int64)
    key = mi * 2 + tr["outcome"].to_numpy(np.int64)
    t = tr["t"].to_numpy(np.int64)
    order = np.lexsort((t, key))
    comp = key[order] * 10**10 + t[order]
    tape_key, tape_t = key[order], t[order]
    tape_p = tr["price"].to_numpy(float)[order]

    sig = tr[tr["wallet"].isin(wallets) & (tr["side"] == 1) & (tr["t"] >= since)].sort_values("t")
    sig = sig.groupby(["wallet", "start", "outcome"], observed=True).head(1)
    s_mi = sig["start"].map(kidx).to_numpy(np.int64)
    s_out = sig["outcome"].to_numpy(np.int64)
    s_key = s_mi * 2 + s_out
    j = np.searchsorted(comp, s_key * 10**10 + sig["t"].to_numpy(np.int64) + delay, side="left")
    jc = np.minimum(j, len(comp) - 1)
    ok = (j < len(comp)) & (tape_key[jc] == s_key) & (tape_t[jc] < closed[s_mi])
    price = np.clip(tape_p[jc] + SLIP, 0.001, 0.999)
    ok &= price < 0.99                       # nada que ganar comprando a 99¢
    won = np.where(s_out == 0, won0[s_mi], ~won0[s_mi])
    shares = STAKE / price
    fees = shares * frate[s_mi] * (price * (1 - price)) ** fexp[s_mi]
    pnl = np.where(won, shares, 0.0) - STAKE - fees
    own = np.where(won, STAKE / sig["price"].to_numpy(float), 0.0) - STAKE
    tags = np.array([mk[k]["tag"] for k in keys])[s_mi]
    res = {}
    for label, m in [("total", ok)] + [(tg, ok & (tags == tg)) for tg in TAGS]:
        n = int(m.sum())
        res[label] = dict(copies=n, win_rate=float(won[m].mean()) if n else 0.0,
                          pnl=float(pnl[m].sum()), roi=float(pnl[m].sum() / (STAKE * n)) if n else 0.0,
                          own_roi=float(own[m].sum() / (STAKE * n)) if n else 0.0,
                          avg_price=float(price[m].mean()) if n else 0.0)
    return res


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path("out")
    out.mkdir(exist_ok=True)
    print("1) Mercados resueltos (deportes y política)")
    mk = load_universe()
    tr = polymarket.load_trades(mk, cache_dir=str(DATA / "trades"))
    tr = tr[tr["start"].isin(mk.keys())]
    print(f"   {len(mk):,} mercados | {len(tr):,} operaciones | {tr['wallet'].nunique():,} billeteras")

    won0 = {k: v["outcome0_won"] for k, v in mk.items()}
    pm = wallet_market_pnl(tr, won0)
    print(f"   Comprobación suma cero: PnL total ${pm['pnl'].sum():,.0f} sobre ${pm['vol'].sum():,.0f} de volumen")
    period = pm["start"].map({k: v["period"] for k, v in mk.items()})
    form = wallet_stats(pm[period == "form"])
    ev = wallet_stats(pm[period == "eval"])
    active = form[form["markets"] >= MIN_MKTS]
    print(f"2) Formación ({FORM_A} a {FORM_B}): {len(active):,} billeteras con ≥{MIN_MKTS} mercados; "
          f"{(active['pnl'] > 0).mean():.1%} ganaron")
    both = active.merge(ev[ev["markets"] >= 5], left_index=True, right_index=True,
                        suffixes=("", "_ev"), how="inner")
    rho = both["pnl"].rank().corr(both["pnl_ev"].rank())
    print(f"3) Persistencia: {len(both):,} billeteras en ambos periodos | correlación de rangos = {rho:.3f}")

    ev_mk = {k: v for k, v in mk.items() if v["period"] == "eval"}
    ev_tr = tr[tr["start"].isin(ev_mk.keys())]
    since = ts(EVAL_A)
    rows = []
    for rank_by in ["pnl", "roi"]:
        pool = active if rank_by == "pnl" else active[active["vol"] >= 5_000]
        for n in [10, 50]:
            top = pool.sort_values(rank_by, ascending=False).head(n)
            nxt = ev.reindex(top.index)
            print(f"\n   Top {n} por {rank_by.upper()} en formación: PnL ${top['pnl'].sum():,.0f}, "
                  f"ROI medio {top['roi'].mean():+.1%}")
            print(f"     En evaluación: {nxt['pnl'].notna().sum()} siguieron operando, "
                  f"{(nxt['pnl'] > 0).sum()} ganaron, PnL ${nxt['pnl'].sum():,.0f}")
            for dl, d in DELAYS.items():
                r = copy_sim(ev_tr, ev_mk, set(top.index), d, since)
                for scope, x in r.items():
                    rows.append(dict(ranking=rank_by, top=n, retraso=dl, ambito=scope,
                                     **{k: round(v, 4) for k, v in x.items()}))
                x = r["total"]
                print(f"     copia {dl:>6}: {x['copies']:,} copias, win {x['win_rate']:.1%}, precio {x['avg_price']:.3f}, "
                      f"PnL ${x['pnl']:,.0f} (ROI {x['roi']:+.1%}) | ellos: {x['own_roi']:+.1%} | "
                      + " | ".join(f"{tg} {r[tg]['roi']:+.1%} (n={r[tg]['copies']})" for tg in TAGS))
    pd.DataFrame(rows).to_csv(out / "slowcopy.csv", index=False)
    form.sort_values("pnl", ascending=False).head(100).to_csv(out / "slow_top_wallets.csv")
    print(f"\nResultados en {out.resolve()}")


if __name__ == "__main__":
    main()
