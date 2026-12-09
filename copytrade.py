"""Backtest de copy trading en los mercados BTC Up/Down 15 min de Polymarket, con operaciones reales.

1. PnL real de cada billetera por mercado: efectivo de compras/ventas + acciones que tenía al vencer x $1.
   (Acciones negativas = vendió lo que creó partiendo $1 en Up+Down; la cuenta las trata bien.)
2. Formación (octubre): se eligen las billeteras más rentables con al menos MIN_MKTS mercados.
3. Evaluación (noviembre): ¿siguen ganando? Y si las copias: por cada primera compra de la billetera
   en un (mercado, resultado), el copiador compra $STAKE del mismo token al precio de la SIGUIENTE
   operación real tras el retraso, + medio spread + comisión oficial 0.05·p·(1−p), y mantiene al vencimiento.

Uso:  python copytrade.py
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import data
import polymarket
from features import build_windows
from run import split

SPLIT = pd.Timestamp("2026-11-01", tz="UTC").timestamp()
MIN_MKTS = 50
STAKE = 100.0
SLIP = 0.005          # medio spread: el copiador compra al ask
FEE_RATE = 0.05
DELAYS = [2, 10, 30, 60]


def wallet_market_pnl(tr, up_won):
    tr = tr[tr["outcome"].isin([0, 1])]
    flow = tr["side"] * tr["size"]
    g = pd.DataFrame({"wallet": tr["wallet"], "start": tr["start"],
                      "cash": -flow * tr["price"],
                      "sh_up": np.where(tr["outcome"] == 0, flow, 0.0),
                      "sh_dn": np.where(tr["outcome"] == 1, flow, 0.0),
                      "vol": tr["price"] * tr["size"],
                      "buy_up": (tr["outcome"] == 0) & (tr["side"] == 1),
                      "buy_dn": (tr["outcome"] == 1) & (tr["side"] == 1)})
    pm = g.groupby(["wallet", "start"], observed=True).agg(
        cash=("cash", "sum"), sh_up=("sh_up", "sum"), sh_dn=("sh_dn", "sum"), vol=("vol", "sum"),
        buy_up=("buy_up", "any"), buy_dn=("buy_dn", "any")).reset_index()
    won = pm["start"].map(up_won).astype(float)
    pm["pnl"] = pm["cash"] + pm["sh_up"] * won + pm["sh_dn"] * (1 - won)
    pm["two_sided"] = pm["buy_up"] & pm["buy_dn"]
    return pm


def wallet_stats(pm):
    s = pm.groupby("wallet", observed=True).agg(pnl=("pnl", "sum"), markets=("start", "nunique"),
                                                vol=("vol", "sum"), two_sided=("two_sided", "mean"))
    s["roi"] = s["pnl"] / s["vol"].where(s["vol"] > 0)
    return s


def copy_sim(tr_eval, wallets, up_won, delay):
    """Copia la primera compra de cada billetera por (mercado, resultado)."""
    tr = tr_eval[tr_eval["outcome"].isin([0, 1])]
    tape = tr[["start", "outcome", "t", "price"]].sort_values(["start", "outcome", "t"])
    key = tape["start"].to_numpy(np.int64) * 2 + tape["outcome"].to_numpy(np.int64)
    comp = key * 10**6 + (tape["t"].to_numpy(np.int64) - tape["start"].to_numpy(np.int64) + 200_000)
    tape_t = tape["t"].to_numpy(np.int64)
    tape_p = tape["price"].to_numpy(float)

    sig = tr[tr["wallet"].isin(wallets) & (tr["side"] == 1)].sort_values("t")
    sig = sig.groupby(["wallet", "start", "outcome"], observed=True).head(1)
    s_key = sig["start"].to_numpy(np.int64) * 2 + sig["outcome"].to_numpy(np.int64)
    s_start = sig["start"].to_numpy(np.int64)
    s_t = sig["t"].to_numpy(np.int64)
    q = s_key * 10**6 + (s_t + delay - s_start + 200_000)
    idx = np.searchsorted(comp, q, side="left")
    ok = idx < len(comp)
    idx_c = np.minimum(idx, len(comp) - 1)
    ok &= (key[idx_c] == s_key) & (tape_t[idx_c] < s_start + 900)

    price = np.clip(tape_p[idx_c] + SLIP, 0.001, 0.999)
    ok &= price < 0.999
    won = sig["start"].map(up_won).to_numpy(bool) == (sig["outcome"].to_numpy() == 0)
    shares = STAKE / price
    fees = shares * FEE_RATE * price * (1 - price)
    pnl = np.where(won, shares, 0.0) - STAKE - fees
    # referencia: lo que ganó la billetera en esas mismas entradas, a su propio precio y sin comisión
    own = np.where(won, STAKE / sig["price"].to_numpy(float), 0.0) - STAKE
    return dict(copies=int(ok.sum()), win_rate=float(won[ok].mean()) if ok.any() else 0.0,
                pnl=float(pnl[ok].sum()), roi=float(pnl[ok].sum() / (STAKE * ok.sum())) if ok.any() else 0.0,
                own_roi=float(own[ok].sum() / (STAKE * ok.sum())) if ok.any() else 0.0,
                avg_price=float(price[ok].mean()) if ok.any() else 0.0)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = Path("out")
    out.mkdir(exist_ok=True)
    w = build_windows(data.load(months=6))
    _, test, _ = split(w, 2)
    markets = polymarket.load_markets([int(s) for s in polymarket.unix_starts(test)])
    markets = {s: m for s, m in markets.items() if m.get("outcome_up") in ("0", "1")}
    up_won = {s: m["outcome_up"] == "1" for s, m in markets.items()}
    tr = polymarket.load_trades(markets)
    tr = tr[tr["start"].isin(up_won.keys())]
    print(f"1) {len(tr):,} operaciones | {tr['wallet'].nunique():,} billeteras | {tr['start'].nunique():,} mercados")

    pm = wallet_market_pnl(tr, up_won)
    form = wallet_stats(pm[pm["start"] < SPLIT])
    ev = wallet_stats(pm[pm["start"] >= SPLIT])
    active = form[form["markets"] >= MIN_MKTS]
    print(f"2) Octubre: {len(active):,} billeteras activas (≥{MIN_MKTS} mercados); "
          f"{(active['pnl'] > 0).mean():.1%} ganaron dinero")

    both = active.merge(ev[ev["markets"] >= 20], left_index=True, right_index=True,
                        suffixes=("", "_nov"), how="inner")
    rho = both["pnl"].rank().corr(both["pnl_nov"].rank())
    print(f"3) Persistencia: {len(both):,} billeteras activas en ambos meses | "
          f"correlación de rangos PnL oct vs nov = {rho:.3f}")

    rows = []
    for label, pool in [("todas", active), ("solo direccionales (<20% mercados en ambos lados)",
                                            active[active["two_sided"] < 0.2])]:
        for n in [10, 50]:
            top = pool.sort_values("pnl", ascending=False).head(n)
            nov = ev.reindex(top.index)
            print(f"\n   Top {n} de octubre — {label}:")
            print(f"     PnL octubre ${top['pnl'].sum():,.0f} | mercados en ambos lados {top['two_sided'].mean():.0%}")
            print(f"     En noviembre: {nov['pnl'].notna().sum()} siguieron operando, "
                  f"{(nov['pnl'] > 0).sum()} ganaron, PnL total ${nov['pnl'].sum():,.0f}")
            for d in DELAYS:
                r = copy_sim(tr[tr["start"] >= SPLIT], set(top.index), up_won, d)
                rows.append(dict(grupo=label, top=n, retraso_s=d, **{k: round(v, 4) for k, v in r.items()}))
                print(f"     copia con {d:>2}s de retraso: {r['copies']:,} copias, win {r['win_rate']:.1%}, "
                      f"precio medio {r['avg_price']:.3f}, PnL ${r['pnl']:,.0f} (ROI {r['roi']:+.1%}) "
                      f"| ellos en esas entradas: {r['own_roi']:+.1%}")
    pd.DataFrame(rows).to_csv(out / "copytrade.csv", index=False)
    form.sort_values("pnl", ascending=False).head(100).to_csv(out / "top_wallets_oct.csv")
    print(f"\nResultados en {out.resolve()}")


if __name__ == "__main__":
    main()
