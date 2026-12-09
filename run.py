"""Punto de entrada: entrena en los primeros meses y simula fuera de muestra en los últimos.

Uso:
  python run.py                         # escenario base (mercado naive, comisiones, salida activa)
  python run.py --market informed       # mercado competido
  python run.py --fee-rate 0 --sweep    # tabla de sensibilidad
"""
import argparse
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm

import data
from features import build_windows, subset
from market import delay, quotes
from model import TailModel
from sim import Config, backtest, summarize


def brier(p, y):
    return float(np.mean((p - y) ** 2))


def split(w, test_months):
    ws = pd.DatetimeIndex(w["wstart"])
    cut = (ws.max() - pd.DateOffset(months=test_months)).normalize()
    test = ws >= cut
    return subset(w, ~test), subset(w, test), cut


def run_once(test, fair, informed_fair, market, half_spread, cfg, seed, latency=1, noise_rho=0.9):
    rng = np.random.default_rng(seed)
    book = quotes(test, market, half_spread, rng, informed_fair=informed_fair, noise_rho=noise_rho)
    book = delay(book, latency)
    t, counts = backtest(test, fair, book, cfg)
    return t, summarize(t, counts, cfg), book


def print_summary(s, days):
    print(f"   Mercados analizados {s['markets']:,}")
    print(f"   Saltados sin edge   {s['skipped']:,}")
    print(f"   Vetados por guardia {s['vetoed']:,}")
    print(f"   Operaciones         {s['traded']:,}  ({s['wins']:,} ganadas / {s['losses']:,} perdidas, win rate {s['win_rate']:.1%})")
    print(f"   PnL                 ${s['pnl']:,.2f}  (ROI {s['roi']:.1%} en {days} días, ${s['pnl']/days:,.2f}/día)")
    print(f"   PnL medio/operación ${s['avg_pnl']:,.2f} | comisiones ${s['fees']:,.2f} | max drawdown {s['max_dd']:.1%}")


def run_real(a, test, fair, cut, out):
    import polymarket
    print("4) Precios reales de Polymarket")
    starts = [int(x) for x in polymarket.unix_starts(test)]
    markets = polymarket.load_markets(starts)
    book, mid, has, up_real = polymarket.real_book(test, markets)
    real = subset(dict(test, up=up_real), has)
    f = fair[has]
    mid = mid[has]
    agree = (test["up"][has] == up_real[has]).mean()
    print(f"   mercados con precio real: {has.sum():,} de {len(has):,} | "
          f"resultado Binance = resultado oficial (Chainlink TWAP) en {agree:.1%}")

    q = ~np.isnan(mid)
    y = np.broadcast_to(real["up"][:, None], f.shape).astype(float)
    cal = dict(mercado_real=brier(mid[q], y[q]), bot_tail_model=brier(f[q], y[q]),
               mezcla_50_50=brier((mid[q] + f[q]) / 2, y[q]))
    print("   Calibración en los mismos puntos (Brier, menor = mejor):")
    for k, v in cal.items():
        print(f"     {k:16s} {v:.5f}")
    for lo, hi in [(1, 5), (5, 10), (10, 15)]:
        mm = q & (real["m"] >= lo) & (real["m"] < hi)
        print(f"     quedan {lo:>2}-{hi - 1:>2} min: mercado {brier(mid[mm], y[mm]):.5f} vs bot {brier(f[mm], y[mm]):.5f}  (n={mm.sum():,})")

    days = (pd.DatetimeIndex(real["wstart"]).max() - cut).days + 1
    rows = []
    print("5) Backtest contra precios reales (comisión oficial 0.05·p·(1−p), solo taker)")
    for label, look in [("sin mirar al futuro", False), ("CON mirar al futuro (error típico)", True)]:
        for hs in [0.0, 0.005, 0.01]:
            for fr in [0.0, 0.05]:
                bk, *_ = polymarket.real_book(test, markets, half_spread=hs, lookahead=look)
                bk.bid, bk.ask, bk.depth = bk.bid[has], bk.ask[has], bk.depth[has]
                cfg = Config(bankroll=a.bankroll, fee_rate=fr, exit=a.exit)
                t, c = backtest(real, f, bk, cfg)
                s = summarize(t, c, cfg)
                rows.append(dict(alineacion=label, half_spread=hs, fee_rate=fr, trades=s["traded"],
                                 win_rate=round(s["win_rate"], 3), pnl=round(s["pnl"], 2),
                                 roi=round(s["roi"], 3), max_dd=round(s["max_dd"], 3)))
                if not look and hs == 0.005 and fr == 0.05:
                    print("   Escenario base (spread 1¢, comisión oficial, sin mirar al futuro):")
                    print_summary(s, days)
                    if len(t):
                        t.to_csv(out / "trades_real.csv", index=False)
                        weekly = t.set_index("wstart")["pnl"].resample("W").sum().cumsum()
                        print("   PnL acumulado por semana: " + " → ".join(f"${v:,.0f}" for v in weekly))
                        fig, ax = plt.subplots(figsize=(9, 4))
                        ax.plot(t["wstart"], a.bankroll + t["pnl"].cumsum())
                        ax.axhline(a.bankroll, color="gray", lw=0.8, ls="--")
                        ax.set_title("Capital simulado contra precios reales de Polymarket (oct–nov 2026)")
                        ax.set_ylabel("USD")
                        fig.tight_layout()
                        fig.savefig(out / "equity_real.png", dpi=120)
    sw = pd.DataFrame(rows)
    print("6) Sensibilidad")
    print(sw.to_string(index=False))
    sw.to_csv(out / "sweep_real.csv", index=False)
    (out / "summary_real.json").write_text(json.dumps(dict(calibration=cal, sweep=rows,
                                                            markets=int(has.sum()), outcome_agreement=float(agree)),
                                                       indent=2))
    print(f"Resultados en {out.resolve()}")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--months", type=int, default=6)
    ap.add_argument("--test-months", type=int, default=2)
    ap.add_argument("--market", choices=["naive", "informed"], default="naive")
    ap.add_argument("--half-spread", type=float, default=0.01)
    ap.add_argument("--fee-rate", type=float, default=0.0625)
    ap.add_argument("--exit", choices=["edge", "hold"], default="edge")
    ap.add_argument("--latency", type=int, default=1, help="minutos entre decisión y ejecución (0 = irreal)")
    ap.add_argument("--noise-rho", type=float, default=0.9, help="persistencia del ruido del mercado informed")
    ap.add_argument("--bankroll", type=float, default=10_000.0)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--sweep", action="store_true")
    ap.add_argument("--real", action="store_true", help="operar contra precios reales de Polymarket")
    ap.add_argument("--out", default="out")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(exist_ok=True)

    print("1) Datos")
    df = data.load(months=a.months)
    w = build_windows(df)
    train, test, cut = split(w, a.test_months)
    print(f"   {len(df):,} velas | mercados: train {len(train['up']):,}, test {len(test['up']):,} (desde {cut.date()})")

    print("2) Modelo de colas (entrenado SOLO con train)")
    model = TailModel().fit(train)
    fair = model.fair_up(test)
    informed_fair = TailModel().fit(w).fair_up(test)   # el mercado 'informed' sabe incluso más que el bot

    print("3) Calibración fuera de muestra (Brier, menor = mejor)")
    y = np.broadcast_to(test["up"][:, None], fair.shape).astype(float)
    naive_mid = norm.cdf(test["r"] / (test["sig_mm"] * np.sqrt(test["m"])))
    cal = dict(base_rate=brier(np.full_like(fair, train["up"].mean()), y),
               naive_gaussian=brier(naive_mid, y),
               bot_tail_model=brier(fair, y),
               informed_market=brier(informed_fair, y))
    for k, v in cal.items():
        print(f"   {k:16s} {v:.5f}")
    xi = pd.DataFrame(model.tail_summary())
    print(f"   ξ cola alcista mediana {xi.xi_hi.median():.3f} | ξ cola bajista mediana {xi.xi_lo.median():.3f}")

    if a.real:
        return run_real(a, test, fair, cut, out)

    cfg = Config(bankroll=a.bankroll, fee_rate=a.fee_rate, exit=a.exit)
    print(f"4) Backtest: mercado={a.market}, half_spread={a.half_spread}, fee_rate={a.fee_rate}, "
          f"salida={a.exit}, latencia={a.latency} min")
    t, s, _ = run_once(test, fair, informed_fair, a.market, a.half_spread, cfg, a.seed, a.latency, a.noise_rho)
    days = (pd.DatetimeIndex(test["wstart"]).max() - cut).days + 1
    print(f"   Mercados analizados {s['markets']:,}")
    print(f"   Saltados sin edge   {s['skipped']:,}")
    print(f"   Vetados por guardia {s['vetoed']:,}")
    print(f"   Operaciones         {s['traded']:,}  ({s['wins']:,} ganadas / {s['losses']:,} perdidas, win rate {s['win_rate']:.1%})")
    print(f"   PnL                 ${s['pnl']:,.2f}  (ROI {s['roi']:.1%} en {days} días, ${s['pnl']/days:,.2f}/día)")
    print(f"   PnL medio/operación ${s['avg_pnl']:,.2f} | comisiones ${s['fees']:,.2f} | max drawdown {s['max_dd']:.1%}")

    if len(t):
        t.to_csv(out / "trades.csv", index=False)
        weekly = t.set_index("wstart")["pnl"].resample("W").sum().cumsum()
        print("   PnL acumulado por semana: " + " → ".join(f"${v:,.0f}" for v in weekly))
        fig, ax = plt.subplots(figsize=(9, 4))
        ax.plot(t["wstart"], a.bankroll + t["pnl"].cumsum())
        ax.axhline(a.bankroll, color="gray", lw=0.8, ls="--")
        ax.set_title(f"Capital simulado (fuera de muestra) — mercado {a.market}, fee_rate {a.fee_rate}")
        ax.set_ylabel("USD")
        fig.tight_layout()
        fig.savefig(out / "equity.png", dpi=120)

    result = dict(config=vars(a), calibration=cal, summary=s)
    if a.sweep:
        print("5) Sensibilidad (mismo modelo, distintos supuestos de mercado)")
        rows = []
        # (etiqueta, mercado, latencia, rho del ruido): el primero es el escenario irreal de referencia
        scenarios = [("irreal: ruido independiente, sin latencia", "informed", 0, 0.0),
                     ("mercado gaussiano ingenuo, sin latencia", "naive", 0, 0.9),
                     ("mercado gaussiano ingenuo, latencia 1 min", "naive", 1, 0.9),
                     ("mercado informado, sin latencia", "informed", 0, 0.9),
                     ("mercado informado, latencia 1 min", "informed", 1, 0.9)]
        for label, market, lat, rho in scenarios:
            for fr in [0.0, 0.0625]:
                c = Config(bankroll=a.bankroll, fee_rate=fr, exit=a.exit)
                _, ss, _ = run_once(test, fair, informed_fair, market, a.half_spread, c, a.seed, lat, rho)
                rows.append(dict(escenario=label, fee_rate=fr, trades=ss["traded"],
                                 win_rate=round(ss["win_rate"], 3), pnl=round(ss["pnl"], 2),
                                 roi=round(ss["roi"], 3), max_dd=round(ss["max_dd"], 3)))
        sw = pd.DataFrame(rows)
        print(sw.to_string(index=False))
        sw.to_csv(out / "sweep.csv", index=False)
        result["sweep"] = rows
    (out / "summary.json").write_text(json.dumps(result, indent=2, default=str))
    print(f"Resultados en {out.resolve()}")


if __name__ == "__main__":
    main()
