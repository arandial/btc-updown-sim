"""Gráfica de copy trading en política: PnL acumulado (con y sin los 5 mercados más ganadores)
y comparación contra copiar billeteras al azar. Requiere haber corrido slowcopy.py (usa su caché).

Uso:  python plot_politics.py   ->  out/politica_copytrading.png
"""
import sys; sys.stdout.reconfigure(encoding="utf-8")
import numpy as np, pandas as pd, matplotlib
import matplotlib.dates
matplotlib.use("Agg"); import matplotlib.pyplot as plt
import slowcopy as s, polymarket
from copytrade import wallet_market_pnl, wallet_stats

BLUE, ORANGE, GRAY, TXT, TXT2, GRID = "#257de0", "#f47230", "#9c9c9c", "#191919", "#666666", "#e6e6e6"
mk = s.load_universe()
tr = polymarket.load_trades(mk, cache_dir=str(s.DATA / "trades")); tr = tr[tr["start"].isin(mk.keys())]
pm = wallet_market_pnl(tr, {k: v["outcome0_won"] for k, v in mk.items()})
per = pm["start"].map({k: v["period"] for k, v in mk.items()})
active = wallet_stats(pm[per == "form"]); active = active[active["markets"] >= s.MIN_MKTS]
ev_mk = {k: v for k, v in mk.items() if v["period"] == "eval" and v["tag"] == "politics"}
ev_tr = tr[tr["start"].isin(ev_mk.keys())]; since = s.ts(s.EVAL_A)

def detail(wallets, delay=600):
    t = ev_tr[ev_tr["outcome"].isin([0, 1])]
    keys = np.array(sorted(ev_mk)); kidx = {k: i for i, k in enumerate(keys)}
    closed = np.array([ev_mk[k]["closed_t"] for k in keys]); w0 = np.array([ev_mk[k]["outcome0_won"] for k in keys])
    fr = np.array([ev_mk[k]["fee_rate"] for k in keys]); fe = np.array([ev_mk[k]["fee_exp"] for k in keys])
    mi = t["start"].map(kidx).to_numpy(np.int64); key = mi*2 + t["outcome"].to_numpy(np.int64); tt = t["t"].to_numpy(np.int64)
    o = np.lexsort((tt, key)); comp = key[o]*10**10 + tt[o]; tk, tt2, tp = key[o], tt[o], t["price"].to_numpy(float)[o]
    sig = t[t["wallet"].isin(wallets) & (t["side"] == 1) & (t["t"] >= since)].sort_values("t").groupby(["wallet","start","outcome"], observed=True).head(1)
    smi = sig["start"].map(kidx).to_numpy(np.int64); so = sig["outcome"].to_numpy(np.int64); sk = smi*2+so
    j = np.searchsorted(comp, sk*10**10 + sig["t"].to_numpy(np.int64) + delay); jc = np.minimum(j, len(comp)-1)
    ok = (j < len(comp)) & (tk[jc] == sk) & (tt2[jc] < closed[smi]); p = np.clip(tp[jc] + s.SLIP, .001, .999); ok &= p < .99
    won = np.where(so == 0, w0[smi], ~w0[smi]); sh = s.STAKE/p
    pnl = np.where(won, sh, 0) - s.STAKE - sh*fr[smi]*(p*(1-p))**fe[smi]
    return pd.DataFrame(dict(slug=[ev_mk[k]["slug"] for k in keys[smi]], closed=pd.to_datetime(closed[smi], unit="s", utc=True), pnl=pnl))[ok]

def roi(d): return d.pnl.sum() / (s.STAKE * len(d))
def boot(d, n=2000):
    rng = np.random.default_rng(1); g = d.groupby("slug")["pnl"].agg(["sum", "count"]); a, c = g["sum"].to_numpy(), g["count"].to_numpy()
    i = rng.integers(0, len(g), (n, len(g))); r = a[i].sum(1) / (s.STAKE * c[i].sum(1)); return np.percentile(r, [2.5, 97.5])

top_pnl = detail(set(active.sort_values("pnl", ascending=False).head(50).index))
top_roi = detail(set(active[active["vol"] >= 5000].sort_values("roi", ascending=False).head(50).index))
top5 = top_pnl.groupby("slug")["pnl"].sum().nlargest(5).index
rng = np.random.default_rng(3)
rand = [roi(detail(set(rng.choice(active.index.to_numpy(), 50, replace=False)))) for _ in range(30)]

plt.rcParams.update({"font.size": 10, "text.color": TXT, "axes.labelcolor": TXT2, "xtick.color": TXT2, "ytick.color": TXT2,
                     "axes.edgecolor": GRID, "axes.spines.top": False, "axes.spines.right": False})
fig, (a1, a2) = plt.subplots(2, 1, figsize=(10, 8.6), gridspec_kw={"height_ratios": [1.5, 1], "hspace": 0.55})

# Panel 1: PnL acumulado en el tiempo
for d, color, ls, name in [(top_pnl, BLUE, "-", "Todas las copias"), (top_pnl[~top_pnl.slug.isin(top5)], ORANGE, "--", "Sin los 5 mercados más ganadores")]:
    c = d.sort_values("closed"); y = c.pnl.cumsum()
    a1.plot(c.closed, y, color=color, lw=2, ls=ls, label=name)
    a1.annotate(f"{name}: {'−' if y.iloc[-1] < 0 else '+'}${abs(y.iloc[-1]):,.0f}", (c.closed.iloc[-1], y.iloc[-1]), xytext=(6, 0), textcoords="offset points",
                va="center", fontsize=9, color=TXT)
a1.axhline(0, color=TXT2, lw=0.8)
a1.grid(axis="y", color=GRID, lw=0.8); a1.set_axisbelow(True)
a1.set_ylabel("PnL acumulado (USD)")
a1.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{'−' if v < 0 else ''}${abs(v):,.0f}"))
a1.set_title("Copiar a las 50 billeteras más rentables en política (10 min de retraso, $100 por copia)",
             loc="left", fontsize=11.5, fontweight="bold", color=TXT, pad=22)
a1.text(0, 1.02, f"{len(top_pnl):,} copias en {top_pnl.slug.nunique()} mercados resueltos oct–nov 2026. "
        "4 de los 5 mercados que más ganaron son conteos de tuits/posts de Musk y Trump.", transform=a1.transAxes, fontsize=9, color=TXT2)
a1.legend(loc="upper left", frameon=False, fontsize=9)
a1.set_xlim(right=c.closed.max() + pd.Timedelta(days=20))
a1.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%d %b"))
import matplotlib.dates

# Panel 2: ROI vs línea base aleatoria
yj = np.random.default_rng(5).uniform(-0.12, 0.12, len(rand))
a2.scatter(np.array(rand) * 100, yj, s=40, color=GRAY, edgecolor="white", lw=1.5, zorder=3, label="Copiar 50 billeteras al azar (30 repeticiones)")
for yy, d, name in [(1, top_pnl, "Top 50 por PnL"), (2, top_roi, "Top 50 por ROI")]:
    lo, hi = boot(d) * 100; r = roi(d) * 100
    a2.plot([lo, hi], [yy, yy], color=BLUE, lw=2, solid_capstyle="round", zorder=2)
    a2.scatter([r], [yy], s=70, color=BLUE, edgecolor="white", lw=2, zorder=3)
    a2.annotate(f"{name}: {r:+.0f}%  (IC 95% {lo:+.0f}% a {hi:+.0f}%)", (hi, yy), xytext=(8, 0), textcoords="offset points", va="center", fontsize=9)
a2.axvline(0, color=TXT2, lw=0.8)
a2.set_yticks([0, 1, 2], ["Al azar", "Top 50 PnL", "Top 50 ROI"])
a2.set_ylim(-0.6, 2.6); a2.set_xlim(-60, 330)
a2.grid(axis="x", color=GRID, lw=0.8); a2.set_axisbelow(True)
a2.set_xlabel("Retorno sobre lo apostado (%)")
a2.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:+.0f}%"))
a2.set_title("¿Habilidad o suerte? Los intervalos incluyen pérdidas y el azar da resultados igual de extremos",
             loc="left", fontsize=11.5, fontweight="bold", color=TXT, pad=10)
a2.legend(loc="lower right", frameon=False, fontsize=9)
fig.savefig("out/politica_copytrading.png", dpi=140, bbox_inches="tight", facecolor="white")
print("ok", round(roi(top_pnl)*100,1), round(roi(top_roi)*100,1), round(np.mean(rand)*100,1), list(top5))
