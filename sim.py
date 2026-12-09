"""Motor de backtest con las reglas de riesgo del post.

- Entra solo si fair >= ask + 2.5¢ (en Up o en Down; comprar Down a (1 - bid_up)).
- Tamaño: 1/4 de Kelly, tope 2% del capital, y nunca más que la profundidad del libro.
- Veto si spread >= 3¢ o libro delgado.
- Salida "edge": vende al bid cuando el libro alcanza al modelo (bid >= fair) o el modelo
  se voltea; si no, mantiene hasta el vencimiento. Salida "hold": siempre al vencimiento.
- Una operación por mercado; los mercados no se solapan, el capital se actualiza en serie.
"""
from dataclasses import dataclass

import numpy as np
import pandas as pd

from features import K


@dataclass
class Config:
    bankroll: float = 10_000.0
    min_edge: float = 0.025
    kelly: float = 0.25
    cap: float = 0.02
    max_spread: float = 0.03
    min_depth: float = 200.0
    fee_rate: float = 0.0625   # comisión taker por acción = fee_rate * p * (1-p)  (supuesto, ajustable)
    exit: str = "edge"


def fee(shares, price, rate):
    return shares * rate * price * (1.0 - price)


def backtest(w, fair_up, book, cfg: Config):
    bank = cfg.bankroll
    trades = []
    n_skip = n_veto = 0
    W = len(w["up"])
    for i in range(W):
        pos = None
        vetoed = False
        done = False
        for k in range(K):
            fu = fair_up[i, k]
            bid, ask = book.bid[i, k], book.ask[i, k]
            if pos is None:
                for side, p, a in (("UP", fu, ask), ("DOWN", 1.0 - fu, 1.0 - bid)):
                    if p < a + cfg.min_edge:
                        continue
                    if ask - bid >= cfg.max_spread or book.depth[i, k] < cfg.min_depth:
                        vetoed = True
                        continue
                    f = (p - a) / (1.0 - a)
                    stake = min(cfg.kelly * f, cfg.cap) * bank
                    stake = min(stake, book.depth[i, k])
                    shares = stake / a
                    entry_fee = fee(shares, a, cfg.fee_rate)
                    bank -= stake + entry_fee
                    pos = dict(i=i, side=side, k_in=k, price=a, fair=p, shares=shares,
                               cost=stake, fees=entry_fee, bank_before=bank + stake + entry_fee)
                    break
            elif cfg.exit == "edge":
                p_side = fu if pos["side"] == "UP" else 1.0 - fu
                b_side = bid if pos["side"] == "UP" else 1.0 - ask
                if b_side >= p_side:
                    exit_fee = fee(pos["shares"], b_side, cfg.fee_rate)
                    bank += pos["shares"] * b_side - exit_fee
                    pos.update(k_out=k, exit_price=b_side, fees=pos["fees"] + exit_fee, how="sold")
                    trades.append(pos)
                    pos, done = None, True
                    break
            if done:
                break
        if pos is not None:
            won = bool(w["up"][i]) == (pos["side"] == "UP")
            payout = pos["shares"] * (1.0 if won else 0.0)
            bank += payout
            pos.update(k_out=K, exit_price=1.0 if won else 0.0, how="settled")
            trades.append(pos)
        elif not done:
            if vetoed:
                n_veto += 1
            else:
                n_skip += 1

    t = pd.DataFrame(trades)
    if len(t):
        t["pnl"] = t["shares"] * t["exit_price"] - t["cost"] - t["fees"]
        t["wstart"] = pd.to_datetime(w["wstart"][t["i"].to_numpy()], utc=True)
        t["up_won"] = w["up"][t["i"].to_numpy()]
    return t, dict(markets=W, skipped=n_skip, vetoed=n_veto, traded=len(t), final_bank=bank)


def summarize(t, counts, cfg: Config):
    s = dict(counts)
    if not len(t):
        s.update(wins=0, losses=0, win_rate=0.0, pnl=0.0, roi=0.0, max_dd=0.0, fees=0.0, avg_pnl=0.0)
        return s
    eq = cfg.bankroll + t["pnl"].cumsum()
    peak = np.maximum.accumulate(np.r_[cfg.bankroll, eq.to_numpy()])[1:]
    s.update(
        wins=int((t["pnl"] > 0).sum()),
        losses=int((t["pnl"] <= 0).sum()),
        win_rate=float((t["pnl"] > 0).mean()),
        pnl=float(t["pnl"].sum()),
        roi=float(t["pnl"].sum() / cfg.bankroll),
        max_dd=float(((eq - peak) / peak).min()),
        fees=float(t["fees"].sum()),
        avg_pnl=float(t["pnl"].mean()),
        avg_entry=float(t["price"].mean()),
        sold_early=float((t["how"] == "sold").mean()),
    )
    return s
