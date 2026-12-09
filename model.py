"""Modelo de probabilidad del bot: cuerpo empírico + colas con Pareto generalizada (GPD).

Retorno restante normalizado:  z = rem / (sig * sqrt(m))
"Up" gana si rem >= -r   <=>   z >= x,  con x = -r / (sig * sqrt(m))

Se ajusta una distribución de z por régimen ("misma energía"): terciles de volatilidad x
sesión de 6 h x signo del flujo de órdenes (pumps y dumps por separado).
Para x más allá del cuantil u de cada cola:  P(Z > x) ≈ p_u * [1 + ξ (x-u)/β]^(-1/ξ)
"""
import numpy as np
from scipy.stats import genpareto

N_BUCKETS = 3 * 4 * 2


class TailModel:
    def __init__(self, tail_q=0.10, min_samples=500):
        self.tail_q = tail_q
        self.min_samples = min_samples
        self.dists = {}

    def bucket(self, w):
        vol = np.digitize(w["sig"], self.vol_edges)                     # 0..2
        sess = np.broadcast_to((w["hour"] // 6)[:, None], vol.shape)    # 0..3
        flow = (w["flow"] >= 0).astype(int)                             # 0 dump, 1 pump
        return vol * 8 + sess * 2 + flow

    @staticmethod
    def _fit_one(z, q):
        z = np.sort(z)
        u_lo, u_hi = np.quantile(z, [q, 1 - q])
        hi_exc = z[z > u_hi] - u_hi
        lo_exc = u_lo - z[z < u_lo]
        c_hi, _, s_hi = genpareto.fit(hi_exc, floc=0)
        c_lo, _, s_lo = genpareto.fit(lo_exc, floc=0)
        return dict(z=z, u_lo=u_lo, u_hi=u_hi, p_hi=len(hi_exc) / len(z), p_lo=len(lo_exc) / len(z),
                    hi=(c_hi, s_hi), lo=(c_lo, s_lo), n=len(z))

    def fit(self, w):
        self.vol_edges = np.quantile(w["sig"][:, 0], [1 / 3, 2 / 3])
        z = w["rem"] / (w["sig"] * np.sqrt(w["m"]))
        b = self.bucket(w)
        self.pooled = self._fit_one(z.ravel(), self.tail_q)
        for k in range(N_BUCKETS):
            zk = z[b == k]
            self.dists[k] = self._fit_one(zk, self.tail_q) if len(zk) >= self.min_samples else self.pooled
        return self

    @staticmethod
    def _survival(d, x):
        """P(Z >= x) para una distribución ajustada."""
        out = 1.0 - np.searchsorted(d["z"], x, side="left") / d["n"]
        hi = x > d["u_hi"]
        lo = x < d["u_lo"]
        c, s = d["hi"]
        out[hi] = d["p_hi"] * genpareto.sf(x[hi] - d["u_hi"], c, 0, s)
        c, s = d["lo"]
        out[lo] = 1.0 - d["p_lo"] * genpareto.sf(d["u_lo"] - x[lo], c, 0, s)
        return out

    def fair_up(self, w):
        x = -w["r"] / (w["sig"] * np.sqrt(w["m"]))
        b = self.bucket(w)
        out = np.empty_like(x)
        for k in np.unique(b):
            mask = b == k
            out[mask] = self._survival(self.dists[k], x[mask])
        return np.clip(out, 0.005, 0.995)

    def tail_summary(self):
        rows = []
        for k, d in self.dists.items():
            rows.append(dict(bucket=k, vol=k // 8, session=(k % 8) // 2, flow="pump" if k % 2 else "dump",
                             n=d["n"], xi_hi=d["hi"][0], xi_lo=d["lo"][0]))
        return rows
