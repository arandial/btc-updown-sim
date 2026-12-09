"""Libro de órdenes simulado del contrato "Up" (no hay histórico gratuito del libro real).

Modos de formador de mercado:
  naive    : precia con un browniano gaussiano (sin colas, sin flujo de órdenes). Escenario
             FAVORABLE al bot: es exactamente el "bot de libro de texto" que el post dice explotar.
  informed : precia con un modelo de colas tan bueno como el del bot (entrenado con más datos)
             más ruido. Se parece más a un mercado competido por otros bots.
"""
from dataclasses import dataclass

import numpy as np
from scipy.stats import norm


@dataclass
class Book:
    bid: np.ndarray   # mejor bid del contrato Up
    ask: np.ndarray   # mejor ask del contrato Up
    depth: np.ndarray # USD disponibles en el mejor nivel


def ar1_noise(shape, sd, rho, rng):
    """Ruido de precio persistente minuto a minuto (rho=0 -> independiente, irreal y explotable)."""
    e = rng.normal(0.0, sd, shape)
    out = np.empty(shape)
    out[:, 0] = e[:, 0]
    innov = np.sqrt(1.0 - rho ** 2)
    for k in range(1, shape[1]):
        out[:, k] = rho * out[:, k - 1] + innov * e[:, k]
    return out


def quotes(w, mode, half_spread, rng, informed_fair=None, noise=0.02, noise_rho=0.9,
           spread_jitter=0.5, depth_median=1500.0) -> Book:
    shape = w["r"].shape
    if mode == "naive":
        mid = norm.cdf(w["r"] / (w["sig_mm"] * np.sqrt(w["m"])))
    elif mode == "informed":
        mid = informed_fair + ar1_noise(shape, noise, noise_rho, rng)
    else:
        raise ValueError(mode)
    hs = half_spread * rng.lognormal(0.0, spread_jitter, shape)   # el spread varía; a veces se abre >= 3¢
    bid = np.clip(np.floor((mid - hs) * 100) / 100, 0.01, 0.98)
    ask = np.clip(np.ceil((mid + hs) * 100) / 100, 0.02, 0.99)
    ask = np.maximum(ask, bid + 0.01)
    depth = rng.lognormal(np.log(depth_median), 1.0, shape)
    return Book(bid, ask, depth)


def delay(book: Book, lat: int) -> Book:
    """Latencia: la decisión tomada con información del minuto k se ejecuta al libro del minuto k+lat."""
    if lat <= 0:
        return book
    def sh(a, fill):
        out = np.full_like(a, fill)
        out[:, :-lat] = a[:, lat:]
        return out
    # sin libro tras el último minuto: no hay entradas nuevas y se mantiene hasta el vencimiento
    return Book(sh(book.bid, 0.0), sh(book.ask, 1.0), sh(book.depth, 0.0))
