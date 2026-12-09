# Simulador del bot "BTC Up/Down 15 min" (solo simulación, sin dinero real)

Reproduce la estrategia del post de X (modelo de colas con Pareto generalizada + reglas de riesgo)
y la prueba **fuera de muestra** con velas reales de BTC de 1 minuto.

## Cómo correrlo

```powershell
python -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python run.py --market informed --sweep
```

Los datos (velas de Binance y operaciones de Polymarket, ~1 GB) se descargan solos a `data/` la primera
vez y quedan en caché. La gráfica de política se regenera con `plot_politics.py` tras correr `slowcopy.py`.

Opciones útiles: `--market naive|informed`, `--latency 0|1`, `--fee-rate 0`, `--half-spread 0.02`,
`--exit hold|edge`, `--months 6 --test-months 2`. Salidas en `out/`: `trades.csv`, `equity.png`,
`sweep.csv`, `summary.json`.

## Cómo funciona

| Archivo | Qué hace |
|---|---|
| `data.py` | Descarga velas 1m de BTCUSDT de `data.binance.vision` (público) y las cachea en `data/` |
| `features.py` | Arma mercados de 15 min (Up gana si cierre ≥ apertura) y 14 puntos de decisión por mercado |
| `model.py` | Modelo del bot: retorno restante normalizado, por régimen (volatilidad × sesión × flujo), cuerpo empírico + colas GPD |
| `market.py` | Libro de órdenes **simulado** (no hay histórico gratis del libro real): formador gaussiano ingenuo o informado + ruido |
| `sim.py` | Reglas del post: fair ≥ ask + 2.5¢, ¼ Kelly con tope 2 %, veto si spread ≥ 3¢ o libro delgado, salida cuando el libro alcanza al modelo |
| `run.py` | Entrena con jun–sep 2026, prueba con oct–nov 2026, calibración y sensibilidad |

## Resultados (prueba fuera de muestra: 5,952 mercados, 30-sep a 30-nov 2026)

**Calibración (Brier, menor = mejor):** base 0.2498 · gaussiano ingenuo 0.16034 · **modelo de colas del bot 0.16023** · mercado informado 0.16003.
La matemática del post casi no le gana a un modelo gaussiano simple.

**Sensibilidad (capital inicial $10,000, comisión supuesta `0.0625·p·(1−p)` por acción):**

| Escenario | Comisión | Operaciones | Win rate | PnL |
|---|---|---|---|---|
| Irreal: ruido de precio independiente, sin latencia | sí | 2,163 | 57 % | +$73,776 |
| Mercado gaussiano ingenuo, sin latencia | sí | 3,918 | 56 % | +$58,090 |
| Mercado gaussiano ingenuo, latencia 1 min | sí | 5,658 | 41 % | **−$10,000 (quiebra)** |
| Mercado informado, sin latencia | sí | 1,568 | 52 % | +$12,329 (drawdown −62 %) |
| Mercado informado, latencia 1 min | sí | 5,655 | 44 % | **−$10,000 (quiebra)** |
| Mercado informado **sin ruido** (diagnóstico) | sí | 39 | 51 % | −$821 |

## Qué significa

1. **La ganancia no sale del modelo, sale de los supuestos sobre el mercado.** Si la contraparte precia
   como un gaussiano ingenuo o tiene ruido que puedes atrapar antes que nadie, el backtest sale espectacular.
   Contra un mercado bien informado y sin errores, el bot casi no encuentra operaciones y pierde.
2. **Velocidad lo es todo.** Ejecutar con 1 minuto de retraso convierte cada señal en selección adversa: el bot
   compra justo cuando el precio ya se movió en su contra. En la realidad compites con bots en milisegundos.
3. **Un backtest así es fácil de inflar sin querer.** La primera versión ganaba +$875k "contra un mercado
   más listo que el bot". Era un artefacto del ruido simulado. Cifras como las del post probablemente
   vienen de errores como este o simplemente son inventadas.

## Contra precios REALES de Polymarket (`--real`)

```powershell
.venv\Scripts\python run.py --real
```

`polymarket.py` descarga de la API pública (solo lectura) los 5,943 mercados "Bitcoin Up or Down" de 15 min
de oct–nov 2026: resultado oficial (TWAP de 60 s de Chainlink), comisión oficial (`0.05·p·(1−p)`, solo taker)
y el historial de precio del token Up (~1 punto por minuto). Caché en `data/polymarket/`.

**¿Quién pronostica mejor? (Brier, menor = mejor, mismos puntos)**

| Minutos restantes | Mercado real | Bot |
|---|---|---|
| 1–4 | **0.0728** | 0.0879 |
| 5–9 | **0.1521** | 0.1590 |
| 10–14 | **0.2093** | 0.2153 |
| Precios sincronizados ±5 s | **0.1690** | 0.1719 |

El mercado real es mejor que el bot en todos los horizontes. El resultado de Binance coincide con el oficial
solo el 93.7 % de las veces (Chainlink TWAP ≠ precio de Binance), otra fuente de error para un bot así.

**Backtest ($10,000 iniciales):**

| Alineación | Spread / comisión | Operaciones | Win rate | PnL |
|---|---|---|---|---|
| Honesta: opera con el precio publicado después de su dato | 0¢ / sin comisión | 5,919 | 47 % | −$8,803 |
| Honesta | 1¢ / comisión oficial | 5,897 | 43 % | **−$9,995 (quiebra)** |
| Sincronizada ±5 s (muestra chica) | 1¢ / oficial | 573 | 55 % | +$3,832 |
| Sincronizada ±15 s | 1¢ / oficial | 4,430 | 50 % | −$6,872 |
| **Mirando al futuro** (precio de hasta 60 s antes del dato del bot) | 1¢ / oficial | 5,943 | **80 %** | **+$1,863,910** |

La última fila es el error clásico: comparar el dato nuevo de BTC con una cotización vieja. Produce
win rates del 80 % y millones de ganancia, igual que el post. Sin ese error, el bot pierde.
El único margen positivo aparece cuando la cotización va segundos atrasada respecto al bot: eso es
ventaja de **velocidad** (infraestructura de baja latencia), no de la fórmula de colas.

## Copy trading de las billeteras rentables (`copytrade.py`)

```powershell
.venv\Scripts\python copytrade.py
```

Descarga de `data-api.polymarket.com/v2/trades` (pública) **todas** las operaciones (lados taker y maker)
de los 5,941 mercados: 17.1 millones de filas, 26,569 billeteras. Caché en `data/polymarket/trades/`.
PnL por billetera = efectivo de compras/ventas + acciones al vencer × $1. Comprobación: la suma de todas
las billeteras da **$0** sobre $204 M de volumen (juego de suma cero antes de comisiones).

Se eligen las mejores billeteras de **octubre** y se copian en **noviembre**: por cada primera compra de la
billetera en un mercado/resultado, el copiador compra $100 del mismo token al precio de la siguiente
operación real tras el retraso, + 0.5¢ de spread + comisión oficial, y mantiene al vencimiento.

- 3,392 billeteras activas en octubre; solo el 47.7 % ganó dinero.
- Sí hay algo de persistencia (correlación de rangos oct→nov 0.31): **9 de las 10 mejores siguieron ganando**.
  Pero son en buena parte formadores de mercado (40 % de sus mercados compran Up y Down): ganan por
  tamaño, spread, salidas rápidas y reembolsos, no por "acertar" la dirección.

| Grupo copiado (elegido en octubre) | Ellos en noviembre | Copia 2 s | Copia 10 s | Copia 30 s | Copia 60 s |
|---|---|---|---|---|---|
| Top 10, todas | 9 de 10 ganaron, +$80,803 | −5.7 % | −5.2 % | −6.6 % | −6.4 % |
| Top 50, todas | 38 de 47 ganaron, +$205,424 | −3.4 % | −3.5 % | −4.8 % | −5.4 % |
| Top 10, solo direccionales | 2 de 9 ganaron, −$9,081 | −2.4 % | −1.9 % | −2.9 % | −5.0 % |
| Top 50, solo direccionales | 25 de 46 ganaron, +$2,174 | −2.9 % | −2.8 % | −3.7 % | −4.8 % |

(ROI del copiador sobre lo apostado. Top 10 general con 2 s: 17,509 copias de $100 → −$100,673.)

Incluso **copiando gratis** (sin spread ni comisión, 2 s) el resultado es −1 % (top 10 general) y +1 %
(top 10 direccional). Sus entradas, al precio de ellos, rinden solo +0.4 % a +3.8 %: menos que lo que
cuesta copiarlas. Lo que hace rentables a esas billeteras no se ve en "qué compraron".

## Copy trading en mercados lentos: deportes y política (`slowcopy.py`)

```powershell
.venv\Scripts\python slowcopy.py
```

Muestra aleatoria de 1,200 mercados binarios resueltos (vol. $20k–$2M), 300 por categoría y periodo,
de ~60,000 elegibles: 2.3 M operaciones, 79,119 billeteras (caché en `data/slow/`). Comprobación suma
cero: $16 sobre $151 M. La mayoría de estos mercados cobra comisión (se usa la de cada mercado).
Formación: mercados resueltos ago–sep 2026. Evaluación: resueltos oct–nov 2026, copiando solo compras
posteriores al 1-oct, con retrasos de 1 min a 24 h, + 0.5¢ de spread y la comisión del mercado.

- Persistencia baja: correlación de rangos formación→evaluación **0.107** (en BTC 15 min era 0.31).
- Top 10 por PnL: solo 4 de 10 siguieron ganando.

| Copiar (10 min de retraso) | Política | Deportes |
|---|---|---|
| Top 50 por PnL | +33 % (IC 95 % −8 % a +88 %) | −1.6 % (−14 % a +16 %) |
| Top 50 por ROI | +73 % (IC 95 % −36 % a +218 %) | −0.9 % (−13 % a +14 %) |
| **50 billeteras al azar** (30 repeticiones) | −3.4 % (rango −46 % a +51 %) | −6.3 % (rango −22 % a +15 %) |

(IC = intervalo bootstrap remuestreando mercados. Detalle por retraso en `out/slowcopy.csv`.)

![Copy trading en política](out/politica_copytrading.png)

Sin los 5 mercados más ganadores, las mismas 712 copias pierden −$10,401 (con ellos: +$23,690).

**Lectura honesta:** en deportes, copiar no supera a cero. En política aparecen ROI altos, pero **5 mercados
explican más del 100 % de la ganancia** (conteo de tuits de Elon Musk y posts de Trump: apuestas a
probabilidad baja que salieron) y todos los intervalos incluyen pérdidas. Copiar billeteras al azar da
resultados igual de extremos. Con esta muestra no se puede distinguir habilidad de suerte.

## Límites

- El historial real es ~1 precio por minuto y es precio medio, no el libro: spread y profundidad siguen siendo supuestos.
- No modela cuántas órdenes se llenan realmente ni la competencia de otros bots por la misma cotización.
- Los escenarios del libro simulado (`--market`) quedan como referencia de cómo los supuestos inflan resultados.
