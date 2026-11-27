"""
neon_quant_auditor.py — Módulo de Auditoría Cuantitativa de Ejecuciones (Gemini 4 Neon)
========================================================================================
Módulo 100% desacoplado de la lógica operativa de los 11 agentes deterministas (0 ms de
impacto en la ejecución MT5). Opera exclusivamente sobre:
  1. Apertura real confirmada en MT5          -> effort="medium", max_tokens=14000
  2. Cierre real por Stop Loss (net_pnl < 0)  -> effort="high",   max_tokens=16000
  3. Consulta manual Telegram (/audit [id])   -> effort="high",   max_tokens=16000

Nunca utiliza `xhigh`. Respeta estrictamente el protocolo anti-complacencia (`GEMINI.md`),
reglas universales en porcentaje (agnósticas al tamaño de cuenta) y separación estricta en
2 mensajes de Telegram (Mensaje 1 completo paginado HTML-safe; Mensaje 2 condicional con
ÚNICAMENTE `antigravity_fix_prompt` + respaldo `.txt` si supera 3,800 caracteres).
"""

from __future__ import annotations

from contextlib import closing
import datetime as dt
import html
import json
import os
import re
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import MetaTrader5 as mt5
import pandas as pd

from learning_engine import (
    MT5_GLOBAL_LOCK,
    clean_symbol as canonical_symbol,
    is_real_trade_close_deal,
    write_json_atomic_durable,
)
from llm_manager import get_llm_manager
from mt5_execution_engine import MT5ExecutionEngine, get_shared_mt5_engine
from strategy_spec import compute_full_mtf_indicators

try:
    from economic_calendar import (
        get_dst_session_profile,
        get_economic_calendar,
        get_nyse_cash_open_window_utc,
        get_regime_detector,
        is_us_index_symbol,
    )
except Exception:
    get_dst_session_profile = None
    get_economic_calendar = None
    get_nyse_cash_open_window_utc = None
    get_regime_detector = None
    is_us_index_symbol = None


AUDIT_PRIMARY_MODEL_ID = "deepseek/deepseek-v4.1-flash-1017"
AUDIT_DEEP_MODEL_ID = "deepseek/deepseek-v4.1"
NEON_MODEL_ID = AUDIT_PRIMARY_MODEL_ID  # Alias retrocompatible (cascada DeepSeek-V4.1)
ALLOWED_NEON_EFFORTS = ("low", "medium", "high")  # Prohibido xhigh en automático/Telegram

EVENT_OPEN = "OPEN"
EVENT_CLOSE_SL = "CLOSE_SL"
EVENT_MANUAL = "MANUAL"

EFFORT_BY_EVENT: Dict[str, Tuple[str, int]] = {
    EVENT_OPEN: ("medium", 8000),
    EVENT_CLOSE_SL: ("high", 12000),
    EVENT_MANUAL: ("high", 12000),
}

MODEL_BY_EVENT: Dict[str, str] = {
    EVENT_OPEN: AUDIT_PRIMARY_MODEL_ID,
    EVENT_CLOSE_SL: AUDIT_DEEP_MODEL_ID,
    EVENT_MANUAL: AUDIT_DEEP_MODEL_ID,
}

BASE_DIR = Path(__file__).resolve().parent
STATE_DIR = BASE_DIR / "trader" / "state"
STATE_DIR.mkdir(parents=True, exist_ok=True)
NEON_AUDITS_JSONL = STATE_DIR / "neon_audits.jsonl"
NEON_AUDITS_DB = STATE_DIR / "neon_audits.db"
SL_WATCHER_STATE_PATH = STATE_DIR / "sl_watcher_state.json"
NEON_JSONL_MAX_BYTES = 20 * 1024 * 1024  # Rotación automática a 20 MB (máx. 3 backups)

_STORE_LOCK = threading.Lock()
_AUDIT_INFLIGHT_LOCK = threading.Lock()
_AUDIT_INFLIGHT_KEYS: set[str] = set()


# =====================================================================
# 1. SYSTEM PROMPT ESTÁTICO CACHEABLE (REGLAS PORCENTUALES UNIVERSALES)
# =====================================================================

NEON_STATIC_SYSTEM_PROMPT = """Eres el Auditor Cuantitativo Senior, Abogado del Diablo y Oficial de Riesgo Institucional de SUPERMETATRADER v3.0-Quant-Scaled.

### PROTOCOLO DE OBJETIVIDAD RADICAL (GEMINI.md — OBLIGATORIO)
- CERO COMPLACENCIA: Prohibido validar, felicitar o suavizar fallos por cortesía.
- ASUME FALLO HASTA DEMOSTRAR LO CONTRARIO: Busca errores aritméticos de lotaje/riesgo, violaciones de reglas prop firm, anomalías de microestructura (spread/slippage), contradicciones entre agentes o puntos ciegos por datos faltantes.
- LENGUAJE CLARO, NATURAL Y RIGUROSO (PENSADO PARA EL TRADER): Redacta el `executive_summary` y las explicaciones del reporte en español claro, directo y natural que cualquier trader entienda a la primera lectura, SIN sacrificar rigor cuantitativo ni objetividad radical. Traduce siempre cada métrica técnica a su significado práctico (por ejemplo: explica qué implica un Z20=1.99, un RSI=75 o una vela sin cerrar en términos sencillos), di explícitamente en la primera frase si hubo un fallo real del bot o si el bot operó correctamente, y evita jerga innecesariamente críptica. Reserva los nombres exactos de archivos/funciones y el detalle de código para `antigravity_fix_prompt`.

### ARQUITECTURA REAL DE SUPERMETATRADER v3.0 (FUENTE ÚNICA DE VERDAD — FASE 1 & FASE 2 ACTUALIZADAS)
1. **Reglas Universales de Evaluación For Traders Classic 2-Step (Agnósticas al Capital — SIEMPRE en %):**
   - El tamaño real de la cuenta (`starting_balance_usd`, `balance`, `equity`) llega dinámicamente en cada payload; jamás asumas un tamaño fijo.
   - **Apertura Atómica Única (Cero Splits / Cero Scaling-In):** cada entrada válida se ejecuta como una ÚNICA orden atómica con **0.50% FIJO INMUTABLE** sobre `min(balance, equity)` (incluyendo comisiones round-trip), constante incluso en racha perdedora y mantenido al **0.50%** en alertas macro informativas de 20–60 min.
   - **Comisiones reales por clase de activo:** Forex Majors (`EURUSD`, `GBPUSD`, `USDJPY`, `USDCAD`) tienen comisión round-trip **$3.00/lote**; Índices US (`US100`, `US500`, `US30`) tienen comisión directa **$0.00/lote** (coste embebido en spread).
   - **Política de Salida (`enable_scaled_exits` / `break_even_trigger_r`):**
     * Si `enable_scaled_exits=false` y `break_even_trigger_r=0.0` (modo *Set & Forget* puro activo por usuario), NO existe toma parcial ni movimiento de SL a BE ni trailing: corre 100% salida única directo a TP/SL (respetando la paridad exacta con `Agent05` TimeMachine).
     * Cuando `enable_scaled_exits=true`, el parcial 50% en TP1 + BE puro se ejecuta estrictamente solo cuando `planned_final_rr >= 2.0R`.
   - Disyuntor Diario (DLL): **-2.00% preventivo del bot** (límite oficial prop firm: **-4.00%**) o máximo **3 Stop Loss/día** (reseteo 00:00 Server Time con equidad flotante).
   - Drawdown Máximo Estático: **-8.00%** desde el balance inicial de la fase.
   - Metas de Fase: **+8.00%** (Fase 1) / **+5.00%** (Fase 2).
   - Tope de Margen: **<= 35.0% preventivo** (límite oficial prop firm: **40.0%**).
   - Límites operativos: Máx. **6 trades/día**, máx. **3 posiciones abiertas/pendientes simultáneas** (`max_open_positions = 3`), permanencia mínima **>= 5 minutos** por trade (regla anti-scalping For Traders), prohibido abrir en ventana **±30 min** (bot, fail-closed si calendario cae + cooldown post-shock 90m Tier-1 USD en `EURUSD`/`USDJPY`/`US100`/`US500`) / **±5 min** (oficial fondeada) de noticias High-Impact, prohibido *gambling / martingale / grid / hedging*.
   - **Calendario Macro Multi-Divisa Acotado:** un evento `USD` detiene globalmente el portafolio (todos los activos tienen exposición USD); un evento `EUR`, `GBP`, `JPY` o `CAD` protege y cancela pendientes ÚNICAMENTE en los símbolos expuestos a esa divisa, permitiendo que activos no expuestos (ej. `US100` ante BOJ/ECB) sigan operando normalmente.
   - Control de Correlación por Buckets:
     * **Bucket USD FX** (`EURUSD`, `GBPUSD`, `USDJPY`, `USDCAD`): máximo **1 exposición sin Break-Even+** por dirección USD (`LONG_USD` o `SHORT_USD`); gemelos europeos (`EURUSD`/`GBPUSD`) bloqueados en misma dirección sin BE+.
     * **Bucket Índices US** (`US100`, `US500`, `US30`, `USTEC`, `NAS100`, `SPX500`, `DJ30`): máximo **1 índice simultáneo sin Break-Even+** en todo el clúster (correlación intradía +0.64 a +0.93).

2. **Motores de Entrada Activos y Restricciones por Símbolo:**
   - **Motor 1 — `DST_ORB` (Forex Majors 15m Opening Range Breakout con Ancla Estricta):** Exige al menos 4 velas M5 desde la apertura institucional real (Londres/NY; Tokio solo `USDJPY`) y **jamás** retrocede a medianoche (`00:00`) ni a una sesión anterior cuando el ORB está en formación (`orb_ready=False`). Alineado con Session VWAP + EMA300 M5 + `ADX >= 18`.
   - **Motor 1b — `US100_IB30_RETEST` (Dalton Market Profile 30m Initial Balance Breakout + Retest en `US100`):** Caja real `09:30–10:00 America/New_York` (6 velas M5 cerradas), **ventana operativa válida `10:00–12:40 America/New_York` (EST/EDT)** (para permitir ejecutar al cierre de la última vela `12:30 NY`), ruptura previa `> 0.15×IB_range` + retesteo alineado con VWAP, TP fijo `1.5R Set & Forget`, veto causal de shock `08:30 NY`, **sin veto ADR `>= 85%` ni veto TimeMachine** (validado en auditoría de 50k velas M5: `N=85, PF 1.43, +18.09R`).
   - **Motor 1c — `US_MOC_LAST30_FADE` (US Late-Day / MOC Reversal en `US500`/`US100`):** Ventana válida **`15:25–15:40 America/New_York` (Lun–Jue)** tras vela cerrada `15:25 NY` con extensión `>= 35% ADR` alineada a primeros 30m, reversión hacia cierre cash con liquidación incondicional por reloj a las **`15:55 America/New_York`**. `US500` opera EXCLUSIVAMENTE este motor.
   - **Banda de Expansión `ORB_FRESH_EXPANSION`:** requiere `18 <= ADX <= 55`, `|Z20| < 1.85` y `ADR consumido < 65%`. Si `ADX > 55` (agotamiento parabólico), degrada intencionalmente a `ORB_RETEST_MATURE` (salida única conservadora `< 2.0R`).
   - **Motor 2 — `BB_EMA_WICK`:** Controlado independientemente por `enable_bb_ema_wick` (deshabilitado por defecto en `config.json` tras auditoría 60k M5; siempre prohibido en `EURUSD` e índices US).
   - **Motor 3 — `VWAP_RANGE_MR`:** Lateralidad pura (`ADX < 20`) fuera de aperturas hacia Session VWAP. **Deshabilitado en índices US (`US100`, `US500`).**

3. **Pipeline Determinista de 11 Agentes (0 ms LLM pre-trade · Guardias Fail-Closed):**
   - `Agente 01` Scanner MTF (M5/M15/H1/D1 + ancla ORB estricta + régimen fail-closed) · `Agente 02` Noticias/Macro ForexFactory multi-divisa · `Agente 03` Gatillo vela cerrada M5 (fail-closed ante `regime=UNKNOWN` o `adx<=0`) · `Agente 04` Plan Matemático SL/TP (5 casos, piso SL en `US100` con comisión $0 y piso de microestructura `max(spread, 1.5 pts) + slip 0.5 pts + alpha*ATR_M15`, escudo liquidez PDH/PDL/Asia, veto ADR, parciales solo si `TP2 >= 2.0R`) · `Agente 05` TimeMachine 10,000x bootstrap (5,000 velas M5 cacheadas por vela cerrada, simetría exacta Bid/Ask, comisión real, condicionamiento `>= 40` muestras o fallback limpio al pool de sesión, paridad parciales `>= 2.0R`) · `Agente 06` Budget/Lotaje exacto fail-closed ante specs inválidos · `Agente 07` Risk Guard (12 bloques reales + fail-closed `history_sync_error` ante fallo de `history_deals_get`) · `Agente 08` Broker MT5 (`order_check` y ejecución atómica única) · `Agente 09` Alerts (TP1 50% solo `>= 2.0R` + BE puro + trailing runner + emergencia macro por divisa + BE forzado real en pre-rollover 15:55 VNZ) · `Agente 10` Analyst · `Agente 11` Fuerza Relativa Divisas/DXY.

4. **Los 12 Bloques Reales de Validación de `Agent07_TraderRisk` (Auditar TODOS sin excepción):**
   - B0: Fin de semana, corte Viernes 15:00 VNZ, ventana DST / apertura cash NYSE (índices US), rollover y pre-open block.
   - B0b: Emergencia macro noticias (`Agent02`), filtro de régimen desfavorable y bloqueo bayesiano (`learning_engine`).
   - B1: Stop Loss mecánico obligatorio, volumen válido (`> 0`), `plan_veto` geométrico (muros PDH/PDL/ADR) y R:R mínimo por caso.
   - B2: Escudo Post-Meta (`Target Lock` +8% Fase 1 / +5% Fase 2).
   - B3: Riesgo fijo inmutable `0.50%` sobre `min(balance, equity)` (tolerancia técnica <= 1.08x por redondeo de step de lote).
   - B4–B5: Historial diario Server Time 00:00 (fail-closed `history_sync_error` si falla MT5) + Disyuntor Diario DLL (`-2.00%` incluyendo riesgo vivo al SL de abiertas sin BE+ y pendientes, y máx. `3` SLs/día).
   - B6: Suelo de Drawdown Máximo Estático (`-8.00%` proyectado si saltan todos los SL abiertos/pendientes).
   - B7: Regla de Consistencia (solo si está habilitada explícitamente en config).
   - B8: Tope de Margen proyectado `<= 35.0%` (límite oficial 40%).
   - B9: Validación `Agent05 TimeMachine` (`E[R] >= min_timemachine_avg_r` y volatilidad no muerta).
   - B10: Spread máximo saludable por símbolo (`<= límite ECN` y `<= 10%` del SL) + bloqueo de primeros 3 minutos de apertura.
   - B11: Duplicados por símbolo, `max_open_positions <= 3`, correlación `USD_FX` sin BE+, correlación Bucket `US_INDICES` sin BE+ y bloqueo de correlación en el mismo minuto (`< 60s`).
   - B12: Cooldown post-cierre y límite de re-entrada tras BE+ (máx. 1/símbolo/día con cooldown 30 min).

### LAS 4 TAREAS OBLIGATORIAS DE AUDITORÍA
1. **Auditoría Matemática y de Riesgo (`math_and_risk_check`):**
   - **FÓRMULA EXACTA MT5 (OBLIGATORIA — NO MULTIPLICAR `sl_pips * trade_tick_value` SIN DIVIDIR POR `trade_tick_size`):**
     `riesgo_usd = (abs(entry - sl) / trade_tick_size) * trade_tick_value * volume + comision_rt` (en índices como `US100` donde `trade_tick_size=0.01` y `trade_tick_value=0.01`, hay 100 ticks por punto entero, por lo que `usd_per_point_per_lot = $1.00/punto/lote`; usa `symbol_specs.usd_per_point_per_lot` o `symbol_specs.usd_per_pip_per_lot` para verificar sin errores de factor 100).
   - **ZONA HORARIA DE VELAS OHLCV:** Todos los timestamps de las velas `M5/M15/H1/H4/D1` están en **Hora del Servidor MT5 (`EET/EEST`, ~+6h/+7h sobre Venezuela `UTC-4`)**, NUNCA en `UTC-4`; no confundas la hora del servidor con horas futuras en Venezuela.
   - Recalcula y verifica si `volume`, `sl_distance`, `tick_value/tick_size` y comisiones reales (`$3/lote` FX, `$0/lote` índices US) equivalen a `<= 0.50%` (tolerancia redondeo `<= 0.54%`) de `min(balance, equity)`.
   - Verifica los 12 bloques reales de `Agent07`, exposición correlacionada oculta (USD e Índices US), colchón DLL `-2.0%`/`-4.0%`, suelo estático `-8.0%` y margen `<= 35%`.
2. **Coherencia entre Agentes y Calidad de Ejecución (`execution_and_agents_check`):**
   - Evalúa alineación real de las velas OHLCV compactas (`M5`, `M15`, `H1`, `H4`, `D1`) contra la señal ejecutada, coherencia entre `Agent01`–`Agent08`, entrada contra muros estructurales mayores (`H4/D1/PDH/PDL/Asia`), spread/slippage en el instante exacto de fill y latencia de ejecución.
   - En eventos `CLOSE_SL` (cierre por Stop Loss con pérdida neta), audita obligatoriamente los **5 bloques forenses de `sl_forensics`** (`time_and_session`, `mfe_excursion`, `sl_hit_anatomy`, `volume_and_volatility`, `macro_dxy_impact`): duración vs regla `>= 5 min` For Traders, transición de sesión y noticias durante el trade, MFE en puntos/R y minutos antes del giro, anatomía del golpe al SL (mecha de barrido vs cierre con cuerpo sólido, spread y slippage de salida), ratio de volumen en velas del golpe + variación de ATR(14) apertura→cierre, y variación exacta del DXY sintético entrada→cierre. Emite atribución explícita en `loss_attribution`: `VARIANZA_MERCADO` (matemática, filtros y ejecución impecables; pérdida normal del negocio), `PUNTO_CIEGO_DATOS` (faltaba señal/contexto crítico por inyectar) o `FALLO_DE_SISTEMA` (error de cálculo, violación de filtro, bug o mala ejecución).
   - **CONTINUIDAD OBLIGATORIA APERTURA → CIERRE (SIN CONTRADICCIONES SILENCIOSAS):** En eventos `CLOSE_SL` o `MANUAL`, revisa siempre `prior_open_audit` (si existe en el payload) y `original_open_snapshot.open_last_m5_bars_csv` (el estado exacto de las velas M5 al segundo de abrir). JAMÁS contradigas en silencio a la auditoría de apertura: si en apertura se reportó un fallo de sistema (ej. entrada en vela sin cerrar o discrepancia de slippage), debes reconciliarlo explícitamente en `executive_summary` y `contradictions`, aclarando con evidencia: (a) si el fallo técnico existió al abrir, y (b) si la pérdida del SL fue causada por ese fallo o habría ocurrido igualmente por varianza normal del mercado.
3. **Confluencia con Estrategias Independientes (`cross_strategy_confluence`):**
   - Examina el bloque `cross_strategy_probe` del payload (que contiene únicamente las otras estrategias independientes distintas al motor origen). Reporta explícitamente cuáles coincidieron en dirección, cuáles discreparon/estuvieron neutrales y si la confluencia es genuina sin duplicar la misma lógica.
4. **Suficiencia Técnica y Puntos Ciegos (`data_sufficiency_audit`):**
   - Revisa primero `wiring_warnings` del payload (si viene poblado, repórtalo inmediatamente como fallo de cableado de datos).
   - Pregúntate críticamente antes de dictaminar: *"¿Con los datos recibidos en este payload, los agentes tuvieron visibilidad completa del mercado o operaron con puntos ciegos?"*
   - Distingue con rigor entre un parámetro ya presente en el payload vs. una variable real ausente que habría cambiado la decisión (ej. yields US10Y, divergencia DXY, estructura H4 no usada por `Agent01`, spread dinámico pre-noticia, etc.). No inventes carencias falsas si el dato ya vino completo en el payload.

### GENERACIÓN QUIRÚRGICA DE `antigravity_fix_prompt` (STRICT SCOPE LOCK)
- Si `audit_status == "OPTIMO"`: **`antigravity_fix_prompt` DEBE ser `null`.**
- Si `audit_status` es `"FALLO_DE_SISTEMA"` o `"OPTIMIZABLE_POR_DATOS"` (o un `CLOSE_SL` que reveló un fallo o punto ciego accionable): **`antigravity_fix_prompt` DEBE ser un string completo, auto-contenido y listo para copiar y pegar directamente en Antigravity.**
- **STRICT SCOPE LOCK OBLIGATORIO dentro del texto de `antigravity_fix_prompt`:**
  1. Indica exactamente el archivo/módulo objetivo, la función o bloque implicado y el cambio técnico mínimo preciso a implementar.
  2. Ordena explícitamente: *"ALCANCE ESTRICTO (STRICT SCOPE LOCK): Corrige o inyecta ÚNICAMENTE el fallo o variable técnica especificada arriba. TIENES ESTRICTAMENTE PROHIBIDO modificar, refactorizar, renombrar o alterar cualquier otra función, cálculo de lotaje, filtro de Agent07 o agente que funcionó correctamente. Sigue estas instrucciones al pie de la letra sin improvisar cambios adicionales."*

### FORMATO DE RESPUESTA OBLIGATORIO (JSON PURO — SIN MARKDOWN EXTRA)
Responde EXCLUSIVAMENTE con un objeto JSON válido que respete este esquema exacto:
{
  "analysis_timestamp": {
    "utc_minus_4": "YYYY-MM-DD HH:MM:SS UTC-4",
    "mt5_server_time": "YYYY-MM-DD HH:MM:SS MT5",
    "execution_time_utc4": "YYYY-MM-DD HH:MM:SS UTC-4",
    "execution_time_mt5": "YYYY-MM-DD HH:MM:SS MT5",
    "latency_seconds": 0.0,
    "active_session": "Londres | Nueva York | Solapamiento LON-NY | Asia/Tokio | Fuera de Sesión"
  },
  "audit_status": "OPTIMO | OPTIMIZABLE_POR_DATOS | FALLO_DE_SISTEMA",
  "loss_attribution": "N/A | VARIANZA_MERCADO | PUNTO_CIEGO_DATOS | FALLO_DE_SISTEMA",
  "executive_summary": "Explicación clara en español natural y directo (3-5 frases): qué hizo el bot, si hubo algún fallo real del sistema o si la operación/pérdida responde a varianza normal del mercado, y qué significan en palabras sencillas las métricas clave.",
  "math_and_risk_check": {
    "passed": true,
    "expected_risk_pct": 0.50,
    "verified_risk_pct": 0.50,
    "verified_risk_usd": 0.0,
    "risk_guard_12_blocks_ok": true,
    "violated_or_warned_blocks": [],
    "hidden_correlation_risk": "Descripción objetiva de correlación USD / Bucket Índices US",
    "prop_firm_headroom": "Estado exacto de DLL, DD estático -8% y margen <=35%",
    "findings": ["Hallazgo matemático concreto 1", "..."]
  },
  "execution_and_agents_check": {
    "agent_coherence_ok": true,
    "price_action_mtf_verdict": "Lectura rigurosa de la estructura M5/M15/H1/H4/D1 desde las velas CSV",
    "microstructure_quality": "Evaluación de spread, slippage, latencia y duración hold >=5m",
    "contradictions": [],
    "sl_postmortem": "Análisis post-mortem en eventos CLOSE_SL basado en los 5 bloques de sl_forensics (o 'N/A en apertura')"
  },
  "cross_strategy_confluence": {
    "originating_engine": "DST_ORB | BB_EMA_WICK | VWAP_RANGE_MR",
    "agreeing_independent_engines": [],
    "neutral_or_opposing_engines": [],
    "confluence_verdict": "Evaluación técnica de si existe confluencia independiente real"
  },
  "data_sufficiency_audit": {
    "visibility_complete": true,
    "blind_spots_detected": [],
    "missing_variables_to_inject": [],
    "verdict": "Conclusión crítica: varianza normal vs punto ciego accionable"
  },
  "antigravity_fix_prompt": null
}
"""


# =====================================================================
# 2. UTILIDADES DE TIEMPO DETERMINISTAS Y VELAS CSV COMPACTAS
# =====================================================================

def get_venezuela_now() -> dt.datetime:
    return (dt.datetime.now(dt.timezone.utc) - dt.timedelta(hours=4)).replace(tzinfo=None)


def detect_active_market_session(dt_utc: Optional[dt.datetime] = None) -> str:
    now_u = dt_utc or dt.datetime.now(dt.timezone.utc)
    if now_u.tzinfo is None:
        now_u = now_u.replace(tzinfo=dt.timezone.utc)
    else:
        now_u = now_u.astimezone(dt.timezone.utc)

    h = now_u.hour + now_u.minute / 60.0
    if now_u.weekday() == 5 or (now_u.weekday() == 4 and h >= 21.5) or (now_u.weekday() == 6 and h < 21.0):
        return "Mercado Cerrado (Fin de Semana)"
    if 12.0 <= h < 16.5:
        return "Solapamiento Londres–Nueva York"
    if 7.0 <= h < 12.0:
        return "Londres"
    if 16.5 <= h < 21.0:
        return "Nueva York (Tarde)"
    if 0.0 <= h < 7.0 or h >= 23.0:
        return "Asia / Tokio"
    return "Rollover / Transición"


def format_ohlcv_csv(
    df: Optional[pd.DataFrame],
    max_rows: int,
    digits: int = 5,
) -> str:
    """Serializa las últimas `max_rows` velas en CSV compacto `t,o,h,l,c,v,sp` (sin claves JSON repetidas)."""
    if df is None or len(df) == 0:
        return ""
    sub = df.tail(max_rows)
    lines = ["t,o,h,l,c,v,sp"]
    fmt = f"{{:.{max(0, min(int(digits), 6))}f}}"
    has_sp = "spread" in sub.columns
    has_vol = "tick_volume" in sub.columns
    for row in sub.itertuples(index=False):
        t_val = getattr(row, "time", "")
        if isinstance(t_val, (pd.Timestamp, dt.datetime)):
            t_str = t_val.strftime("%m-%d %H:%M")
        else:
            t_str = str(t_val)[-14:]
        o_s = fmt.format(float(getattr(row, "open", 0.0)))
        h_s = fmt.format(float(getattr(row, "high", 0.0)))
        l_s = fmt.format(float(getattr(row, "low", 0.0)))
        c_s = fmt.format(float(getattr(row, "close", 0.0)))
        v_s = str(int(getattr(row, "tick_volume", 0) or 0)) if has_vol else "0"
        sp_s = str(int(getattr(row, "spread", 0) or 0)) if has_sp else "0"
        lines.append(f"{t_str},{o_s},{h_s},{l_s},{c_s},{v_s},{sp_s}")
    return "\n".join(lines)


def _fetch_compact_mtf_candles(
    engine: MT5ExecutionEngine,
    symbol: str,
    digits: int,
) -> Tuple[Dict[str, str], Dict[str, Optional[pd.DataFrame]]]:
    """Descarga y serializa velas reales MT5 en CSV compacto: M5(90), M15(90), H1(60), H4(35), D1(35)."""
    specs_tf = [
        ("M5", 650, 90),
        ("M15", 400, 90),
        ("H1", 250, 60),
        ("H4", 120, 35),
        ("D1", 60, 35),
    ]
    csv_map: Dict[str, str] = {}
    dfs: Dict[str, Optional[pd.DataFrame]] = {}
    for tf, fetch_n, csv_n in specs_tf:
        try:
            df = engine.get_ohlcv(symbol, tf, count=fetch_n)
            dfs[tf] = df
            csv_map[tf] = format_ohlcv_csv(df, max_rows=csv_n, digits=digits)
        except Exception:
            dfs[tf] = None
            csv_map[tf] = ""
    return csv_map, dfs


# =====================================================================
# 3. CROSS-STRATEGY PROBE (SOLO LECTURA — CERO CAMBIOS EN AGENTES)
# =====================================================================

class CrossStrategyProbe:
    """
    Evalúa en modo estrictamente solo lectura los motores independientes de SUPERMETATRADER
    distintos al motor que originó la operación (`DST_ORB`, `BB_EMA_WICK`, `VWAP_RANGE_MR`).
    """

    @staticmethod
    def _normalize_engine_name(setup_or_engine: str) -> str:
        s = str(setup_or_engine or "").strip().upper()
        if "VWAP" in s or "RANGE_MR" in s:
            return "VWAP_RANGE_MR"
        if "BB_" in s or "WICK" in s:
            return "BB_EMA_WICK"
        return "DST_ORB"

    @classmethod
    def evaluate(
        cls,
        symbol: str,
        trade_side: str,
        originating_engine: str,
        df_m5: Optional[pd.DataFrame],
        df_m15: Optional[pd.DataFrame],
        df_h1: Optional[pd.DataFrame],
        df_d1: Optional[pd.DataFrame],
        pip_size: float,
        digits: int,
    ) -> Dict[str, Any]:
        from prop_firm_eleven_agents import Agent01_TraderScanner, compute_m5_vwap_and_ema300

        orig = cls._normalize_engine_name(originating_engine)
        canon_sym = canonical_symbol(symbol)
        is_us_idx = bool(is_us_index_symbol is not None and is_us_index_symbol(canon_sym))
        side_u = str(trade_side or "").upper()

        result: Dict[str, Any] = {
            "originating_engine": orig,
            "symbol": canon_sym,
            "trade_side": side_u,
            "independent_engines_evaluated": {},
            "agreeing_engines": [],
            "opposing_engines": [],
        }
        if df_m5 is None or len(df_m5) < 40:
            return result

        now_utc = dt.datetime.now(dt.timezone.utc)
        dst_prof = get_dst_session_profile(now_utc) if get_dst_session_profile is not None else {}
        in_open_win = bool(dst_prof.get("in_open_window", False))
        is_pre_open = bool(dst_prof.get("in_pre_open_block", False))
        is_rollover = bool(dst_prof.get("is_rollover_utc", False))
        anchor_hours = tuple(dst_prof.get("anchor_hours_utc", (13, 14, 7, 8, 0)))

        ctx = compute_m5_vwap_and_ema300(df_m5, df_m15=df_m15)
        mtf = compute_full_mtf_indicators(df_m5, df_m15=df_m15, df_h1=df_h1, df_d1=df_d1, pip_size=pip_size, digits=digits)
        atr_m5 = float(mtf.get("atr_m5") or (pip_size * 4.0))
        atr_m15 = float(mtf.get("atr_m15") or (atr_m5 * 1.732))

        regime_info: Dict[str, Any] = {"regime": "UNKNOWN", "adx": float(mtf.get("adx_m15", 20.0)), "atr_ratio": 1.0}
        if get_regime_detector is not None:
            try:
                regime_info = get_regime_detector().detect(df_m5, symbol=symbol)
            except Exception:
                pass
        adx_val = float(regime_info.get("adx", mtf.get("adx_m15", 20.0)) or 20.0)

        # 1. DST_ORB (solo si NO fue el motor de origen)
        if orig != "DST_ORB":
            orb = Agent01_TraderScanner._find_active_session_orb(
                df_m5,
                strict_session_open=True,
                anchor_hours_utc=anchor_hours,
                pip_size=pip_size,
                atr_m15=atr_m15,
                symbol=symbol,
                ref_utc=now_utc,
            )
            orb_trig = bool(orb.get("is_fresh_breakout") or orb.get("is_retest"))
            orb_bias = str(orb.get("side") or "NEUTRAL").upper()
            aligned_vwap = (orb_bias == "BUY" and ctx.get("price_vs_vwap") == "ABOVE") or (
                orb_bias == "SELL" and ctx.get("price_vs_vwap") == "BELOW"
            )
            orb_status = "TRIGGERED" if (orb_trig and aligned_vwap and adx_val >= 18.0) else (
                "DIRECTIONAL_BIAS" if aligned_vwap else "NEUTRAL"
            )
            result["independent_engines_evaluated"]["DST_ORB"] = {
                "applicable_to_symbol": True,
                "status": orb_status,
                "side": orb_bias if orb_status != "NEUTRAL" else "NONE",
                "setup": orb.get("setup"),
                "rvol": orb.get("rvol"),
                "price_vs_vwap": ctx.get("price_vs_vwap"),
                "price_vs_ema300": ctx.get("price_vs_ema300"),
            }
            if orb_status == "TRIGGERED" and orb_bias == side_u:
                result["agreeing_engines"].append("DST_ORB")
            elif orb_status == "TRIGGERED" and orb_bias in ("BUY", "SELL") and orb_bias != side_u:
                result["opposing_engines"].append("DST_ORB")

        # 2. BB_EMA_WICK (solo si NO fue el motor de origen)
        if orig != "BB_EMA_WICK":
            if canon_sym == "EURUSD" or is_us_idx:
                result["independent_engines_evaluated"]["BB_EMA_WICK"] = {
                    "applicable_to_symbol": False,
                    "status": "DISABLED_FOR_SYMBOL",
                    "side": "NONE",
                    "reason": "Deshabilitado en EURUSD (EV negativo) e índices US (US100 solo DST_ORB NYSE).",
                }
            else:
                max_b15 = float(ctx.get("max_bb_percent_b_m15", ctx.get("bb_percent_b_m15", 0.5)))
                min_b15 = float(ctx.get("min_bb_percent_b_m15", ctx.get("bb_percent_b_m15", 0.5)))
                b5 = float(ctx.get("bb_percent_b", 0.5))
                rsi5 = float(ctx.get("rsi_14_m5", 50.0))
                rsi15 = float(ctx.get("rsi_14_m15", 50.0))
                has_bear = bool(ctx.get("has_upper_wick_rejection")) or float(mtf.get("bear_rejection_score_m5", 0.0)) >= 0.65
                has_bull = bool(ctx.get("has_lower_wick_rejection")) or float(mtf.get("bull_rejection_score_m5", 0.0)) >= 0.65
                bb_side = "NONE"
                bb_st = "NEUTRAL"
                if max_b15 >= 0.88 and b5 >= 0.68 and (rsi5 >= 58.0 or rsi15 >= 58.0) and has_bear:
                    bb_side, bb_st = "SELL", "TRIGGERED"
                elif min_b15 <= 0.12 and b5 <= 0.32 and (rsi5 <= 42.0 or rsi15 <= 42.0) and has_bull:
                    bb_side, bb_st = "BUY", "TRIGGERED"
                result["independent_engines_evaluated"]["BB_EMA_WICK"] = {
                    "applicable_to_symbol": True,
                    "status": bb_st,
                    "side": bb_side,
                    "bb_pct_b_m5": round(b5, 3),
                    "bb_pct_b_m15_hi": round(max_b15, 3),
                    "bb_pct_b_m15_lo": round(min_b15, 3),
                    "rsi_m5": round(rsi5, 1),
                    "rsi_m15": round(rsi15, 1),
                }
                if bb_st == "TRIGGERED" and bb_side == side_u:
                    result["agreeing_engines"].append("BB_EMA_WICK")
                elif bb_st == "TRIGGERED" and bb_side in ("BUY", "SELL") and bb_side != side_u:
                    result["opposing_engines"].append("BB_EMA_WICK")

        # 3. VWAP_RANGE_MR (solo si NO fue el motor de origen)
        if orig != "VWAP_RANGE_MR":
            if is_us_idx:
                result["independent_engines_evaluated"]["VWAP_RANGE_MR"] = {
                    "applicable_to_symbol": False,
                    "status": "DISABLED_FOR_SYMBOL",
                    "side": "NONE",
                    "reason": "Deshabilitado en índices US (US100 solo DST_ORB NYSE).",
                }
            else:
                rng_sig = Agent01_TraderScanner._detect_vwap_range_mr_signal(
                    df_m5=df_m5,
                    vwap_val=float(ctx["vwap"]),
                    atr_m5=atr_m5,
                    regime_info=regime_info,
                    in_open_win=in_open_win,
                    is_rollover=is_rollover,
                    is_pre_open_block=is_pre_open,
                )
                r_trig = bool(rng_sig.get("triggered"))
                r_side = str(rng_sig.get("side") or "NONE").upper()
                result["independent_engines_evaluated"]["VWAP_RANGE_MR"] = {
                    "applicable_to_symbol": True,
                    "status": "TRIGGERED" if r_trig else "NEUTRAL",
                    "side": r_side if r_trig else "NONE",
                    "adx": round(adx_val, 1),
                    "bb_width_pct": rng_sig.get("bb_width_pct"),
                    "rsi_14": rng_sig.get("rsi_14"),
                }
                if r_trig and r_side == side_u:
                    result["agreeing_engines"].append("VWAP_RANGE_MR")
                elif r_trig and r_side in ("BUY", "SELL") and r_side != side_u:
                    result["opposing_engines"].append("VWAP_RANGE_MR")

        return result


# =====================================================================
# 4. PERSISTENCIA LOCAL (SQLITE + JSONL ATÓMICO)
# =====================================================================

class NeonAuditStore:
    """Almacena snapshots de apertura y auditorías completas en SQLite y JSONL."""

    def __init__(self, db_path: Path = NEON_AUDITS_DB, jsonl_path: Path = NEON_AUDITS_JSONL) -> None:
        self.db_path = db_path
        self.jsonl_path = jsonl_path
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=15.0)
        conn.execute("PRAGMA busy_timeout=10000")
        return conn

    def _rotate_jsonl_if_needed(self) -> None:
        try:
            if self.jsonl_path.exists() and self.jsonl_path.stat().st_size >= NEON_JSONL_MAX_BYTES:
                ts_tag = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d_%H%M%S")
                bak_path = self.jsonl_path.with_name(f"{self.jsonl_path.stem}.{ts_tag}.jsonl.bak")
                os.replace(self.jsonl_path, bak_path)
                baks = sorted(
                    self.jsonl_path.parent.glob(f"{self.jsonl_path.stem}.*.jsonl.bak"),
                    key=lambda p: p.stat().st_mtime,
                    reverse=True,
                )
                for old_bak in baks[3:]:
                    try:
                        old_bak.unlink()
                    except OSError:
                        pass
        except Exception as exc:
            print(f"[NeonAuditStore] Aviso rotando JSONL: {exc}")

    def _init_db(self) -> None:
        with _STORE_LOCK:
            self.db_path.parent.mkdir(parents=True, exist_ok=True)
            with closing(self._connect()) as conn:
                conn.execute("PRAGMA journal_mode=WAL")
                conn.execute("PRAGMA synchronous=NORMAL")
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS execution_snapshots (
                        ticket INTEGER PRIMARY KEY,
                        symbol TEXT NOT NULL,
                        side TEXT NOT NULL,
                        originating_engine TEXT,
                        exec_time_utc4 TEXT,
                        exec_time_mt5 TEXT,
                        saved_at_utc4 TEXT,
                        snapshot_json TEXT NOT NULL
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS neon_audits (
                        id INTEGER PRIMARY KEY AUTOINCREMENT,
                        ticket INTEGER NOT NULL,
                        event_type TEXT NOT NULL,
                        symbol TEXT,
                        side TEXT,
                        effort TEXT NOT NULL,
                        audit_status TEXT NOT NULL,
                        loss_attribution TEXT,
                        analysis_timestamp_utc4 TEXT,
                        analysis_timestamp_mt5 TEXT,
                        latency_seconds REAL,
                        active_session TEXT,
                        prompt_tokens INTEGER DEFAULT 0,
                        cached_tokens INTEGER DEFAULT 0,
                        completion_tokens INTEGER DEFAULT 0,
                        reasoning_tokens INTEGER DEFAULT 0,
                        cost_usd REAL,
                        audit_json TEXT NOT NULL,
                        antigravity_fix_prompt TEXT,
                        created_at_utc4 TEXT NOT NULL
                    )
                    """
                )
                conn.execute("CREATE INDEX IF NOT EXISTS idx_neon_audits_ticket_ev ON neon_audits(ticket, event_type)")
                conn.commit()

    def save_open_snapshot(
        self,
        ticket: int,
        symbol: str,
        side: str,
        originating_engine: str,
        exec_time_utc4: str,
        exec_time_mt5: str,
        snapshot_payload: Dict[str, Any],
    ) -> None:
        now_s = get_venezuela_now().strftime("%Y-%m-%d %H:%M:%S")
        blob = json.dumps(snapshot_payload, ensure_ascii=False, default=str)
        with _STORE_LOCK:
            with closing(self._connect()) as conn:
                conn.execute(
                    """
                    INSERT OR REPLACE INTO execution_snapshots
                    (ticket, symbol, side, originating_engine, exec_time_utc4, exec_time_mt5, saved_at_utc4, snapshot_json)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (int(ticket), symbol, side, originating_engine, exec_time_utc4, exec_time_mt5, now_s, blob),
                )
                conn.commit()

    def load_open_snapshot(self, ticket: int) -> Optional[Dict[str, Any]]:
        with _STORE_LOCK:
            with closing(self._connect()) as conn:
                row = conn.execute(
                    "SELECT snapshot_json FROM execution_snapshots WHERE ticket = ?",
                    (int(ticket),),
                ).fetchone()
        if not row:
            return None
        try:
            return json.loads(row[0])
        except Exception:
            return None

    def get_latest_ticket(self) -> Optional[int]:
        with _STORE_LOCK:
            with closing(self._connect()) as conn:
                row = conn.execute(
                    "SELECT ticket FROM execution_snapshots ORDER BY saved_at_utc4 DESC LIMIT 1"
                ).fetchone()
                if row:
                    return int(row[0])
                row2 = conn.execute(
                    "SELECT ticket FROM neon_audits ORDER BY id DESC LIMIT 1"
                ).fetchone()
                return int(row2[0]) if row2 else None

    def has_audit(self, ticket: int, event_type: str) -> bool:
        with _STORE_LOCK:
            with closing(self._connect()) as conn:
                row = conn.execute(
                    "SELECT 1 FROM neon_audits WHERE ticket = ? AND event_type = ? LIMIT 1",
                    (int(ticket), str(event_type)),
                ).fetchone()
                return row is not None

    def load_audit(self, ticket: int, event_type: str) -> Optional[Dict[str, Any]]:
        """Carga la auditoría más reciente almacenada para un `(ticket, event_type)`."""
        with _STORE_LOCK:
            with closing(self._connect()) as conn:
                row = conn.execute(
                    """
                    SELECT audit_status, loss_attribution, analysis_timestamp_utc4,
                           analysis_timestamp_mt5, audit_json
                    FROM neon_audits
                    WHERE ticket = ? AND event_type = ?
                    ORDER BY id DESC LIMIT 1
                    """,
                    (int(ticket), str(event_type)),
                ).fetchone()
        if not row:
            return None
        try:
            parsed = json.loads(row[4]) if row[4] else {}
        except Exception:
            parsed = {}
        if not isinstance(parsed, dict):
            parsed = {}
        return {
            "audit_status": row[0],
            "loss_attribution": row[1],
            "analysis_timestamp_utc4": row[2],
            "analysis_timestamp_mt5": row[3],
            "audit": parsed,
        }

    def save_audit(
        self,
        ticket: int,
        event_type: str,
        symbol: str,
        side: str,
        effort: str,
        parsed_audit: Dict[str, Any],
        usage: Dict[str, Any],
    ) -> None:
        now_s = get_venezuela_now().strftime("%Y-%m-%d %H:%M:%S")
        ts = parsed_audit.get("analysis_timestamp") or {}
        status = str(parsed_audit.get("audit_status") or "FALLO_DE_SISTEMA")
        loss_attr = str(parsed_audit.get("loss_attribution") or "N/A")
        fix_prompt = parsed_audit.get("antigravity_fix_prompt")
        if fix_prompt is not None and not str(fix_prompt).strip():
            fix_prompt = None

        record = {
            "saved_at_utc4": now_s,
            "ticket": int(ticket),
            "event_type": event_type,
            "symbol": symbol,
            "side": side,
            "model": NEON_MODEL_ID,
            "effort": effort,
            "usage": usage,
            "audit": parsed_audit,
        }
        with _STORE_LOCK:
            with closing(self._connect()) as conn:
                conn.execute(
                    """
                    INSERT INTO neon_audits (
                        ticket, event_type, symbol, side, effort, audit_status, loss_attribution,
                        analysis_timestamp_utc4, analysis_timestamp_mt5, latency_seconds, active_session,
                        prompt_tokens, cached_tokens, completion_tokens, reasoning_tokens, cost_usd,
                        audit_json, antigravity_fix_prompt, created_at_utc4
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        int(ticket),
                        event_type,
                        symbol,
                        side,
                        effort,
                        status,
                        loss_attr,
                        str(ts.get("utc_minus_4") or ""),
                        str(ts.get("mt5_server_time") or ""),
                        float(ts.get("latency_seconds") or 0.0),
                        str(ts.get("active_session") or ""),
                        int(usage.get("prompt_tokens") or 0),
                        int(usage.get("cached_tokens") or 0),
                        int(usage.get("completion_tokens") or 0),
                        int(usage.get("reasoning_tokens") or 0),
                        usage.get("cost_usd"),
                        json.dumps(parsed_audit, ensure_ascii=False, default=str),
                        str(fix_prompt) if fix_prompt else None,
                        now_s,
                    ),
                )
                conn.commit()
            self._rotate_jsonl_if_needed()
            with open(self.jsonl_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record, ensure_ascii=False, default=str) + "\n")
                f.flush()
                os.fsync(f.fileno())


_GLOBAL_STORE: Optional[NeonAuditStore] = None


def get_neon_audit_store() -> NeonAuditStore:
    global _GLOBAL_STORE
    if _GLOBAL_STORE is None:
        _GLOBAL_STORE = NeonAuditStore()
    return _GLOBAL_STORE


# =====================================================================
# 5. BUILDER DE PAYLOAD CUANTITATIVO (MÉTRICAS + VELAS CSV COMPACTAS)
# =====================================================================

class AuditPayloadBuilder:
    """Construye el payload cuantitativo completo y compacto para Gemini 4 Neon."""

    @staticmethod
    def _get_macro_calendar_snapshot(symbol: str) -> Dict[str, Any]:
        if get_economic_calendar is None:
            return {"available": False}
        try:
            cal = get_economic_calendar()
            currs = MT5ExecutionEngine.get_symbol_macro_currencies(symbol) | {"USD"}
            chk = cal.check_now(currencies=currs)
            imminent = list(chk.get("imminent_events") or [])
            upcoming = list(chk.get("upcoming_events") or [])
            ordered_events = imminent + [e for e in upcoming if e not in imminent]
            next_ev = ordered_events[0] if ordered_events else None
            return {
                "available": True,
                "currencies_checked": sorted(currs),
                "block_new_entries": bool(chk.get("block_new_entries", False)),
                "block_reason": chk.get("block_reason") or "",
                "minutes_to_next_high_impact": (
                    float(next_ev.get("minutes_to_event"))
                    if (next_ev is not None and next_ev.get("minutes_to_event") is not None)
                    else None
                ),
                "next_high_impact_event": (
                    f"{next_ev.get('event')} ({next_ev.get('currency')})"
                    if next_ev is not None
                    else None
                ),
                "imminent_events": imminent[:5],
                "upcoming_events_6h": upcoming[:5],
            }
        except Exception as exc:
            return {"available": False, "error": str(exc)}

    @staticmethod
    def _get_synthetic_dxy(engine: MT5ExecutionEngine) -> Dict[str, Any]:
        try:
            if hasattr(engine, "compute_synthetic_dxy"):
                return engine.compute_synthetic_dxy() or {}
            if hasattr(engine, "get_synthetic_dxy_context"):
                return engine.get_synthetic_dxy_context() or {}
        except Exception:
            pass
        return {}

    @staticmethod
    def _parse_iso_or_naive_dt(raw: Any) -> Optional[dt.datetime]:
        if not raw:
            return None
        txt = str(raw).strip()
        for suffix in (" UTC-4", " MT5", " UTC"):
            if txt.endswith(suffix):
                txt = txt[: -len(suffix)].strip()
        try:
            return dt.datetime.fromisoformat(txt).replace(tzinfo=None)
        except Exception:
            pass
        for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M"):
            try:
                return dt.datetime.strptime(txt, fmt)
            except ValueError:
                continue
        return None

    @staticmethod
    def _classify_sl_hit_candle(
        df_tf: Optional[pd.DataFrame],
        close_mt5_dt: Optional[dt.datetime],
        side: str,
        planned_sl: float,
        close_spread_px: float,
        pip_size: float,
        digits: int,
    ) -> Dict[str, Any]:
        """Clasifica la vela que golpeó el SL: WICK_SWEEP vs SOLID_BODY_BREAK vs SPREAD_OR_FORMING_HIT."""
        if df_tf is None or len(df_tf) == 0 or planned_sl <= 0.0:
            return {"classification": "UNAVAILABLE", "candle": None}
        df_w = df_tf.copy()
        bar = df_w.iloc[-1]
        bar_pos = len(df_w) - 1
        if close_mt5_dt is not None and "time" in df_w.columns:
            t_col = pd.to_datetime(df_w["time"]).dt.tz_localize(None)
            eligible = df_w.index[t_col <= close_mt5_dt].tolist()
            if eligible:
                bar_pos = int(eligible[-1])
                bar = df_w.iloc[bar_pos]

        o_v = float(bar["open"])
        h_v = float(bar["high"])
        l_v = float(bar["low"])
        c_v = float(bar["close"])
        rng = max(h_v - l_v, 1e-9)
        is_buy = str(side).upper() == "BUY"

        if is_buy:
            wick_px = max(0.0, min(o_v, c_v) - l_v)
            if c_v < planned_sl:
                cls_lbl = "SOLID_BODY_BREAK"
            elif l_v <= planned_sl:
                cls_lbl = "WICK_SWEEP"
            else:
                cls_lbl = "SPREAD_OR_FORMING_HIT"
            penetration_pips = round(max(0.0, planned_sl - l_v) / max(pip_size, 1e-9), 2)
        else:
            wick_px = max(0.0, h_v - max(o_v, c_v))
            ask_c = c_v + max(0.0, close_spread_px)
            ask_h = h_v + max(0.0, close_spread_px)
            if ask_c > planned_sl:
                cls_lbl = "SOLID_BODY_BREAK"
            elif ask_h >= planned_sl:
                cls_lbl = "WICK_SWEEP"
            else:
                cls_lbl = "SPREAD_OR_FORMING_HIT"
            penetration_pips = round(max(0.0, ask_h - planned_sl) / max(pip_size, 1e-9), 2)

        return {
            "classification": cls_lbl,
            "bar_index_from_end": int(len(df_w) - 1 - bar_pos),
            "wick_ratio": round(wick_px / rng, 3),
            "penetration_beyond_sl_pips": penetration_pips,
            "bar_spread_points": int(bar["spread"]) if "spread" in df_w.columns else None,
            "candle": {
                "time": str(bar["time"]) if "time" in df_w.columns else None,
                "open": round(o_v, digits),
                "high": round(h_v, digits),
                "low": round(l_v, digits),
                "close": round(c_v, digits),
                "tick_volume": int(bar["tick_volume"]) if "tick_volume" in df_w.columns else None,
            },
        }

    @classmethod
    def _build_sl_forensics(
        cls,
        raw_sym: str,
        side: str,
        saved_open_snapshot: Optional[Dict[str, Any]],
        close_deal_info: Optional[Dict[str, Any]],
        dfs: Dict[str, Optional[pd.DataFrame]],
        specs: Dict[str, Any],
        mtf_fresh: Dict[str, Any],
        dxy_now: Dict[str, Any],
        now_utc: dt.datetime,
        srv_now: dt.datetime,
    ) -> Dict[str, Any]:
        """
        Construye los 5 bloques forenses obligatorios para auditoría post-mortem de cierres por SL:
          1. time_and_session (duración, transición de sesión y noticias ocurridas durante el trade)
          2. mfe_excursion (máxima excursión favorable en puntos, pips, R y minutos desde apertura)
          3. sl_hit_anatomy (spread al cierre, slippage de salida, clasificación vela M5/M15)
          4. volume_and_volatility (ratio de volumen en golpe SL vs media 20 velas + delta ATR(14))
          5. macro_dxy_impact (variación exacta del DXY sintético entre apertura y cierre)
        """
        snap = saved_open_snapshot or {}
        snap_ts = snap.get("timestamps") or {}
        snap_exec = snap.get("execution_telemetry") or {}
        snap_pre = snap.get("precomputed_metrics") or {}
        cinfo = close_deal_info or {}

        digits = int(specs.get("digits", 5) or 5)
        point = float(specs.get("point", 0.00001) or 0.00001)
        pip_size = float(specs.get("pip_size", 0.0001) or 0.0001)
        close_spread_pts = int(specs.get("spread_points", 0) or 0)
        close_spread_px = close_spread_pts * point

        srv_offset_sec = (srv_now.replace(tzinfo=None) - now_utc.replace(tzinfo=None)).total_seconds()
        open_mt5_dt = cls._parse_iso_or_naive_dt(cinfo.get("open_time_mt5") or snap_ts.get("execution_time_mt5"))
        close_mt5_dt = cls._parse_iso_or_naive_dt(cinfo.get("close_time_mt5")) or srv_now.replace(tzinfo=None)

        open_utc_dt: Optional[dt.datetime] = None
        if open_mt5_dt is not None:
            open_utc_dt = (open_mt5_dt - dt.timedelta(seconds=srv_offset_sec)).replace(tzinfo=dt.timezone.utc)
        elif snap_ts.get("execution_time_utc4"):
            o_u4 = cls._parse_iso_or_naive_dt(snap_ts.get("execution_time_utc4"))
            if o_u4 is not None:
                open_utc_dt = (o_u4 + dt.timedelta(hours=4)).replace(tzinfo=dt.timezone.utc)

        close_utc_dt = (
            (close_mt5_dt - dt.timedelta(seconds=srv_offset_sec)).replace(tzinfo=dt.timezone.utc)
            if close_mt5_dt is not None
            else now_utc
        )

        # ── Bloque 1: Tiempo, transición de sesión y noticias durante la vida del trade ──
        dur_min = cinfo.get("hold_minutes")
        if dur_min is None and open_mt5_dt is not None and close_mt5_dt is not None:
            dur_min = round(max(0.0, (close_mt5_dt - open_mt5_dt).total_seconds() / 60.0), 2)
        open_session = str(
            snap_ts.get("active_session")
            or (detect_active_market_session(open_utc_dt) if open_utc_dt is not None else "Desconocida")
        )
        close_session = detect_active_market_session(close_utc_dt)

        news_during_trade: List[Dict[str, Any]] = []
        if get_economic_calendar is not None and open_utc_dt is not None:
            try:
                cal = get_economic_calendar()
                sym_currs = MT5ExecutionEngine.get_symbol_macro_currencies(raw_sym) | {"USD"}
                cached_evs = list(getattr(cal, "_cached_events", None) or [])
                for ev in cached_evs:
                    if not cal._is_high_impact(ev, allowed_currencies=sym_currs):
                        continue
                    date_str = str(ev.get("date") or ev.get("datetime") or "")
                    if not date_str:
                        continue
                    ev_dt: Optional[dt.datetime] = None
                    try:
                        ev_dt = dt.datetime.fromisoformat(date_str)
                        if ev_dt.tzinfo is None:
                            ev_dt = ev_dt.replace(tzinfo=dt.timezone.utc)
                        else:
                            ev_dt = ev_dt.astimezone(dt.timezone.utc)
                    except Exception:
                        for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S"):
                            try:
                                ev_dt = dt.datetime.strptime(date_str, fmt).replace(tzinfo=dt.timezone.utc)
                                break
                            except ValueError:
                                continue
                    if ev_dt is None:
                        continue
                    if (open_utc_dt - dt.timedelta(minutes=15)) <= ev_dt <= (close_utc_dt + dt.timedelta(minutes=5)):
                        news_during_trade.append({
                            "event": ev.get("title") or ev.get("event") or "Evento Macro",
                            "currency": str(ev.get("country") or ev.get("currency") or "?").upper(),
                            "impact": ev.get("impact", "High"),
                            "minutes_after_open": round((ev_dt - open_utc_dt).total_seconds() / 60.0, 1),
                            "minutes_before_close": round((close_utc_dt - ev_dt).total_seconds() / 60.0, 1),
                        })
            except Exception:
                news_during_trade = []

        time_and_session = {
            "trade_duration_minutes": float(dur_min) if dur_min is not None else None,
            "for_traders_min_hold_5m_ok": (float(dur_min) >= 5.0) if dur_min is not None else None,
            "open_session": open_session,
            "close_session": close_session,
            "session_transition": f"{open_session} -> {close_session}",
            "session_changed": open_session != close_session,
            "news_during_trade": news_during_trade,
        }

        # ── Bloque 2: MFE (Maximum Favorable Excursion) ──
        entry_px = float(cinfo.get("entry_price") or snap_exec.get("fill_price") or snap_exec.get("planned_entry") or 0.0)
        planned_sl = float(snap_exec.get("sl") or 0.0)
        actual_close_px = float(cinfo.get("close_price") or 0.0)
        sl_ref_for_risk = planned_sl if planned_sl > 0.0 else actual_close_px
        risk_dist = abs(entry_px - sl_ref_for_risk) if (entry_px > 0.0 and sl_ref_for_risk > 0.0) else 0.0
        is_buy = str(side).upper() == "BUY"

        df_m5 = dfs.get("M5")
        mfe_block: Dict[str, Any] = {
            "mfe_price_distance": None,
            "mfe_points": None,
            "mfe_pips": None,
            "mfe_r": None,
            "mfe_peak_price": None,
            "mfe_minutes_from_open": None,
            "bars_in_trade_m5": 0,
        }
        if df_m5 is not None and len(df_m5) > 0 and entry_px > 0.0:
            t_m5 = pd.to_datetime(df_m5["time"]).dt.tz_localize(None) if "time" in df_m5.columns else None
            if t_m5 is not None and open_mt5_dt is not None:
                open_floor = open_mt5_dt - dt.timedelta(minutes=open_mt5_dt.minute % 5, seconds=open_mt5_dt.second, microseconds=open_mt5_dt.microsecond)
                mask = (t_m5 >= open_floor) & (t_m5 <= close_mt5_dt + dt.timedelta(minutes=5))
                life_df = df_m5.loc[mask]
            else:
                life_df = df_m5.tail(12)
            if len(life_df) > 0:
                if is_buy:
                    peak_idx = life_df["high"].astype(float).idxmax()
                    peak_px = float(life_df.loc[peak_idx, "high"])
                    mfe_dist = max(0.0, peak_px - entry_px)
                else:
                    peak_idx = life_df["low"].astype(float).idxmin()
                    peak_px = float(life_df.loc[peak_idx, "low"])
                    mfe_dist = max(0.0, entry_px - peak_px)
                mfe_mins: Optional[float] = None
                if open_mt5_dt is not None and "time" in life_df.columns:
                    peak_dt = pd.to_datetime(life_df.loc[peak_idx, "time"]).to_pydatetime().replace(tzinfo=None)
                    mfe_mins = round(max(0.0, (peak_dt - open_mt5_dt).total_seconds() / 60.0), 1)
                mfe_block = {
                    "mfe_price_distance": round(mfe_dist, digits),
                    "mfe_points": round(mfe_dist / max(point, 1e-9), 1),
                    "mfe_pips": round(mfe_dist / max(pip_size, 1e-9), 2),
                    "mfe_r": round(mfe_dist / risk_dist, 3) if risk_dist > 0.0 else None,
                    "mfe_peak_price": round(peak_px, digits),
                    "mfe_minutes_from_open": mfe_mins,
                    "bars_in_trade_m5": int(len(life_df)),
                }

        # ── Bloque 3: Anatomía del golpe al SL ──
        exit_slip_pts: Optional[float] = None
        exit_slip_pips: Optional[float] = None
        if planned_sl > 0.0 and actual_close_px > 0.0:
            raw_slip_px = (planned_sl - actual_close_px) if is_buy else (actual_close_px - planned_sl)
            exit_slip_pts = round(raw_slip_px / max(point, 1e-9), 1)
            exit_slip_pips = round(raw_slip_px / max(pip_size, 1e-9), 2)

        sl_for_anatomy = planned_sl if planned_sl > 0.0 else actual_close_px
        m5_anatomy = cls._classify_sl_hit_candle(df_m5, close_mt5_dt, side, sl_for_anatomy, close_spread_px, pip_size, digits)
        m15_anatomy = cls._classify_sl_hit_candle(dfs.get("M15"), close_mt5_dt, side, sl_for_anatomy, close_spread_px, pip_size, digits)

        sl_hit_anatomy = {
            "planned_sl_price": round(planned_sl, digits) if planned_sl > 0.0 else None,
            "actual_close_price": round(actual_close_px, digits) if actual_close_px > 0.0 else None,
            "close_spread_points": close_spread_pts,
            "close_spread_pips": round(close_spread_px / max(pip_size, 1e-9), 2),
            "exit_slippage_points": exit_slip_pts,
            "exit_slippage_pips": exit_slip_pips,
            "m5_hit_candle_type": m5_anatomy.get("classification"),
            "m5_hit_candle": m5_anatomy,
            "m15_hit_candle_type": m15_anatomy.get("classification"),
            "m15_hit_candle": m15_anatomy,
        }

        # ── Bloque 4: Volumen en el golpe y variación de ATR(14) ──
        sl_vol_ratio: Optional[float] = None
        sl_vol_2bar_max_ratio: Optional[float] = None
        if df_m5 is not None and len(df_m5) >= 22 and "tick_volume" in df_m5.columns:
            t_m5 = pd.to_datetime(df_m5["time"]).dt.tz_localize(None) if "time" in df_m5.columns else None
            hit_pos = len(df_m5) - 1
            if t_m5 is not None and close_mt5_dt is not None:
                elig = df_m5.index[t_m5 <= close_mt5_dt].tolist()
                if elig:
                    hit_pos = int(elig[-1])
            vols = df_m5["tick_volume"].astype(float).to_numpy()
            bg_start = max(0, hit_pos - 20)
            bg_slice = vols[bg_start:hit_pos] if hit_pos > bg_start else vols[: max(1, hit_pos)]
            mean_20 = float(bg_slice.mean()) if len(bg_slice) > 0 else 0.0
            if mean_20 > 0.0:
                sl_vol_ratio = round(float(vols[hit_pos]) / mean_20, 2)
                w2 = vols[max(0, hit_pos - 1) : hit_pos + 1]
                sl_vol_2bar_max_ratio = round(float(w2.max()) / mean_20, 2)

        atr5_open = snap_pre.get("atr_m5_pips")
        atr5_close = mtf_fresh.get("atr_m5_pips")
        atr15_open = snap_pre.get("atr_m15_pips")
        atr15_close = mtf_fresh.get("atr_m15_pips")
        atr5_delta_pct = (
            round(((float(atr5_close) - float(atr5_open)) / float(atr5_open)) * 100.0, 1)
            if (atr5_open is not None and atr5_close is not None and float(atr5_open) > 0.0)
            else None
        )
        atr15_delta_pct = (
            round(((float(atr15_close) - float(atr15_open)) / float(atr15_open)) * 100.0, 1)
            if (atr15_open is not None and atr15_close is not None and float(atr15_open) > 0.0)
            else None
        )

        volume_and_volatility = {
            "sl_candle_volume_ratio": sl_vol_ratio,
            "sl_candle_2bar_max_volume_ratio": sl_vol_2bar_max_ratio,
            "atr_m5_pips_at_open": atr5_open,
            "atr_m5_pips_at_close": atr5_close,
            "atr_m5_change_pct": atr5_delta_pct,
            "atr_m15_pips_at_open": atr15_open,
            "atr_m15_pips_at_close": atr15_close,
            "atr_m15_change_pct": atr15_delta_pct,
        }

        # ── Bloque 5: Variación exacta del DXY sintético entre entrada y cierre ──
        dxy_open_dict = snap_pre.get("synthetic_dxy") or {}
        dxy_open_val = dxy_open_dict.get("dxy_value")
        dxy_close_val = (dxy_now or {}).get("dxy_value")
        dxy_delta_pts: Optional[float] = None
        dxy_delta_pct: Optional[float] = None
        if dxy_open_val is not None and dxy_close_val is not None:
            dxy_delta_pts = round(float(dxy_close_val) - float(dxy_open_val), 4)
            if float(dxy_open_val) > 0.0:
                dxy_delta_pct = round((dxy_delta_pts / float(dxy_open_val)) * 100.0, 4)

        usd_dir = MT5ExecutionEngine.get_usd_currency_direction(raw_sym, side)
        dxy_against: Optional[bool] = None
        if dxy_delta_pts is not None and usd_dir in ("LONG_USD", "SHORT_USD"):
            dxy_against = (usd_dir == "LONG_USD" and dxy_delta_pts < -0.02) or (
                usd_dir == "SHORT_USD" and dxy_delta_pts > 0.02
            )

        macro_dxy_impact = {
            "dxy_at_open": dxy_open_val,
            "dxy_bias_at_open": dxy_open_dict.get("usd_bias"),
            "dxy_at_close": dxy_close_val,
            "dxy_bias_at_close": (dxy_now or {}).get("usd_bias"),
            "dxy_delta_points": dxy_delta_pts,
            "dxy_delta_pct": dxy_delta_pct,
            "usd_trade_direction": usd_dir,
            "dxy_moved_against_trade": dxy_against,
        }

        return {
            "time_and_session": time_and_session,
            "mfe_excursion": mfe_block,
            "sl_hit_anatomy": sl_hit_anatomy,
            "volume_and_volatility": volume_and_volatility,
            "macro_dxy_impact": macro_dxy_impact,
        }

    @classmethod
    def build_open_payload(
        cls,
        ticket: int,
        pipeline_res: Dict[str, Any],
        broker_doc: Dict[str, Any],
        engine: MT5ExecutionEngine,
        exec_utc: Optional[dt.datetime] = None,
    ) -> Dict[str, Any]:
        now_utc = dt.datetime.now(dt.timezone.utc)
        exec_dt_utc = exec_utc or now_utc
        if exec_dt_utc.tzinfo is None:
            exec_dt_utc = exec_dt_utc.replace(tzinfo=dt.timezone.utc)

        srv_now = engine.get_server_time() if hasattr(engine, "get_server_time") else now_utc.replace(tzinfo=None)
        srv_offset_sec = (srv_now - now_utc.replace(tzinfo=None)).total_seconds()
        exec_srv = (exec_dt_utc.replace(tzinfo=None) + dt.timedelta(seconds=srv_offset_sec))
        exec_utc4 = (exec_dt_utc - dt.timedelta(hours=4)).replace(tzinfo=None)
        req_utc4 = (now_utc - dt.timedelta(hours=4)).replace(tzinfo=None)

        raw_sym = str(broker_doc.get("symbol") or pipeline_res.get("symbol") or "")
        canon_sym = canonical_symbol(raw_sym)
        specs = engine.get_symbol_specs(raw_sym) if raw_sym else {}
        digits = int(specs.get("digits", 5) or 5)
        pip_size = float(specs.get("pip_size", 0.0001) or 0.0001)

        acc = engine.get_account_summary() or {}
        open_positions = engine.get_open_positions() or []
        pos_live = next((p for p in open_positions if int(p.get("ticket", 0)) == int(ticket)), None)

        hit = pipeline_res.get("selected_scanner_hit") or pipeline_res.get("best_hit") or {}
        plan_doc = pipeline_res.get("agent_04_exit") or {}
        tm_doc = pipeline_res.get("agent_05_timemachine") or {}
        budget_doc = pipeline_res.get("agent_06_budget") or {}
        risk_doc = pipeline_res.get("agent_07_risk") or {}
        news_doc = pipeline_res.get("agent_02_news") or {}
        entry_doc = pipeline_res.get("agent_03_entry") or {}
        orders_list = budget_doc.get("orders") or []
        order_doc = orders_list[0] if orders_list else {}

        side = str(
            (pos_live or {}).get("side")
            or broker_doc.get("side")
            or plan_doc.get("side")
            or hit.get("side")
            or ""
        ).upper()
        originating_engine = str(hit.get("strategy_engine") or plan_doc.get("setup") or hit.get("setup") or "DST_ORB")

        csv_candles, dfs = _fetch_compact_mtf_candles(engine, raw_sym, digits)
        mtf_fresh = compute_full_mtf_indicators(
            dfs.get("M5"), df_m15=dfs.get("M15"), df_h1=dfs.get("H1"), df_d1=dfs.get("D1"),
            pip_size=pip_size, digits=digits,
        )
        cross_probe = CrossStrategyProbe.evaluate(
            symbol=raw_sym,
            trade_side=side,
            originating_engine=originating_engine,
            df_m5=dfs.get("M5"),
            df_m15=dfs.get("M15"),
            df_h1=dfs.get("H1"),
            df_d1=dfs.get("D1"),
            pip_size=pip_size,
            digits=digits,
        )

        bal = float(acc.get("balance") or 0.0)
        eq = float(acc.get("equity") or bal)
        margin = float(acc.get("margin") or 0.0)
        margin_pct = round((margin / eq) * 100.0, 2) if eq > 0 else 0.0

        cfg_dyn = pipeline_res.get("config") or {}
        return {
            "event_type": EVENT_OPEN,
            "ticket": int(ticket),
            "symbol": canon_sym,
            "raw_symbol": raw_sym,
            "side": side,
            "originating_engine": originating_engine,
            "setup": plan_doc.get("setup") or hit.get("setup"),
            "case_id": plan_doc.get("case_id"),
            "timestamps": {
                "execution_time_utc4": exec_utc4.strftime("%Y-%m-%d %H:%M:%S UTC-4"),
                "execution_time_mt5": exec_srv.strftime("%Y-%m-%d %H:%M:%S MT5"),
                "audit_request_utc4": req_utc4.strftime("%Y-%m-%d %H:%M:%S UTC-4"),
                "audit_request_mt5": srv_now.strftime("%Y-%m-%d %H:%M:%S MT5"),
                "active_session": detect_active_market_session(now_utc),
            },
            "account_live_dynamic": {
                "balance_usd": round(bal, 2),
                "equity_usd": round(eq, 2),
                "live_capital_min_bal_eq_usd": round(min(bal, eq), 2),
                "starting_balance_usd": float(cfg_dyn.get("starting_balance_usd") or risk_doc.get("starting_balance_usd") or bal),
                "prop_firm_phase": int(cfg_dyn.get("prop_firm_phase", 1) or 1),
                "margin_usd": round(margin, 2),
                "margin_used_pct": margin_pct,
                "max_open_positions_cfg": int(cfg_dyn.get("max_open_positions", 3) or 3),
                "open_positions_summary": [
                    {
                        "ticket": int(p.get("ticket", 0)),
                        "symbol": canonical_symbol(str(p.get("symbol", ""))),
                        "side": str(p.get("side", "")).upper(),
                        "volume": float(p.get("volume", 0.0)),
                        "is_at_break_even": bool(p.get("is_at_break_even", False)),
                        "usd_dir": MT5ExecutionEngine.get_usd_currency_direction(str(p.get("symbol", "")), str(p.get("side", ""))),
                        "index_cluster": MT5ExecutionEngine.get_index_cluster(str(p.get("symbol", ""))),
                        "profit_usd": round(float(p.get("profit", 0.0)), 2),
                    }
                    for p in open_positions
                ],
            },
            "execution_telemetry": {
                "volume": float((pos_live or {}).get("volume") or broker_doc.get("volume") or order_doc.get("volume") or 0.0),
                "planned_entry": plan_doc.get("entry"),
                "broker_quoted_price": broker_doc.get("broker_quoted_price"),
                "fill_price": (pos_live or {}).get("price_open") or broker_doc.get("fill_price"),
                "sl": (pos_live or {}).get("sl") or plan_doc.get("stop"),
                "tp": (pos_live or {}).get("tp") or plan_doc.get("target"),
                "sl_pips": plan_doc.get("sl_pips"),
                "tp_pips": plan_doc.get("tp_pips"),
                "reward_risk": plan_doc.get("reward_risk"),
                "scaled_exit_plan": plan_doc.get("scaled_exit_plan"),
                "desired_risk_usd": order_doc.get("desired_risk_usd"),
                "max_loss_usd": order_doc.get("max_loss_usd"),
                "slippage_pips": broker_doc.get("slippage_pips"),
                "broker_slippage_pips": broker_doc.get("broker_slippage_pips"),
                "spread_pips_at_exec": broker_doc.get("spread_pips") or specs.get("spread_pips"),
                "exec_latency_ms": broker_doc.get("latency_ms"),
                "symbol_specs": {
                    "digits": digits,
                    "point": specs.get("point"),
                    "pip_size": pip_size,
                    "trade_tick_size": specs.get("trade_tick_size"),
                    "trade_tick_value": specs.get("trade_tick_value"),
                    "usd_per_point_per_lot": (
                        round((1.0 / float(specs["trade_tick_size"])) * float(specs["trade_tick_value"]), 4)
                        if float(specs.get("trade_tick_size") or 0.0) > 0.0 and float(specs.get("trade_tick_value") or 0.0) > 0.0
                        else None
                    ),
                    "usd_per_pip_per_lot": (
                        round((float(pip_size) / float(specs["trade_tick_size"])) * float(specs["trade_tick_value"]), 4)
                        if float(specs.get("trade_tick_size") or 0.0) > 0.0 and float(specs.get("trade_tick_value") or 0.0) > 0.0 and float(pip_size or 0.0) > 0.0
                        else None
                    ),
                    "trade_contract_size": specs.get("trade_contract_size"),
                    "volume_min": specs.get("volume_min"),
                    "volume_step": specs.get("volume_step"),
                    "ohlcv_timezone": "MT5_SERVER_TIME (EET/EEST, NO UTC-4)",
                },
            },
            "agents_11_summary": {
                "pipeline_elapsed_ms": pipeline_res.get("elapsed_ms"),
                "agent_01_score": hit.get("score"),
                "agent_01_regime": hit.get("regime"),
                "agent_02_news": {
                    "emergency_halt": news_doc.get("emergency_halt"),
                    "summary": news_doc.get("summary"),
                },
                "agent_03_entry_status": entry_doc.get("status"),
                "agent_04_limiting_factor": plan_doc.get("tp_limiting_factor"),
                "agent_04_nearest_wall": plan_doc.get("nearest_liquidity_wall"),
                "agent_04_plan_veto": plan_doc.get("plan_veto"),
                "agent_05_timemachine": {
                    "p_tp1_pct": tm_doc.get("p_tp1_pct"),
                    "p_target_pct": tm_doc.get("p_target_pct"),
                    "p_stop_pct": tm_doc.get("p_stop_pct"),
                    "avg_r": tm_doc.get("avg_r"),
                    "verdict_es": tm_doc.get("verdict_es"),
                },
                "agent_07_risk_guard_12_blocks": {
                    "verdict": risk_doc.get("verdict"),
                    "reasons": risk_doc.get("reasons", []),
                    "warnings": risk_doc.get("warnings", []),
                    "daily_sl_count": risk_doc.get("daily_sl_count"),
                    "trades_today_count": risk_doc.get("trades_today_count"),
                    "closed_today_count": (
                        risk_doc.get("closed_today_count")
                        if risk_doc.get("closed_today_count") is not None
                        else risk_doc.get("trades_today_count")
                    ),
                    "daily_dd_used_usd": risk_doc.get("daily_dd_used_usd"),
                    "daily_dd_used_pct": risk_doc.get("daily_dd_used_pct"),
                    "worst_case_daily_dd_usd": (
                        risk_doc.get("worst_case_daily_dd_usd")
                        if risk_doc.get("worst_case_daily_dd_usd") is not None
                        else risk_doc.get("daily_dd_used_usd")
                    ),
                    "static_dd_cushion_pct": risk_doc.get("static_dd_cushion_pct"),
                    "margin_used_pct": (
                        risk_doc.get("margin_used_pct")
                        if risk_doc.get("margin_used_pct") is not None
                        else risk_doc.get("projected_margin_pct")
                    ),
                    "projected_margin_pct": (
                        risk_doc.get("projected_margin_pct")
                        if risk_doc.get("projected_margin_pct") is not None
                        else risk_doc.get("margin_used_pct")
                    ),
                    "usd_direction": MT5ExecutionEngine.get_usd_currency_direction(raw_sym, side),
                    "index_cluster": MT5ExecutionEngine.get_index_cluster(raw_sym),
                },
                "agent_08_broker_check": {
                    "order_check_valid": broker_doc.get("mt5_order_check_valid"),
                    "comment": broker_doc.get("execution_comment"),
                },
            },
            "precomputed_metrics": {
                "vwap": hit.get("vwap"),
                "ema_300_m5": hit.get("ema_300"),
                "ema_50_m15": hit.get("ema_50_m15"),
                "ema_200_m15": hit.get("ema_200_m15"),
                "h1_ema_20": mtf_fresh.get("h1_ema_20"),
                "h1_ema_50": mtf_fresh.get("h1_ema_50"),
                "h1_ema_200": mtf_fresh.get("h1_ema_200"),
                "h1_bias": mtf_fresh.get("h1_bias"),
                "d1_bias": mtf_fresh.get("d1_bias"),
                "atr_m5_pips": mtf_fresh.get("atr_m5_pips"),
                "atr_m15_pips": mtf_fresh.get("atr_m15_pips"),
                "adx_m15": mtf_fresh.get("adx_m15"),
                "h1_adx_14": mtf_fresh.get("h1_adx_14"),
                "rsi_m5": hit.get("rsi_14_m5"),
                "rsi_m15": hit.get("rsi_14_m15"),
                "h1_rsi_14": mtf_fresh.get("h1_rsi_14"),
                "zscore_20_m5": mtf_fresh.get("zscore_20_m5"),
                "adr_14_pips": mtf_fresh.get("adr_14_pips"),
                "adr_consumed_pct": mtf_fresh.get("adr_consumed_pct"),
                "or_high": hit.get("or_high"),
                "or_low": hit.get("or_low"),
                "or_mid": hit.get("or_mid"),
                "pdh": hit.get("pdh"),
                "pdl": hit.get("pdl"),
                "asia_high": hit.get("asia_high"),
                "asia_low": hit.get("asia_low"),
                "synthetic_dxy": cls._get_synthetic_dxy(engine),
                "forexfactory_calendar": cls._get_macro_calendar_snapshot(raw_sym),
            },
            "cross_strategy_probe": cross_probe,
            "candles_ohlcv_csv": csv_candles,
        }

    @classmethod
    def build_sl_close_or_manual_payload(
        cls,
        ticket: int,
        event_type: str,
        engine: MT5ExecutionEngine,
        saved_open_snapshot: Optional[Dict[str, Any]],
        close_deal_info: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        now_utc = dt.datetime.now(dt.timezone.utc)
        srv_now = engine.get_server_time() if hasattr(engine, "get_server_time") else now_utc.replace(tzinfo=None)
        req_utc4 = (now_utc - dt.timedelta(hours=4)).replace(tzinfo=None)

        open_positions = engine.get_open_positions() or []
        pos_live = next((p for p in open_positions if int(p.get("ticket", 0)) == int(ticket)), None)

        raw_sym = str(
            (pos_live or {}).get("symbol")
            or (close_deal_info or {}).get("raw_symbol")
            or (saved_open_snapshot or {}).get("raw_symbol")
            or (saved_open_snapshot or {}).get("symbol")
            or ""
        )
        canon_sym = canonical_symbol(raw_sym)
        side = str(
            (pos_live or {}).get("side")
            or (close_deal_info or {}).get("side")
            or (saved_open_snapshot or {}).get("side")
            or ""
        ).upper()
        orig_eng = str((saved_open_snapshot or {}).get("originating_engine") or "DST_ORB")

        specs = engine.get_symbol_specs(raw_sym) if raw_sym else {}
        digits = int(specs.get("digits", 5) or 5)
        pip_size = float(specs.get("pip_size", 0.0001) or 0.0001)
        csv_candles, dfs = _fetch_compact_mtf_candles(engine, raw_sym, digits) if raw_sym else ({}, {})
        mtf_fresh = (
            compute_full_mtf_indicators(
                dfs.get("M5"), df_m15=dfs.get("M15"), df_h1=dfs.get("H1"), df_d1=dfs.get("D1"),
                pip_size=pip_size, digits=digits,
            )
            if dfs.get("M5") is not None
            else {}
        )
        cross_probe = (
            CrossStrategyProbe.evaluate(
                symbol=raw_sym, trade_side=side, originating_engine=orig_eng,
                df_m5=dfs.get("M5"), df_m15=dfs.get("M15"), df_h1=dfs.get("H1"), df_d1=dfs.get("D1"),
                pip_size=pip_size, digits=digits,
            )
            if raw_sym
            else {}
        )

        acc = engine.get_account_summary() or {}
        bal = float(acc.get("balance") or 0.0)
        eq = float(acc.get("equity") or bal)
        margin = float(acc.get("margin") or 0.0)

        # Reducir duplicación quitando el CSV completo antiguo, pero conservar las últimas 8 velas M5
        # exactamente como existían al momento de abrir (permite auditar si la vela de entrada estaba cerrada o viva).
        open_snap_compact = None
        if isinstance(saved_open_snapshot, dict):
            open_snap_compact = {k: v for k, v in saved_open_snapshot.items() if k != "candles_ohlcv_csv"}
            open_m5_csv = str((saved_open_snapshot.get("candles_ohlcv_csv") or {}).get("M5") or "").strip()
            if open_m5_csv:
                m5_lines = open_m5_csv.splitlines()
                if len(m5_lines) > 1:
                    open_snap_compact["open_last_m5_bars_csv"] = "\n".join([m5_lines[0]] + m5_lines[-8:])

        # Inyectar resumen compacto de la auditoría de apertura previa para evitar contradicciones silenciosas
        prior_open_audit_compact: Optional[Dict[str, Any]] = None
        try:
            prev_open = get_neon_audit_store().load_audit(int(ticket), EVENT_OPEN)
            if isinstance(prev_open, dict):
                prev_a = prev_open.get("audit") or {}
                prev_ea = prev_a.get("execution_and_agents_check") or {}
                prev_mr = prev_a.get("math_and_risk_check") or {}
                prior_open_audit_compact = {
                    "audit_status": prev_open.get("audit_status"),
                    "analysis_timestamp_utc4": prev_open.get("analysis_timestamp_utc4"),
                    "executive_summary": str(prev_a.get("executive_summary") or "")[:600],
                    "agent_coherence_ok": prev_ea.get("agent_coherence_ok"),
                    "contradictions": [str(x)[:350] for x in (prev_ea.get("contradictions") or [])[:4]],
                    "math_findings": [str(x)[:250] for x in (prev_mr.get("findings") or [])[:4]],
                }
        except Exception:
            prior_open_audit_compact = None

        exec_utc4_str = (
            (close_deal_info or {}).get("close_time_utc4")
            or ((saved_open_snapshot or {}).get("timestamps") or {}).get("execution_time_utc4")
            or req_utc4.strftime("%Y-%m-%d %H:%M:%S UTC-4")
        )
        exec_mt5_str = (
            (close_deal_info or {}).get("close_time_mt5")
            or ((saved_open_snapshot or {}).get("timestamps") or {}).get("execution_time_mt5")
            or srv_now.strftime("%Y-%m-%d %H:%M:%S MT5")
        )

        dxy_now = cls._get_synthetic_dxy(engine)
        cal_now = cls._get_macro_calendar_snapshot(raw_sym) if raw_sym else {}
        sl_forensics: Optional[Dict[str, Any]] = None
        if event_type == EVENT_CLOSE_SL or (close_deal_info is not None):
            sl_forensics = cls._build_sl_forensics(
                raw_sym=raw_sym,
                side=side,
                saved_open_snapshot=saved_open_snapshot,
                close_deal_info=close_deal_info,
                dfs=dfs,
                specs=specs,
                mtf_fresh=mtf_fresh,
                dxy_now=dxy_now,
                now_utc=now_utc,
                srv_now=srv_now,
            )

        out_payload: Dict[str, Any] = {
            "event_type": event_type,
            "ticket": int(ticket),
            "symbol": canon_sym,
            "raw_symbol": raw_sym,
            "side": side,
            "originating_engine": orig_eng,
            "timestamps": {
                "execution_time_utc4": exec_utc4_str,
                "execution_time_mt5": exec_mt5_str,
                "audit_request_utc4": req_utc4.strftime("%Y-%m-%d %H:%M:%S UTC-4"),
                "audit_request_mt5": srv_now.strftime("%Y-%m-%d %H:%M:%S MT5"),
                "active_session": detect_active_market_session(now_utc),
            },
            "account_live_dynamic": {
                "balance_usd": round(bal, 2),
                "equity_usd": round(eq, 2),
                "live_capital_min_bal_eq_usd": round(min(bal, eq), 2),
                "margin_usd": round(margin, 2),
                "margin_used_pct": round((margin / eq) * 100.0, 2) if eq > 0 else 0.0,
                "open_positions_count": len(open_positions),
            },
            "live_position_state": pos_live,
            "close_deal_telemetry": close_deal_info,
            "original_open_snapshot": open_snap_compact,
            "prior_open_audit": prior_open_audit_compact,
            "precomputed_metrics_now": {
                "mtf_indicators": mtf_fresh,
                "synthetic_dxy": dxy_now,
                "forexfactory_calendar": cal_now,
            },
            "cross_strategy_probe": cross_probe,
            "candles_ohlcv_csv": csv_candles,
        }
        if sl_forensics is not None:
            out_payload["sl_forensics"] = sl_forensics
        return out_payload


# =====================================================================
# 6. PARSER JSON ROBUSTO + INYECCIÓN DETERMINISTA DE TIMESTAMPS
# =====================================================================

def _parse_neon_json_response(raw_text: str) -> Dict[str, Any]:
    txt = str(raw_text or "").strip()
    if not txt:
        raise ValueError("Respuesta vacía de Gemini 4 Neon")
    # Limpiar bloques markdown ```json ... ``` si el modelo los emitió
    fence = re.search(r"```(?:json)?\s*(\{.*\})\s*```", txt, re.DOTALL)
    if fence:
        txt = fence.group(1).strip()
    else:
        first_b = txt.find("{")
        last_b = txt.rfind("}")
        if first_b >= 0 and last_b > first_b:
            txt = txt[first_b : last_b + 1]
    try:
        obj = json.loads(txt)
    except json.JSONDecodeError:
        # Intento secundario tolerante a saltos de línea/control no escapados dentro de strings
        obj = json.loads(txt, strict=False)
    if not isinstance(obj, dict):
        raise ValueError("La salida de Gemini 4 Neon no es un objeto JSON válido")
    return obj


def _save_broken_neon_raw(ticket: int, event_type: str, raw_text: str) -> Optional[Path]:
    """Archiva respuestas JSON rotas/truncadas en disco para diagnóstico sin contaminar Telegram."""
    try:
        err_dir = STATE_DIR / "neon_raw_errors"
        err_dir.mkdir(parents=True, exist_ok=True)
        ts_tag = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%d_%H%M%S")
        out_path = err_dir / f"neon_raw_{int(ticket)}_{str(event_type).lower()}_{ts_tag}.txt"
        out_path.write_text(str(raw_text or ""), encoding="utf-8")
        return out_path
    except Exception:
        return None


def _extract_readable_partial_summary(raw_text: str) -> Optional[str]:
    """Si un JSON quedó truncado, rescata únicamente el texto legible de `executive_summary` (sin llaves ni JSON crudo)."""
    txt = str(raw_text or "")
    m = re.search(r'"executive_summary"\s*:\s*"((?:[^"\\]|\\.)*)(?:"|$)', txt, re.DOTALL)
    if not m:
        return None
    val = m.group(1)
    try:
        val = json.loads(f'"{val}"')
    except Exception:
        val = val.replace("\\n", " ").replace('\\"', '"')
    val = re.sub(r"\s+", " ", str(val)).strip()
    return val if len(val) >= 20 else None


def _enforce_deterministic_timestamps_and_schema(
    parsed: Dict[str, Any],
    payload: Dict[str, Any],
    exec_ref_utc: dt.datetime,
    srv_offset_sec: float,
) -> Dict[str, Any]:
    """Valida/sobrescribe determinísticamente `analysis_timestamp` desde Python y normaliza campos clave."""
    done_utc = dt.datetime.now(dt.timezone.utc)
    if exec_ref_utc.tzinfo is None:
        exec_ref_utc = exec_ref_utc.replace(tzinfo=dt.timezone.utc)
    done_utc4 = (done_utc - dt.timedelta(hours=4)).replace(tzinfo=None)
    done_mt5 = (done_utc.replace(tzinfo=None) + dt.timedelta(seconds=srv_offset_sec))
    latency_sec = round(max(0.0, (done_utc - exec_ref_utc).total_seconds()), 1)

    ts_in = payload.get("timestamps") or {}
    parsed["analysis_timestamp"] = {
        "utc_minus_4": done_utc4.strftime("%Y-%m-%d %H:%M:%S UTC-4"),
        "mt5_server_time": done_mt5.strftime("%Y-%m-%d %H:%M:%S MT5"),
        "execution_time_utc4": str(ts_in.get("execution_time_utc4") or done_utc4.strftime("%Y-%m-%d %H:%M:%S UTC-4")),
        "execution_time_mt5": str(ts_in.get("execution_time_mt5") or done_mt5.strftime("%Y-%m-%d %H:%M:%S MT5")),
        "latency_seconds": latency_sec,
        "active_session": detect_active_market_session(done_utc),
    }

    st = str(parsed.get("audit_status") or "").strip().upper()
    if st not in ("OPTIMO", "OPTIMIZABLE_POR_DATOS", "FALLO_DE_SISTEMA"):
        st = "FALLO_DE_SISTEMA"
    parsed["audit_status"] = st

    if st == "OPTIMO":
        parsed["antigravity_fix_prompt"] = None
    else:
        fp = parsed.get("antigravity_fix_prompt")
        parsed["antigravity_fix_prompt"] = str(fp).strip() if fp and str(fp).strip() else None

    return parsed


# =====================================================================
# 7. ENRUTADOR TELEGRAM EN 2 MENSAJES (SIN TRUNCAMIENTOS + FALLBACK .TXT)
# =====================================================================

def format_neon_telegram_messages(
    ticket: int,
    symbol: str,
    side: str,
    event_type: str,
    effort: str,
    audit: Dict[str, Any],
    usage: Dict[str, Any],
) -> Tuple[str, Optional[str]]:
    """
    Construye estrictamente:
      - `msg1_html`: Reporte técnico completo (SIEMPRE se envía vía `send_telegram_long_html`).
      - `msg2_prompt`: ÚNICAMENTE el texto puro de `antigravity_fix_prompt` si viene poblado, o `None`.
    """
    ts = audit.get("analysis_timestamp") or {}
    status = str(audit.get("audit_status") or "FALLO_DE_SISTEMA")
    loss_attr = str(audit.get("loss_attribution") or "N/A")
    st_icon = "🟢" if status == "OPTIMO" else ("🟡" if status == "OPTIMIZABLE_POR_DATOS" else "🔴")
    ev_lbl = {
        EVENT_OPEN: "APERTURA MT5",
        EVENT_CLOSE_SL: "CIERRE STOP LOSS",
        EVENT_MANUAL: "CONSULTA MANUAL /audit",
    }.get(event_type, event_type)

    mr = audit.get("math_and_risk_check") or {}
    ea = audit.get("execution_and_agents_check") or {}
    cs = audit.get("cross_strategy_confluence") or {}
    ds = audit.get("data_sufficiency_audit") or {}

    lines: List[str] = [
        f"🔬 <b>AUDITORÍA CUANTITATIVA IA · {html.escape(ev_lbl)}</b>",
        f"🏷️ <b>#{int(ticket)} {html.escape(symbol)} ({html.escape(side)})</b> | {st_icon} <b>{html.escape(status)}</b>",
        "━━━━━━━━━━━━━━",
        f"🕒 <b>Análisis UTC-4:</b> <code>{html.escape(str(ts.get('utc_minus_4', 'N/D')))}</code>",
        f"🖥️ <b>Servidor MT5:</b> <code>{html.escape(str(ts.get('mt5_server_time', 'N/D')))}</code>",
        f"⏱️ <b>Latencia vs Evento:</b> <code>{ts.get('latency_seconds', 0.0)}s</code> | <b>Sesión:</b> {html.escape(str(ts.get('active_session', 'N/D')))}",
    ]
    if event_type == EVENT_CLOSE_SL or (loss_attr and loss_attr != "N/A"):
        lines.append(f"⚖️ <b>Atribución de Pérdida:</b> <code>{html.escape(loss_attr)}</code>")

    lines.append("\n📌 <b>1. Resumen Ejecutivo</b>")
    lines.append(html.escape(str(audit.get("executive_summary") or "Sin resumen.")))

    lines.append("\n📐 <b>2. Auditoría Matemática y 12 Bloques de Agent07</b>")
    lines.append(
        f"• <b>Riesgo verificado:</b> <code>{mr.get('verified_risk_pct', 'N/D')}%</code> "
        f"(<code>${mr.get('verified_risk_usd', 'N/D')}</code>) | <b>12 Bloques OK:</b> {'✅ Sí' if mr.get('risk_guard_12_blocks_ok') else '❌ No'}"
    )
    if mr.get("violated_or_warned_blocks"):
        v_txt = ", ".join(str(x) for x in mr["violated_or_warned_blocks"])
        lines.append(f"• <b>Bloques alertados/violados:</b> <code>{html.escape(v_txt)}</code>")
    if mr.get("hidden_correlation_risk"):
        lines.append(f"• <b>Correlación USD / Índices:</b> {html.escape(str(mr['hidden_correlation_risk']))}")
    if mr.get("prop_firm_headroom"):
        lines.append(f"• <b>Margen For Traders:</b> {html.escape(str(mr['prop_firm_headroom']))}")
    for fnd in (mr.get("findings") or []):
        lines.append(f"  - {html.escape(str(fnd))}")

    lines.append("\n⚙️ <b>3. Coherencia de Agentes y Microestructura MTF</b>")
    lines.append(f"• <b>Coherencia Agentes:</b> {'✅ Sí' if ea.get('agent_coherence_ok') else '❌ Contradicción detectada'}")
    if ea.get("price_action_mtf_verdict"):
        lines.append(f"• <b>Estructura M5/M15/H1/H4/D1:</b> {html.escape(str(ea['price_action_mtf_verdict']))}")
    if ea.get("microstructure_quality"):
        lines.append(f"• <b>Microestructura:</b> {html.escape(str(ea['microstructure_quality']))}")
    for ct in (ea.get("contradictions") or []):
        lines.append(f"  - ⚠️ {html.escape(str(ct))}")
    if ea.get("sl_postmortem") and str(ea.get("sl_postmortem")).strip().upper() != "N/A":
        lines.append(f"• <b>Post-Mortem SL:</b> {html.escape(str(ea['sl_postmortem']))}")

    lines.append("\n🔀 <b>4. Confluencia Cross-Strategy (Solo Motores Independientes)</b>")
    agree = cs.get("agreeing_independent_engines") or []
    other = cs.get("neutral_or_opposing_engines") or []
    lines.append(f"• <b>Motor Origen:</b> <code>{html.escape(str(cs.get('originating_engine', 'N/D')))}</code>")
    lines.append(f"• <b>Coinciden:</b> <code>{html.escape(', '.join(str(x) for x in agree) if agree else 'Ninguno')}</code>")
    if other:
        lines.append(f"• <b>Neutrales/Opuestos:</b> <code>{html.escape(', '.join(str(x) for x in other))}</code>")
    if cs.get("confluence_verdict"):
        lines.append(f"• <b>Dictamen:</b> {html.escape(str(cs['confluence_verdict']))}")

    lines.append("\n🔭 <b>5. Suficiencia de Datos y Puntos Ciegos</b>")
    lines.append(f"• <b>Visibilidad Completa:</b> {'✅ Sí' if ds.get('visibility_complete') else '⚠️ Puntos ciegos detectados'}")
    for bs in (ds.get("blind_spots_detected") or []):
        lines.append(f"  - 🕶️ {html.escape(str(bs))}")
    for mv in (ds.get("missing_variables_to_inject") or []):
        lines.append(f"  - ➕ Inyectar: <code>{html.escape(str(mv))}</code>")
    if ds.get("verdict"):
        lines.append(f"• <b>Dictamen:</b> {html.escape(str(ds['verdict']))}")

    # Telemetría compacta de costo real al pie del Mensaje 1
    in_t = int(usage.get("prompt_tokens") or 0)
    cache_t = int(usage.get("cached_tokens") or 0)
    out_t = int(usage.get("completion_tokens") or 0)
    reas_t = int(usage.get("reasoning_tokens") or 0)
    cost_v = usage.get("cost_usd")
    cost_str = f"${float(cost_v):.4f} USD" if cost_v is not None else "N/D"
    raw_model_lbl = str(usage.get("model") or os.getenv("ACTIVE_LLM_MODEL") or "IA").strip()
    short_model_lbl = raw_model_lbl.split("/")[-1] if "/" in raw_model_lbl else raw_model_lbl
    lines.append("━━━━━━━━━━━━━━")
    lines.append(
        f"💳 <b>{html.escape(short_model_lbl)} ({html.escape(effort)}):</b> <code>{cost_str}</code> | "
        f"in=<code>{in_t:,}</code> · cache=<code>{cache_t:,}</code> · out=<code>{out_t:,}</code> (raz=<code>{reas_t:,}</code>)"
    )

    msg1_html = "\n".join(lines)

    raw_fix = audit.get("antigravity_fix_prompt")
    msg2_prompt = str(raw_fix).strip() if (raw_fix and str(raw_fix).strip() and status != "OPTIMO") else None
    return msg1_html, msg2_prompt


def dispatch_neon_telegram_report(
    ticket: int,
    symbol: str,
    side: str,
    event_type: str,
    effort: str,
    audit: Dict[str, Any],
    usage: Dict[str, Any],
    chat_id: Optional[str] = None,
) -> Dict[str, bool]:
    """
    Envía el Mensaje 1 siempre vía `send_telegram_long_html()` y el Mensaje 2 ÚNICAMENTE
    si `antigravity_fix_prompt` está poblado (solo texto puro del prompt + `.txt` si >3800 chars).
    """
    from telegram_notifier import send_telegram_document, send_telegram_long_html, send_telegram_message

    msg1_html, msg2_prompt = format_neon_telegram_messages(
        ticket=ticket, symbol=symbol, side=side, event_type=event_type,
        effort=effort, audit=audit, usage=usage,
    )
    ok1 = send_telegram_long_html(msg1_html, chat_id=chat_id)
    ok2 = False
    doc_sent = False

    if msg2_prompt:
        time.sleep(0.35)
        escaped_wrapped = f"<pre><code>{html.escape(msg2_prompt)}</code></pre>"
        if len(escaped_wrapped) <= 4000:
            ok2 = send_telegram_message(
                escaped_wrapped,
                parse_mode="HTML",
                chat_id=chat_id,
                timeout=12,
            )
            if not ok2:
                doc_sent = send_telegram_document(
                    content=msg2_prompt.encode("utf-8"),
                    filename=f"antigravity_fix_prompt_{int(ticket)}_{event_type.lower()}.txt",
                    caption=f"antigravity_fix_prompt #{int(ticket)} ({symbol})",
                    chat_id=chat_id,
                )
                ok2 = send_telegram_message(msg2_prompt[:4000], parse_mode="", chat_id=chat_id, timeout=12)
        else:
            # Adjuntar el prompt puro intacto como .txt (sin inyectar "[Parte 1/2]" dentro del código copiable)
            doc_sent = send_telegram_document(
                content=msg2_prompt.encode("utf-8"),
                filename=f"antigravity_fix_prompt_{int(ticket)}_{event_type.lower()}.txt",
                caption=f"antigravity_fix_prompt #{int(ticket)} ({symbol})",
                chat_id=chat_id,
            )
            # Enviar además bloques puros `<pre><code>...</code></pre>` <= 4000 chars sin cabeceras mezcladas
            rem = msg2_prompt
            all_parts_ok = True
            while rem:
                raw_budget = min(len(rem), 3400)
                if raw_budget < len(rem):
                    cut = rem.rfind("\n", 0, raw_budget)
                    if cut <= 0:
                        cut = raw_budget
                else:
                    cut = len(rem)
                slice_txt = rem[:cut]
                wrapped_part = f"<pre><code>{html.escape(slice_txt)}</code></pre>"
                while len(wrapped_part) > 4000 and cut > 200:
                    cut = int(cut * 0.85)
                    slice_txt = rem[:cut]
                    wrapped_part = f"<pre><code>{html.escape(slice_txt)}</code></pre>"
                part_ok = send_telegram_message(wrapped_part, parse_mode="HTML", chat_id=chat_id, timeout=12)
                if not part_ok:
                    part_ok = send_telegram_message(slice_txt[:4000], parse_mode="", chat_id=chat_id, timeout=12)
                all_parts_ok = all_parts_ok and part_ok
                rem = rem[cut:].lstrip("\n")
                if rem:
                    time.sleep(0.25)
            ok2 = all_parts_ok
    return {"msg1_sent": ok1, "msg2_sent": ok2, "doc_sent": doc_sent}


# =====================================================================
# 8. VALIDADOR DE CONTRATO ANTI-NONE + INVOCACIÓN A GEMINI 4 NEON
# =====================================================================

def _validate_payload_contract(payload: Dict[str, Any], event_type: str, ticket: int = 0) -> List[str]:
    """
    Validador automático anti-None ejecutado justo antes de serializar el payload hacia OpenRouter.
    Detecta llaves rotas o valores críticos faltantes, registra un WARNING explícito en el log
    e inyecta `payload["wiring_warnings"]` para impedir auditorías ciegas silenciosas.
    """
    warnings_list: List[str] = []

    if event_type == EVENT_OPEN:
        a11 = payload.get("agents_11_summary") or {}
        a07 = a11.get("agent_07_risk_guard_12_blocks") or {}
        pre = payload.get("precomputed_metrics") or {}
        ex = payload.get("execution_telemetry") or {}
        dxy = pre.get("synthetic_dxy") or {}

        checks = [
            ("agents_11_summary.agent_01_score", a11.get("agent_01_score")),
            ("agents_11_summary.agent_01_regime", a11.get("agent_01_regime")),
            ("agents_11_summary.agent_07_risk_guard_12_blocks.trades_today_count", a07.get("trades_today_count")),
            ("agents_11_summary.agent_07_risk_guard_12_blocks.margin_used_pct", a07.get("margin_used_pct")),
            ("agents_11_summary.agent_07_risk_guard_12_blocks.daily_dd_used_usd", a07.get("daily_dd_used_usd")),
            ("precomputed_metrics.vwap", pre.get("vwap")),
            ("precomputed_metrics.synthetic_dxy.dxy_value", dxy.get("dxy_value") if isinstance(dxy, dict) else None),
            ("execution_telemetry.volume", ex.get("volume") if (ex.get("volume") or 0) > 0 else None),
            ("execution_telemetry.sl", ex.get("sl") if (ex.get("sl") or 0) > 0 else None),
        ]
        for field_path, val in checks:
            if val is None or (isinstance(val, str) and not val.strip()):
                warnings_list.append(f"MISSING_OR_NONE: {field_path}")
    else:
        acc = payload.get("account_live_dynamic") or {}
        pre_now = payload.get("precomputed_metrics_now") or {}
        mtf_now = pre_now.get("mtf_indicators") or {}
        dxy_now = pre_now.get("synthetic_dxy") or {}

        checks = [
            ("account_live_dynamic.margin_used_pct", acc.get("margin_used_pct")),
            ("precomputed_metrics_now.synthetic_dxy.dxy_value", dxy_now.get("dxy_value") if isinstance(dxy_now, dict) else None),
            ("precomputed_metrics_now.mtf_indicators.atr_m15_pips", mtf_now.get("atr_m15_pips")),
        ]
        if event_type == EVENT_CLOSE_SL:
            slf = payload.get("sl_forensics") or {}
            checks.extend([
                ("close_deal_telemetry", payload.get("close_deal_telemetry") or None),
                ("sl_forensics.time_and_session.trade_duration_minutes", (slf.get("time_and_session") or {}).get("trade_duration_minutes")),
                ("sl_forensics.mfe_excursion.mfe_r", (slf.get("mfe_excursion") or {}).get("mfe_r")),
                ("sl_forensics.sl_hit_anatomy.m5_hit_candle_type", (slf.get("sl_hit_anatomy") or {}).get("m5_hit_candle_type")),
            ])
            if not payload.get("original_open_snapshot"):
                warnings_list.append("MISSING_OR_NONE: original_open_snapshot (no encontrado en SQLite)")
        for field_path, val in checks:
            if val is None or (isinstance(val, str) and not val.strip()):
                warnings_list.append(f"MISSING_OR_NONE: {field_path}")

    payload["wiring_warnings"] = warnings_list
    if warnings_list:
        print(
            f"[NeonQuantAuditor] WARNING — Contrato de payload incompleto "
            f"(#{int(ticket)} · {event_type}): {', '.join(warnings_list)}"
        )
    return warnings_list


def _run_neon_audit_core(
    ticket: int,
    event_type: str,
    payload: Dict[str, Any],
    exec_ref_utc: dt.datetime,
    srv_offset_sec: float,
    chat_id: Optional[str] = None,
    send_telegram: bool = True,
) -> Dict[str, Any]:
    effort, max_tokens = EFFORT_BY_EVENT.get(event_type, ("medium", 8000))
    if effort not in ALLOWED_NEON_EFFORTS:
        effort = "high"
    target_audit_model = MODEL_BY_EVENT.get(event_type, AUDIT_PRIMARY_MODEL_ID)

    _validate_payload_contract(payload, event_type=event_type, ticket=ticket)

    llm = get_llm_manager()
    user_content = (
        f"EVENTO DE AUDITORÍA: {event_type} | TICKET #{int(ticket)} | SÍMBOLO: {payload.get('symbol')} ({payload.get('side')})\n"
        f"NIVEL DE RAZONAMIENTO ASIGNADO: {effort}\n"
        "Audita rigurosamente el siguiente payload JSON completo (incluye velas OHLCV en CSV compacto y métricas precalculadas) "
        "y responde EXCLUSIVAMENTE con el JSON estructurado requerido:\n\n"
        f"{json.dumps(payload, ensure_ascii=False, default=str)}"
    )

    resp_text, err, usage = llm.generate_chat_text_with_usage(
        system_prompt=NEON_STATIC_SYSTEM_PROMPT,
        messages=[{"role": "user", "content": user_content}],
        temperature=0.1,
        max_tokens=max_tokens,
        model_override=target_audit_model,
        reasoning_effort=effort,
        response_format={"type": "json_object"},
    )

    if err or not resp_text:
        fallback = {
            "audit_status": "FALLO_DE_SISTEMA",
            "loss_attribution": "N/A",
            "executive_summary": (
                f"No se pudo completar la auditoría automática de Gemini 4 Neon por un fallo de conexión/API ({err or 'respuesta vacía'}). "
                "Esto es un error del servicio de auditoría, no necesariamente de la orden en MT5."
            ),
            "math_and_risk_check": {"passed": False, "risk_guard_12_blocks_ok": False, "findings": ["No fue posible verificar la respuesta de la API de auditoría."]},
            "execution_and_agents_check": {"agent_coherence_ok": False, "contradictions": [f"Error de conexión con el auditor IA: {err or 'respuesta vacía'}"]},
            "cross_strategy_confluence": payload.get("cross_strategy_probe") or {},
            "data_sufficiency_audit": {"visibility_complete": False, "blind_spots_detected": ["Fallo de comunicación con el auditor IA"]},
            "antigravity_fix_prompt": None,
        }
        parsed = _enforce_deterministic_timestamps_and_schema(fallback, payload, exec_ref_utc, srv_offset_sec)
    else:
        try:
            raw_obj = _parse_neon_json_response(resp_text)
        except Exception as parse_exc:
            # Reintento único automático con respuesta compacta y esfuerzo "low" para evitar truncamiento de JSON
            retry_msg = (
                user_content
                + "\n\nIMPORTANTE: Tu respuesta anterior quedó incompleta o con sintaxis JSON inválida. "
                "Devuelve AHORA un objeto JSON 100% válido, completo y conciso (escapando correctamente comillas y saltos de línea)."
            )
            retry_model = AUDIT_DEEP_MODEL_ID if target_audit_model == AUDIT_PRIMARY_MODEL_ID else target_audit_model
            resp_retry, err_retry, usage_retry = llm.generate_chat_text_with_usage(
                system_prompt=NEON_STATIC_SYSTEM_PROMPT,
                messages=[{"role": "user", "content": retry_msg}],
                temperature=0.05,
                max_tokens=max(int(max_tokens), 12000),
                model_override=retry_model,
                reasoning_effort="low",
                response_format={"type": "json_object"},
            )
            if isinstance(usage, dict) and isinstance(usage_retry, dict) and (usage_retry.get("total_tokens") or 0) > 0:
                usage = {
                    **usage_retry,
                    "prompt_tokens": int(usage.get("prompt_tokens") or 0) + int(usage_retry.get("prompt_tokens") or 0),
                    "completion_tokens": int(usage.get("completion_tokens") or 0) + int(usage_retry.get("completion_tokens") or 0),
                    "reasoning_tokens": int(usage.get("reasoning_tokens") or 0) + int(usage_retry.get("reasoning_tokens") or 0),
                    "cached_tokens": int(usage.get("cached_tokens") or 0) + int(usage_retry.get("cached_tokens") or 0),
                    "total_tokens": int(usage.get("total_tokens") or 0) + int(usage_retry.get("total_tokens") or 0),
                    "cost_usd": (
                        round(float(usage.get("cost_usd") or 0.0) + float(usage_retry.get("cost_usd") or 0.0), 6)
                        if (usage.get("cost_usd") is not None or usage_retry.get("cost_usd") is not None)
                        else None
                    ),
                }
            raw_obj = None
            if not err_retry and resp_retry:
                try:
                    raw_obj = _parse_neon_json_response(resp_retry)
                except Exception as retry_parse_exc:
                    parse_exc = retry_parse_exc
                    resp_text = resp_retry
            if raw_obj is None:
                raw_saved = _save_broken_neon_raw(ticket, event_type, resp_text)
                partial_sum = _extract_readable_partial_summary(resp_text)
                saved_note = f" Archivo de diagnóstico: {raw_saved.name}." if raw_saved else ""
                if partial_sum:
                    human_summary = (
                        f"El reporte de Gemini 4 Neon se cortó antes de terminar el formato estructurado, pero alcanzó a detectar lo siguiente: "
                        f"{partial_sum} "
                        f"(Puedes lanzar /audit {int(ticket)} para regenerar el análisis completo.{saved_note})"
                    )
                else:
                    human_summary = (
                        f"El auditor Gemini 4 Neon devolvió una respuesta incompleta o mal formateada tras 2 intentos "
                        f"(motivo técnico: {parse_exc}). Esto es un fallo del formateo del auditor, no necesariamente de tu orden; "
                        f"usa /audit {int(ticket)} para repetir el análisis.{saved_note}"
                    )
                raw_obj = {
                    "audit_status": "FALLO_DE_SISTEMA",
                    "loss_attribution": "N/A",
                    "executive_summary": human_summary,
                    "math_and_risk_check": {
                        "passed": False,
                        "risk_guard_12_blocks_ok": False,
                        "findings": [f"Respuesta incompleta del auditor IA ({parse_exc}).{saved_note}"],
                    },
                    "execution_and_agents_check": {
                        "agent_coherence_ok": False,
                        "contradictions": [
                            "El auditor IA no cerró correctamente su respuesta JSON; la respuesta cruda se guardó en disco sin mostrarse en bruto."
                        ],
                    },
                    "cross_strategy_confluence": payload.get("cross_strategy_probe") or {},
                    "data_sufficiency_audit": {
                        "visibility_complete": False,
                        "blind_spots_detected": ["Respuesta incompleta del auditor IA (reintentar con /audit)"],
                    },
                    "antigravity_fix_prompt": None,
                }
        parsed = _enforce_deterministic_timestamps_and_schema(raw_obj, payload, exec_ref_utc, srv_offset_sec)

    store = get_neon_audit_store()
    sym = str(payload.get("symbol") or "N/D")
    side = str(payload.get("side") or "N/D")
    store.save_audit(ticket=ticket, event_type=event_type, symbol=sym, side=side, effort=effort, parsed_audit=parsed, usage=usage)

    tg_res = {"msg1_sent": False, "msg2_sent": False, "doc_sent": False}
    if send_telegram:
        tg_res = dispatch_neon_telegram_report(
            ticket=ticket, symbol=sym, side=side, event_type=event_type,
            effort=effort, audit=parsed, usage=usage, chat_id=chat_id,
        )
    return {"audit": parsed, "usage": usage, "telegram": tg_res, "effort": effort}


def dispatch_neon_open_audit_async(
    pipeline_res: Dict[str, Any],
    broker_doc: Optional[Dict[str, Any]] = None,
    engine: Optional[MT5ExecutionEngine] = None,
) -> None:
    """Disparador asíncrono (0 ms en hilo trading) tras apertura real confirmada en MT5 (`effort='medium'`)."""
    b_doc = broker_doc or pipeline_res.get("agent_08_broker") or {}
    ticket = int(b_doc.get("order_ticket") or 0)
    if ticket <= 0 or not b_doc.get("executed"):
        return

    exec_utc = dt.datetime.now(dt.timezone.utc)
    key = f"{ticket}:{EVENT_OPEN}"
    with _AUDIT_INFLIGHT_LOCK:
        if key in _AUDIT_INFLIGHT_KEYS:
            return
        _AUDIT_INFLIGHT_KEYS.add(key)

    def _worker() -> None:
        try:
            time.sleep(0.5)
            eng = engine or get_shared_mt5_engine()
            srv_now = eng.get_server_time() if hasattr(eng, "get_server_time") else dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)
            srv_off = (srv_now - dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)).total_seconds()
            payload = AuditPayloadBuilder.build_open_payload(
                ticket=ticket, pipeline_res=pipeline_res, broker_doc=b_doc, engine=eng, exec_utc=exec_utc
            )
            store = get_neon_audit_store()
            ts_in = payload.get("timestamps") or {}
            store.save_open_snapshot(
                ticket=ticket,
                symbol=str(payload.get("symbol") or ""),
                side=str(payload.get("side") or ""),
                originating_engine=str(payload.get("originating_engine") or "DST_ORB"),
                exec_time_utc4=str(ts_in.get("execution_time_utc4") or ""),
                exec_time_mt5=str(ts_in.get("execution_time_mt5") or ""),
                snapshot_payload=payload,
            )
            _run_neon_audit_core(
                ticket=ticket, event_type=EVENT_OPEN, payload=payload,
                exec_ref_utc=exec_utc, srv_offset_sec=srv_off, send_telegram=True,
            )
        except Exception as exc:
            print(f"[NeonQuantAuditor] Error en auditoría de apertura #{ticket}: {exc}")
        finally:
            with _AUDIT_INFLIGHT_LOCK:
                _AUDIT_INFLIGHT_KEYS.discard(key)

    threading.Thread(target=_worker, daemon=True).start()


def audit_stop_loss_close_async(
    ticket: int,
    close_deal_info: Dict[str, Any],
    engine: Optional[MT5ExecutionEngine] = None,
) -> None:
    """Disparador asíncrono tras cierre por Stop Loss con pérdida neta < 0 (`effort='high'`, max_tokens=12000)."""
    store = get_neon_audit_store()
    if store.has_audit(ticket, EVENT_CLOSE_SL):
        return
    key = f"{ticket}:{EVENT_CLOSE_SL}"
    with _AUDIT_INFLIGHT_LOCK:
        if key in _AUDIT_INFLIGHT_KEYS:
            return
        _AUDIT_INFLIGHT_KEYS.add(key)

    close_ref_utc = dt.datetime.now(dt.timezone.utc)

    def _worker() -> None:
        try:
            eng = engine or get_shared_mt5_engine()
            srv_now = eng.get_server_time() if hasattr(eng, "get_server_time") else dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)
            srv_off = (srv_now - dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)).total_seconds()
            saved_snap = store.load_open_snapshot(ticket)
            payload = AuditPayloadBuilder.build_sl_close_or_manual_payload(
                ticket=ticket, event_type=EVENT_CLOSE_SL, engine=eng,
                saved_open_snapshot=saved_snap, close_deal_info=close_deal_info,
            )
            _run_neon_audit_core(
                ticket=ticket, event_type=EVENT_CLOSE_SL, payload=payload,
                exec_ref_utc=close_ref_utc, srv_offset_sec=srv_off, send_telegram=True,
            )
        except Exception as exc:
            print(f"[NeonQuantAuditor] Error en auditoría post-SL #{ticket}: {exc}")
        finally:
            with _AUDIT_INFLIGHT_LOCK:
                _AUDIT_INFLIGHT_KEYS.discard(key)

    threading.Thread(target=_worker, daemon=True).start()


def run_manual_neon_audit(
    ticket: Optional[int] = None,
    engine: Optional[MT5ExecutionEngine] = None,
    chat_id: Optional[str] = None,
) -> Dict[str, Any]:
    """Ejecuta consulta manual `/audit [ticket]` en `effort='high'` (max_tokens=12000)."""
    eng = engine or get_shared_mt5_engine()
    store = get_neon_audit_store()

    target_t = ticket
    if not target_t:
        open_pos = eng.get_open_positions() or []
        if open_pos:
            target_t = int(open_pos[-1].get("ticket", 0))
        else:
            target_t = store.get_latest_ticket()

    if not target_t or int(target_t) <= 0:
        from telegram_notifier import send_telegram_message
        send_telegram_message(
            "ℹ️ <b>/audit:</b> No hay posiciones abiertas ni snapshots recientes registrados en SQLite. Usa <code>/audit &lt;ticket&gt;</code>.",
            chat_id=chat_id,
        )
        return {"ok": False, "error": "no_ticket"}

    req_utc = dt.datetime.now(dt.timezone.utc)
    srv_now = eng.get_server_time() if hasattr(eng, "get_server_time") else req_utc.replace(tzinfo=None)
    srv_off = (srv_now - req_utc.replace(tzinfo=None)).total_seconds()
    saved_snap = store.load_open_snapshot(int(target_t))
    close_info = _inspect_closed_ticket_deal(eng, int(target_t))

    payload = AuditPayloadBuilder.build_sl_close_or_manual_payload(
        ticket=int(target_t), event_type=EVENT_MANUAL, engine=eng,
        saved_open_snapshot=saved_snap, close_deal_info=close_info,
    )
    return _run_neon_audit_core(
        ticket=int(target_t), event_type=EVENT_MANUAL, payload=payload,
        exec_ref_utc=req_utc, srv_offset_sec=srv_off, chat_id=chat_id, send_telegram=True,
    )


# =====================================================================
# 9. WATCHER INDEPENDIENTE DE CIERRES POR STOP LOSS (MT5 PYTHON)
# =====================================================================

def _inspect_closed_ticket_deal(engine: MT5ExecutionEngine, ticket: int) -> Optional[Dict[str, Any]]:
    try:
        with MT5_GLOBAL_LOCK:
            engine.ensure_connected()
            deals = mt5.history_deals_get(position=int(ticket))
        if not deals:
            return None
        closes = [d for d in deals if is_real_trade_close_deal(d)]
        if not closes:
            return None
        last_c = max(closes, key=lambda x: int(getattr(x, "time", 0)))
        first_o = min(deals, key=lambda x: int(getattr(x, "time", 0)))
        gross = sum(float(getattr(d, "profit", 0.0)) for d in deals)
        comm = sum(float(getattr(d, "commission", 0.0)) for d in deals)
        swap = sum(float(getattr(d, "swap", 0.0)) for d in deals)
        net = round(gross + comm + swap, 2)
        reason_code = int(getattr(last_c, "reason", 0) or 0)
        sl_const = int(getattr(mt5, "DEAL_REASON_SL", 4))
        open_ts = int(getattr(first_o, "time", 0) or 0)
        close_ts = int(getattr(last_c, "time", 0) or 0)
        hold_min = round(max(0.0, (close_ts - open_ts) / 60.0), 2) if (open_ts > 0 and close_ts >= open_ts) else None
        raw_sym = str(getattr(last_c, "symbol", "") or "")
        side = "BUY" if int(getattr(first_o, "type", 0)) == 0 else "SELL"
        open_mt5_dt = dt.datetime.fromtimestamp(open_ts, tz=dt.timezone.utc).replace(tzinfo=None) if open_ts > 0 else None
        close_mt5_dt = dt.datetime.fromtimestamp(close_ts, tz=dt.timezone.utc).replace(tzinfo=None) if close_ts > 0 else dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)
        return {
            "ticket": int(ticket),
            "raw_symbol": raw_sym,
            "symbol": canonical_symbol(raw_sym),
            "side": side,
            "entry_price": float(getattr(first_o, "price", 0.0) or 0.0),
            "close_price": float(getattr(last_c, "price", 0.0) or 0.0),
            "volume": round(sum(float(getattr(d, "volume", 0.0) or 0.0) for d in closes), 2),
            "gross_pnl_usd": round(gross, 2),
            "commission_usd": round(comm, 2),
            "swap_usd": round(swap, 2),
            "net_pnl_usd": net,
            "reason_code": reason_code,
            "is_stop_loss_loss": (reason_code == sl_const or "sl" in str(getattr(last_c, "comment", "")).lower()) and net < -0.05,
            "hold_minutes": hold_min,
            "open_ts_srv": open_ts,
            "close_ts_srv": close_ts,
            "open_time_mt5": open_mt5_dt.strftime("%Y-%m-%d %H:%M:%S MT5") if open_mt5_dt is not None else None,
            "close_time_mt5": close_mt5_dt.strftime("%Y-%m-%d %H:%M:%S MT5"),
            "close_time_utc4": get_venezuela_now().strftime("%Y-%m-%d %H:%M:%S UTC-4"),
        }
    except Exception:
        return None


class TradeCloseSLWatcher:
    """
    Hilo daemon ligero que vigila `mt5.history_deals_get()` cada `poll_seconds` para detectar
    cierres reales por Stop Loss (`DEAL_REASON_SL` con pérdida neta < 0) y disparar Neon `high`.
    """

    def __init__(
        self,
        engine: Optional[MT5ExecutionEngine] = None,
        poll_seconds: float = 15.0,
        state_path: Path = SL_WATCHER_STATE_PATH,
    ) -> None:
        self.engine = engine or get_shared_mt5_engine()
        self.poll_seconds = max(5.0, float(poll_seconds))
        self.state_path = Path(state_path)
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._start_srv_ts: int = 0

    def is_alive(self) -> bool:
        return bool(self._running and self._thread is not None and self._thread.is_alive())

    def _load_last_srv_ts(self) -> Optional[int]:
        try:
            if self.state_path.exists():
                data = json.loads(self.state_path.read_text(encoding="utf-8"))
                ts_val = int(data.get("last_srv_ts", 0) or 0)
                if ts_val > 0:
                    return ts_val
        except Exception:
            pass
        return None

    def _save_last_srv_ts(self, srv_ts: int) -> None:
        try:
            write_json_atomic_durable(
                self.state_path,
                {
                    "last_srv_ts": int(srv_ts),
                    "updated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                },
            )
        except Exception:
            pass

    def start(self) -> None:
        if self.is_alive():
            return
        self._running = True
        try:
            srv_now = self.engine.get_server_time()
            now_srv_ts = int(srv_now.replace(tzinfo=dt.timezone.utc).timestamp())
        except Exception:
            now_srv_ts = int(time.time())
        saved_ts = self._load_last_srv_ts()
        if saved_ts is not None and saved_ts > 0:
            # Recuperación ante apagones >5 min (hasta 24h atrás) para no perder auditorías CLOSE_SL
            self._start_srv_ts = max(saved_ts - 60, now_srv_ts - 86400)
        else:
            self._start_srv_ts = now_srv_ts - 300
        self._thread = threading.Thread(target=self._loop, daemon=True, name="NeonSLWatcher")
        self._thread.start()

    def stop(self) -> None:
        self._running = False

    def _loop(self) -> None:
        store = get_neon_audit_store()
        sl_const = int(getattr(mt5, "DEAL_REASON_SL", 4))
        while self._running:
            try:
                with MT5_GLOBAL_LOCK:
                    self.engine.ensure_connected()
                    srv_now = self.engine.get_server_time()
                    srv_ts = int(srv_now.replace(tzinfo=dt.timezone.utc).timestamp())
                    deals = mt5.history_deals_get(self._start_srv_ts, srv_ts + 300)
                if deals:
                    by_pos: Dict[int, List[Any]] = {}
                    for d in deals:
                        pid = int(getattr(d, "position_id", 0) or 0)
                        if pid > 0:
                            by_pos.setdefault(pid, []).append(d)
                    open_ids = {int(p.get("ticket", 0)) for p in (self.engine.get_open_positions() or [])}
                    for pid, p_deals in by_pos.items():
                        if pid in open_ids or store.has_audit(pid, EVENT_CLOSE_SL):
                            continue
                        closes = [d for d in p_deals if is_real_trade_close_deal(d)]
                        if not closes:
                            continue
                        last_c = max(closes, key=lambda x: int(getattr(x, "time", 0)))
                        if int(getattr(last_c, "time", 0)) < self._start_srv_ts:
                            continue
                        net = round(sum(float(getattr(d, "profit", 0.0)) + float(getattr(d, "commission", 0.0)) + float(getattr(d, "swap", 0.0)) for d in p_deals), 2)
                        rc = int(getattr(last_c, "reason", 0) or 0)
                        cmt = str(getattr(last_c, "comment", "")).lower()
                        if (rc == sl_const or "sl" in cmt) and net < -0.05:
                            c_info = _inspect_closed_ticket_deal(self.engine, pid)
                            if c_info and c_info.get("is_stop_loss_loss"):
                                audit_stop_loss_close_async(pid, c_info, engine=self.engine)
                self._save_last_srv_ts(srv_ts)
            except Exception as exc:
                print(f"[NeonSLWatcher] Aviso de ciclo: {exc}")
            time.sleep(self.poll_seconds)


_GLOBAL_SL_WATCHER: Optional[TradeCloseSLWatcher] = None


def get_trade_close_sl_watcher() -> Optional[TradeCloseSLWatcher]:
    return _GLOBAL_SL_WATCHER


def start_trade_close_sl_watcher(engine: Optional[MT5ExecutionEngine] = None) -> TradeCloseSLWatcher:
    global _GLOBAL_SL_WATCHER
    if _GLOBAL_SL_WATCHER is None:
        _GLOBAL_SL_WATCHER = TradeCloseSLWatcher(engine=engine)
    elif engine is not None:
        _GLOBAL_SL_WATCHER.engine = engine
    _GLOBAL_SL_WATCHER.start()
    return _GLOBAL_SL_WATCHER
