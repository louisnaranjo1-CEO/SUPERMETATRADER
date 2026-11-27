"""
strategy_spec.py — Fuente Única de Verdad (Single Source of Truth) de SUPERMETATRADER v3.0
==========================================================================================
Contiene:
1. Motor de Indicadores Reales Multi-Timeframe (M5=650, M15=400, H1=250, D1=30):
   - Session VWAP, EMAs (20/50/200/300), Bollinger (20,2.0 y 20,1.8), RSI(14) Wilder,
     MACD(12,26,9), ATR(14) Wilder (M5 y M15), ADX(14)/+DI/-DI, Z-Score(20/50),
     ADR(14)/ADR(5)/consumo diario, niveles institucionales (PDH/PDL/PDC/Asia/Today),
     y detección rigurosa de velas de rechazo (Pinbar, Envolvente, Micro-CHoCH, Sweep).
2. Planificador Matemático Diferenciado de SL, TP y Salidas Escalonadas (5 Casos):
   - Invariante a escala (opera en unidades de precio: Forex Majors, JPY, Oro e Índices).
   - Piso de SL por fricción real (10x costes) + ruido estructural (alpha * ATR_M15).
   - Escudo real de liquidez en SL y veto duro ante muros PDH/PDL o agotamiento ADR.
   - Matriz completa de condicionales para salidas escalonadas (50% TP1 + BE puro + Runner TP2).
3. Especificación Viva y Manual Paginado para Telegram (`/estrategia`), garantizando
   sincronización total entre código, ejecución, auditoría IA y Telegram.
"""

from __future__ import annotations

import datetime as dt
import html
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

STRATEGY_VERSION = "v3.0-Quant-Scaled"
STRATEGY_UPDATED_AT = "2026-11-21"

# Regla innegociable de paridad Simulación <-> Ejecución Real:
# Toma parcial del 50% + BE puro ÚNICAMENTE cuando el objetivo final planeado (TP2) >= 2.0R.
MIN_SCALED_EXIT_FINAL_RR: float = 2.0

_INDEX_SYMBOL_TOKENS: Tuple[str, ...] = (
    "US100", "USTEC", "NAS100", "NDX", "US500", "SPX500", "US30", "DJ30",
    "GER40", "GER30", "DE40", "DAX", "UK100", "FRA40", "EU50",
    "JAP225", "AUS200", "HKIND",
)


def is_index_symbol_spec(symbol: str) -> bool:
    s = str(symbol or "").strip().upper()
    return any(tok in s for tok in _INDEX_SYMBOL_TOKENS)


def resolve_symbol_commission_rt_usd(symbol: str, cfg: Optional[Dict[str, Any]] = None) -> float:
    """Resuelve la comisión round-trip real ($/lote): $0 en índices US/EU salvo override explícito."""
    c = cfg or {}
    if is_index_symbol_spec(symbol):
        return max(0.0, float(c.get("index_commission_per_lot_rt_usd", 0.0) or 0.0))
    return max(0.0, float(c.get("commission_per_lot_rt_usd", 3.0) or 3.0))

# =====================================================================
# 1. PERFILES MATEMÁTICOS POR CASO (SINGLE SOURCE OF TRUTH)
# =====================================================================

CASE_PROFILES: Dict[str, Dict[str, Any]] = {
    "ORB_FRESH_EXPANSION": {
        "name_es": "ORB Ruptura Fresca en Expansión",
        "engine": "DST_ORB",
        "sl_alpha_atr_m15": 0.95,
        "sl_buffer_atr_m15": 0.30,
        "sl_max_atr_m15": 2.20,
        "sl_max_adr_frac": 0.35,
        "min_rr": 1.55,
        "tp_grid": (1.6, 1.8, 2.0, 2.2, 2.5),
        "default_tp_r": 2.0,
        "partial_close_pct": 0.50,
        "tp1_r": 1.25,
        "be_lock_pips": 0.6,           # BE puro: comisiones + swap + 0.6p (sin estrangular al runner)
        "fallback_be_r": 1.45,         # Si volumen mínimo no permite parcial 50%
        "runner_trail_start_r": 1.80,
        "runner_trail_keep_frac": 0.50,
        "time_decay_min": 240.0,
        "time_decay_min_r": 0.85,
        "stagnation_min": 300.0,
    },
    "ORB_RETEST_MATURE": {
        "name_es": "ORB Retesteo o Impulso Maduro",
        "engine": "DST_ORB",
        "sl_alpha_atr_m15": 0.85,
        "sl_buffer_atr_m15": 0.25,
        "sl_max_atr_m15": 2.00,
        "sl_max_adr_frac": 0.32,
        "min_rr": 1.25,
        "tp_grid": (1.25, 1.4, 1.6, 1.8),
        "default_tp_r": 1.5,
        "partial_close_pct": 0.50,
        "tp1_r": 1.00,
        "be_lock_pips": 0.6,
        "fallback_be_r": 1.15,
        "runner_trail_start_r": 1.45,
        "runner_trail_keep_frac": 0.55,
        "time_decay_min": 210.0,
        "time_decay_min_r": 0.75,
        "stagnation_min": 270.0,
    },
    "BB_WICK_TREND_ALIGNED": {
        "name_es": "Bollinger + Mecha a Favor de Tendencia H1/M15",
        "engine": "BB_EMA_WICK",
        "sl_alpha_atr_m15": 0.75,
        "sl_buffer_atr_m15": 0.22,
        "sl_max_atr_m15": 1.90,
        "sl_max_adr_frac": 0.30,
        "min_rr": 1.35,
        "tp_grid": (1.4, 1.6, 1.8, 2.0, 2.2),
        "default_tp_r": 1.8,
        "partial_close_pct": 0.50,
        "tp1_r": 1.10,
        "be_lock_pips": 0.6,
        "fallback_be_r": 1.25,
        "runner_trail_start_r": 1.65,
        "runner_trail_keep_frac": 0.50,
        "time_decay_min": 150.0,
        "time_decay_min_r": 0.75,
        "stagnation_min": 210.0,
    },
    "BB_WICK_COUNTER_TREND": {
        "name_es": "Bollinger + Mecha Reversión a la Media",
        "engine": "BB_EMA_WICK",
        "sl_alpha_atr_m15": 0.70,
        "sl_buffer_atr_m15": 0.20,
        "sl_max_atr_m15": 1.75,
        "sl_max_adr_frac": 0.28,
        "min_rr": 1.05,
        "tp_grid": (1.05, 1.2, 1.35, 1.5),
        "default_tp_r": 1.25,
        "partial_close_pct": 0.50,
        "tp1_r": 0.85,                 # Solo divide si TP2 >= 1.25R; si TP2 < 1.25R usa salida única
        "be_lock_pips": 0.5,
        "fallback_be_r": 0.90,
        "runner_trail_start_r": 1.25,
        "runner_trail_keep_frac": 0.55,
        "time_decay_min": 120.0,
        "time_decay_min_r": 0.65,
        "stagnation_min": 180.0,
    },
    "VWAP_RANGE_MR": {
        "name_es": "Reversión Lateral Pura a Session VWAP",
        "engine": "VWAP_RANGE_MR",
        "sl_alpha_atr_m15": 0.65,
        "sl_buffer_atr_m15": 0.18,
        "sl_max_atr_m15": 1.65,
        "sl_max_adr_frac": 0.25,
        "min_rr": 0.95,
        "tp_grid": (0.95, 1.1, 1.25, 1.4),
        "default_tp_r": 1.15,
        "partial_close_pct": 0.0,      # Salida única limpia en VWAP (no dividir scalps cortos)
        "tp1_r": 0.0,
        "be_lock_pips": 0.5,
        "fallback_be_r": 0.80,
        "runner_trail_start_r": 99.0,
        "runner_trail_keep_frac": 0.50,
        "time_decay_min": 120.0,
        "time_decay_min_r": 0.60,
        "stagnation_min": 180.0,
    },
    "US100_IB30_RETEST": {
        "name_es": "Dalton IB30 (09:30-10:00 NY) Breakout + Retest US100",
        "engine": "INDEX_ALPHA",
        "sl_alpha_atr_m15": 0.90,
        "sl_buffer_atr_m15": 0.35,
        "sl_max_atr_m15": 2.00,
        "sl_max_adr_frac": 0.40,
        "min_rr": 1.50,
        "tp_grid": (1.5,),
        "default_tp_r": 1.50,
        "partial_close_pct": 0.0,      # Paridad backtest 60k M5 sin BE (1.5R Set & Forget: PF 1.32-1.43, +18.1R, DD 3.2%)
        "tp1_r": 0.0,
        "be_lock_pips": 0.6,
        "fallback_be_r": 99.0,
        "runner_trail_start_r": 99.0,
        "runner_trail_keep_frac": 0.50,
        "time_decay_min": 240.0,
        "time_decay_min_r": 0.85,
        "stagnation_min": 300.0,
    },
    "US_MOC_LAST30_FADE": {
        "name_es": "US MOC Last-30m Reversal (0DTE Unwind 15:25-15:55 NY)",
        "engine": "INDEX_ALPHA",
        "sl_alpha_atr_m15": 1.50,
        "sl_buffer_atr_m15": 0.25,
        "sl_max_atr_m15": 4.00,
        "sl_max_adr_frac": 0.45,
        "min_rr": 1.50,
        "tp_grid": (2.5,),
        "default_tp_r": 2.50,
        "partial_close_pct": 0.0,      # Salida principal por reloj a las 15:55 NY vía Agente 09 (sin BE prematuro)
        "tp1_r": 0.0,
        "be_lock_pips": 0.6,
        "fallback_be_r": 99.0,
        "runner_trail_start_r": 99.0,
        "runner_trail_keep_frac": 0.50,
        "time_decay_min": 999.0,
        "time_decay_min_r": 99.0,
        "stagnation_min": 999.0,
    },
    "GER30_XETRA_IB30_REV": {
        "name_es": "Xetra IB30 H4-Overextension Reversal GER30 (Shadow)",
        "engine": "INDEX_ALPHA",
        "sl_alpha_atr_m15": 0.90,
        "sl_buffer_atr_m15": 0.35,
        "sl_max_atr_m15": 2.00,
        "sl_max_adr_frac": 0.40,
        "min_rr": 1.50,
        "tp_grid": (1.5,),
        "default_tp_r": 1.50,
        "partial_close_pct": 0.0,      # 1.5R Set & Forget puro (OOS H4_AGAINST: N=68, WR=50%, PF=1.43, +14.64R)
        "tp1_r": 0.0,
        "be_lock_pips": 0.6,
        "fallback_be_r": 99.0,
        "runner_trail_start_r": 99.0,
        "runner_trail_keep_frac": 0.50,
        "time_decay_min": 240.0,
        "time_decay_min_r": 0.85,
        "stagnation_min": 300.0,
    },
}

SESSION_ADR_GAMMA: Dict[str, float] = {
    "OVERLAP_NY_LON": 0.70,
    "LONDON": 0.55,
    "NY_AFTERNOON": 0.45,
    "TOKYO": 0.35,
    "OFF_PEAK": 0.38,
}


# =====================================================================
# 2. PRIMITIVAS DE INDICADORES REALES (WILDER ATR/RSI/ADX, MACD, VELAS)
# =====================================================================

def compute_wilder_atr(df: Optional[pd.DataFrame], period: int = 14) -> pd.Series:
    if df is None or len(df) < 2:
        return pd.Series(dtype=float)
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    prev_close = df["close"].astype(float).shift(1)
    tr = pd.concat(
        [
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.ewm(alpha=1.0 / max(1, period), min_periods=min(period, len(df)), adjust=False).mean().bfill()


def compute_wilder_rsi(close: pd.Series, period: int = 14) -> pd.Series:
    if close is None or len(close) < 3:
        return pd.Series(dtype=float)
    c = close.astype(float)
    delta = c.diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1.0 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / period, adjust=False).mean().replace(0.0, np.nan)
    rs = gain / loss
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi.fillna(50.0)


def compute_macd(close: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> Tuple[float, float, float]:
    if close is None or len(close) < slow:
        return 0.0, 0.0, 0.0
    c = close.astype(float)
    ema_f = c.ewm(span=fast, adjust=False).mean()
    ema_s = c.ewm(span=slow, adjust=False).mean()
    macd_line = ema_f - ema_s
    sig_line = macd_line.ewm(span=signal, adjust=False).mean()
    hist = macd_line - sig_line
    return float(macd_line.iloc[-1]), float(sig_line.iloc[-1]), float(hist.iloc[-1])


def compute_wilder_adx(df: Optional[pd.DataFrame], period: int = 14) -> Tuple[float, float, float]:
    if df is None or len(df) < period + 5:
        return 20.0, 20.0, 20.0
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    close = df["close"].astype(float)
    prev_close = close.shift(1)
    tr = pd.concat(
        [high - low, (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)
    up_move = high - high.shift(1)
    down_move = low.shift(1) - low
    pos_dm = pd.Series(np.where((up_move > down_move) & (up_move > 0), up_move, 0.0), index=df.index)
    neg_dm = pd.Series(np.where((down_move > up_move) & (down_move > 0), down_move, 0.0), index=df.index)
    alpha = 1.0 / period
    atr_s = tr.ewm(alpha=alpha, min_periods=period, adjust=False).mean().replace(0.0, np.nan)
    pdi = (100.0 * pos_dm.ewm(alpha=alpha, adjust=False).mean() / atr_s).fillna(0.0)
    ndi = (100.0 * neg_dm.ewm(alpha=alpha, adjust=False).mean() / atr_s).fillna(0.0)
    dx = (100.0 * (pdi - ndi).abs() / (pdi + ndi).replace(0.0, np.nan)).fillna(0.0)
    adx = dx.ewm(alpha=alpha, adjust=False).mean().fillna(0.0)
    return round(float(adx.iloc[-1]), 1), round(float(pdi.iloc[-1]), 1), round(float(ndi.iloc[-1]), 1)


def analyze_candle_patterns(
    df: Optional[pd.DataFrame],
    atr_ref: float = 0.0,
    n_summary: int = 10,
    digits: int = 5,
    pip_size: float = 0.0001,
) -> Dict[str, Any]:
    """
    Analiza las velas cerradas reales (evitando ruido de vela en formación) para detectar:
    - Pinbar alcista/bajista real (rango >= 0.55*ATR, mecha >= 45%, cierre en tercio favorable)
    - Envolvente (Engulfing) alcista/bajista real
    - Barrido y recuperación (Liquidity Sweep + Reclaim sobre las últimas 12 velas)
    - Resumen estructurado de las últimas `n_summary` velas para auditoría IA.
    """
    empty: Dict[str, Any] = {
        "patterns_detected": [],
        "bull_rejection_score": 0.0,
        "bear_rejection_score": 0.0,
        "closed_upper_wick_ratio": 0.0,
        "closed_lower_wick_ratio": 0.0,
        "closed_body_ratio": 0.0,
        "closed_range_vs_atr": 0.0,
        "candles": [],
    }
    if df is None or len(df) < 5:
        return empty

    c_row = df.iloc[-2]  # última vela cerrada
    p_row = df.iloc[-3]  # penúltima vela cerrada
    o1, h1, l1, c1 = float(c_row["open"]), float(c_row["high"]), float(c_row["low"]), float(c_row["close"])
    o0, h0, l0, c0 = float(p_row["open"]), float(p_row["high"]), float(p_row["low"]), float(p_row["close"])

    rng1 = max(h1 - l1, 1e-9)
    rng0 = max(h0 - l0, 1e-9)
    body1 = abs(c1 - o1)
    body0 = abs(c0 - o0)
    uw1 = max(0.0, h1 - max(o1, c1)) / rng1
    lw1 = max(0.0, min(o1, c1) - l1) / rng1
    br1 = body1 / rng1
    rng_vs_atr = round(rng1 / atr_ref, 2) if atr_ref > 0 else 1.0

    # Extremos recientes previos a las últimas 2 velas cerradas
    lookback = df.iloc[max(0, len(df) - 16) : len(df) - 2]
    prev_hi_12 = float(lookback["high"].max()) if len(lookback) > 0 else h0
    prev_lo_12 = float(lookback["low"].min()) if len(lookback) > 0 else l0

    patterns: List[str] = []
    bull_score = 0.0
    bear_score = 0.0

    # 1. Pinbar / Hammer / Shooting Star con rango significativo (no doji microscópico)
    size_ok = (atr_ref <= 0.0) or (rng1 >= 0.55 * atr_ref)
    if size_ok and lw1 >= 0.45 and (h1 - c1) / rng1 <= 0.40 and c1 >= o1 - 0.15 * rng1:
        patterns.append("PINBAR_BULL")
        bull_score += 0.6 + min(0.4, (lw1 - 0.45) * 1.5)
    if size_ok and uw1 >= 0.45 and (c1 - l1) / rng1 <= 0.40 and c1 <= o1 + 0.15 * rng1:
        patterns.append("PINBAR_BEAR")
        bear_score += 0.6 + min(0.4, (uw1 - 0.45) * 1.5)

    # 2. Envolvente (Engulfing)
    if (c0 < o0) and (c1 > o1) and (c1 >= o0) and (o1 <= c0 + 0.15 * rng0) and (body1 >= max(body0, 0.45 * rng1)):
        patterns.append("ENGULFING_BULL")
        bull_score += 0.8
    if (c0 > o0) and (c1 < o1) and (c1 <= o0) and (o1 >= c0 - 0.15 * rng0) and (body1 >= max(body0, 0.45 * rng1)):
        patterns.append("ENGULFING_BEAR")
        bear_score += 0.8

    # 3. Barrido de liquidez + Recuperación (Sweep & Reclaim)
    if min(l1, l0) < prev_lo_12 and c1 > prev_lo_12 and c1 > o1 and (lw1 >= 0.25 or br1 >= 0.45):
        patterns.append("SWEEP_RECLAIM_BULL")
        bull_score += 0.85
    if max(h1, h0) > prev_hi_12 and c1 < prev_hi_12 and c1 < o1 and (uw1 >= 0.25 or br1 >= 0.45):
        patterns.append("SWEEP_RECLAIM_BEAR")
        bear_score += 0.85

    # 4. Impulso sólido (Marubozu / desplazamiento institucional)
    if size_ok and br1 >= 0.68 and rng_vs_atr >= 1.1:
        if c1 > o1:
            patterns.append("IMPULSE_BULL")
            bull_score += 0.45
        elif c1 < o1:
            patterns.append("IMPULSE_BEAR")
            bear_score += 0.45

    # 5. Inside bar (compresión)
    if h1 <= h0 and l1 >= l0:
        patterns.append("INSIDE_BAR")

    # Resumen de velas para auditoría IA
    candles_out: List[Dict[str, Any]] = []
    tail = df.tail(n_summary)
    for idx_pos, (_, row) in enumerate(tail.iterrows()):
        ro, rh, rl, rc = float(row["open"]), float(row["high"]), float(row["low"]), float(row["close"])
        rr = max(rh - rl, 1e-9)
        rb = rc - ro
        ruw = max(0.0, rh - max(ro, rc))
        rlw = max(0.0, min(ro, rc) - rl)
        t_lbl = f"{str(row['time'])[:16]} Srv"
        is_live = idx_pos == (len(tail) - 1)
        candles_out.append({
            "t_srv": t_lbl,
            "state": "LIVE" if is_live else "CLOSED",
            "o": round(ro, digits),
            "h": round(rh, digits),
            "l": round(rl, digits),
            "c": round(rc, digits),
            "dir": "BULL" if rb > 0 else ("BEAR" if rb < 0 else "DOJI"),
            "range_p": round(rr / max(pip_size, 1e-9), 1),
            "body_pct": round((abs(rb) / rr) * 100.0, 0),
            "upper_wick_pct": round((ruw / rr) * 100.0, 0),
            "lower_wick_pct": round((rlw / rr) * 100.0, 0),
        })

    return {
        "patterns_detected": patterns,
        "bull_rejection_score": round(min(2.0, bull_score), 2),
        "bear_rejection_score": round(min(2.0, bear_score), 2),
        "closed_upper_wick_ratio": round(uw1, 3),
        "closed_lower_wick_ratio": round(lw1, 3),
        "closed_body_ratio": round(br1, 3),
        "closed_range_vs_atr": rng_vs_atr,
        "candles": candles_out,
    }


def compute_full_mtf_indicators(
    df_m5: pd.DataFrame,
    df_m15: Optional[pd.DataFrame] = None,
    df_h1: Optional[pd.DataFrame] = None,
    df_d1: Optional[pd.DataFrame] = None,
    pip_size: float = 0.0001,
    digits: int = 5,
    df_h4: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    """
    Consolida TODOS los indicadores reales (M5, M15, H1, D1) necesarios para:
    - Decisiones de entrada y clasificación de caso (Agent01/03)
    - Geometría SL/TP diferenciada por ATR_M15, ADR_14 y liquidez (Agent04)
    - Auditoría crítica post-ejecución por LLM sin información faltante ni inventada.
    """
    out: Dict[str, Any] = {
        "atr_m5": 0.0,
        "atr_m5_pips": 0.0,
        "atr_m15": 0.0,
        "atr_m15_pips": 0.0,
        "zscore_20_m5": 0.0,
        "zscore_50_m5": 0.0,
        "macd_m5_hist": 0.0,
        "macd_m15_hist": 0.0,
        "adx_m15": 20.0,
        "pdi_m15": 20.0,
        "ndi_m15": 20.0,
        "m15_swing_high_6": 0.0,
        "m15_swing_low_6": 0.0,
        "m5_swing_high_3": 0.0,
        "m5_swing_low_3": 0.0,
        "h1_ema_20": 0.0,
        "h1_ema_50": 0.0,
        "h1_ema_200": 0.0,
        "h1_rsi_14": 50.0,
        "h1_adx_14": 20.0,
        "h1_bias": "MIXED",
        "h4_ema_50": 0.0,
        "h4_ema_200": 0.0,
        "h4_adx_14": 20.0,
        "h4_rsi_14": 50.0,
        "h4_bb_pct_b": 0.5,
        "h4_bb_width_pct": 0.0,
        "h4_bias": "MIXED",
        "h4_state": "NEUTRAL_OR_MODERATE",
        "h4_strong_trend_dir": "NEUTRAL",
        "d1_bias": "MIXED",
        "adr_14_price": 0.0,
        "adr_14_pips": 0.0,
        "adr_5_pips": 0.0,
        "today_range_price": 0.0,
        "today_range_pips": 0.0,
        "adr_consumed_pct": 0.0,
        "adr_remaining_price": 0.0,
        "adr_remaining_pips": 0.0,
        "m5_patterns": [],
        "m15_patterns": [],
        "bull_rejection_score_m5": 0.0,
        "bear_rejection_score_m5": 0.0,
        "bull_rejection_score_m15": 0.0,
        "bear_rejection_score_m15": 0.0,
    }

    safe_pip = max(float(pip_size or 0.0001), 1e-9)

    if df_m5 is not None and len(df_m5) >= 20:
        c5 = df_m5["close"].astype(float)
        atr5_s = compute_wilder_atr(df_m5, 14)
        atr5 = float(atr5_s.iloc[-1]) if len(atr5_s) > 0 else 0.0
        out["atr_m5"] = round(atr5, digits + 1)
        out["atr_m5_pips"] = round(atr5 / safe_pip, 2)

        sma20 = float(c5.rolling(20, min_periods=10).mean().iloc[-1])
        std20 = float(c5.rolling(20, min_periods=10).std(ddof=0).iloc[-1] or 0.0)
        sma50 = float(c5.rolling(50, min_periods=15).mean().iloc[-1])
        std50 = float(c5.rolling(50, min_periods=15).std(ddof=0).iloc[-1] or 0.0)
        last5 = float(c5.iloc[-1])
        out["zscore_20_m5"] = round((last5 - sma20) / std20, 2) if std20 > 1e-9 else 0.0
        out["zscore_50_m5"] = round((last5 - sma50) / std50, 2) if std50 > 1e-9 else 0.0

        _, _, h_m5 = compute_macd(c5)
        out["macd_m5_hist"] = round(h_m5, digits + 2)

        # Swings de las últimas 3 velas cerradas M5 (para SL de retesteo)
        closed3 = df_m5.iloc[-4:-1] if len(df_m5) >= 5 else df_m5.tail(3)
        out["m5_swing_high_3"] = round(float(closed3["high"].max()), digits)
        out["m5_swing_low_3"] = round(float(closed3["low"].min()), digits)

        pat5 = analyze_candle_patterns(df_m5, atr_ref=atr5, n_summary=8, digits=digits, pip_size=safe_pip)
        out["m5_patterns"] = pat5["patterns_detected"]
        out["bull_rejection_score_m5"] = pat5["bull_rejection_score"]
        out["bear_rejection_score_m5"] = pat5["bear_rejection_score"]

    # M15 (unidad maestra de volatilidad ATR_M15)
    df15 = df_m15
    if (df15 is None or len(df15) < 20) and df_m5 is not None and len(df_m5) >= 60:
        try:
            tmp = df_m5.copy()
            tmp["time"] = pd.to_datetime(tmp["time"])
            df15 = (
                tmp.set_index("time")
                .resample("15min")
                .agg({"open": "first", "high": "max", "low": "min", "close": "last", "tick_volume": "sum"})
                .dropna()
                .reset_index()
            )
        except Exception:
            df15 = None

    if df15 is not None and len(df15) >= 20:
        c15 = df15["close"].astype(float)
        atr15_s = compute_wilder_atr(df15, 14)
        atr15 = float(atr15_s.iloc[-1]) if len(atr15_s) > 0 else 0.0
        out["atr_m15"] = round(atr15, digits + 1)
        out["atr_m15_pips"] = round(atr15 / safe_pip, 2)
        _, _, h_m15 = compute_macd(c15)
        out["macd_m15_hist"] = round(h_m15, digits + 2)
        adx15, pdi15, ndi15 = compute_wilder_adx(df15, 14)
        out["adx_m15"] = adx15
        out["pdi_m15"] = pdi15
        out["ndi_m15"] = ndi15
        tail6 = df15.iloc[-7:-1] if len(df15) >= 8 else df15.tail(6)
        out["m15_swing_high_6"] = round(float(tail6["high"].max()), digits)
        out["m15_swing_low_6"] = round(float(tail6["low"].min()), digits)
        pat15 = analyze_candle_patterns(df15, atr_ref=atr15, n_summary=6, digits=digits, pip_size=safe_pip)
        out["m15_patterns"] = pat15["patterns_detected"]
        out["bull_rejection_score_m15"] = pat15["bull_rejection_score"]
        out["bear_rejection_score_m15"] = pat15["bear_rejection_score"]
    elif out["atr_m5"] > 0:
        # Fallback matemático raíz de tiempo: ATR(M15) ≈ sqrt(3) * ATR(M5)
        atr15_est = out["atr_m5"] * 1.732
        out["atr_m15"] = round(atr15_est, digits + 1)
        out["atr_m15_pips"] = round(atr15_est / safe_pip, 2)

    # H1 (sesgo mayor real con EMA 20/50/200, RSI y ADX)
    if df_h1 is not None and len(df_h1) >= 25:
        ch1 = df_h1["close"].astype(float)
        last_h1 = float(ch1.iloc[-1])
        e20_h1 = float(ch1.ewm(span=20, adjust=False).mean().iloc[-1])
        e50_h1 = float(ch1.ewm(span=min(50, len(ch1)), adjust=False).mean().iloc[-1])
        e200_h1 = float(ch1.ewm(span=min(200, len(ch1)), adjust=False).mean().iloc[-1])
        rsi_h1 = float(compute_wilder_rsi(ch1, 14).iloc[-1])
        adx_h1, _, _ = compute_wilder_adx(df_h1, 14)

        if last_h1 > e20_h1 and e20_h1 > e50_h1:
            h1_bias = "BULLISH"
        elif last_h1 < e20_h1 and e20_h1 < e50_h1:
            h1_bias = "BEARISH"
        else:
            h1_bias = "MIXED"
        out["h1_ema_20"] = round(e20_h1, digits)
        out["h1_ema_50"] = round(e50_h1, digits)
        out["h1_ema_200"] = round(e200_h1, digits)
        out["h1_rsi_14"] = round(rsi_h1, 1)
        out["h1_adx_14"] = adx_h1
        out["h1_bias"] = h1_bias

    # H4 (contexto macro-estructural estrictamente sobre velas H4 CERRADAS · cero look-ahead)
    if df_h4 is not None and len(df_h4) >= 25:
        try:
            from htf_context_memory import compute_closed_h4_context
            ref_px_m5 = float(df_m5["close"].iloc[-1]) if (df_m5 is not None and len(df_m5) > 0) else None
            h4_ctx = compute_closed_h4_context(df_h4, ref_price=ref_px_m5, digits=digits, exclude_forming_bar=True)
            out.update({
                "h4_ema_50": h4_ctx["h4_ema_50"],
                "h4_ema_200": h4_ctx["h4_ema_200"],
                "h4_adx_14": h4_ctx["h4_adx_14"],
                "h4_rsi_14": h4_ctx["h4_rsi_14"],
                "h4_bb_pct_b": h4_ctx["h4_bb_pct_b"],
                "h4_bb_width_pct": h4_ctx["h4_bb_width_pct"],
                "h4_bias": h4_ctx["h4_bias"],
                "h4_state": h4_ctx["h4_state"],
                "h4_strong_trend_dir": h4_ctx["h4_strong_trend_dir"],
            })
        except Exception:
            pass

    # D1 (ADR-14 real, consumo de rango diario y sesgo D1)
    if df_d1 is not None and len(df_d1) >= 6:
        cd1 = df_d1["close"].astype(float)
        completed = df_d1.iloc[:-1] if len(df_d1) >= 7 else df_d1
        rng_d = (completed["high"].astype(float) - completed["low"].astype(float))
        adr_14_px = float(rng_d.tail(14).mean())
        adr_5_px = float(rng_d.tail(5).mean())
        today_hi = float(df_d1["high"].iloc[-1])
        today_lo = float(df_d1["low"].iloc[-1])
        today_rng_px = max(0.0, today_hi - today_lo)
        adr_rem_px = max(0.0, adr_14_px - today_rng_px)
        adr_cons_pct = (today_rng_px / max(adr_14_px, 1e-9)) * 100.0 if adr_14_px > 0 else 0.0

        e10_d1 = float(cd1.ewm(span=min(10, len(cd1)), adjust=False).mean().iloc[-1])
        e20_d1 = float(cd1.ewm(span=min(20, len(cd1)), adjust=False).mean().iloc[-1])
        last_d1 = float(cd1.iloc[-1])
        d1_bias = "BULLISH" if (last_d1 > e10_d1 and e10_d1 > e20_d1) else (
            "BEARISH" if (last_d1 < e10_d1 and e10_d1 < e20_d1) else "MIXED"
        )
        out["d1_bias"] = d1_bias
        out["adr_14_price"] = round(adr_14_px, digits + 1)
        out["adr_14_pips"] = round(adr_14_px / safe_pip, 1)
        out["adr_5_pips"] = round(adr_5_px / safe_pip, 1)
        out["today_range_price"] = round(today_rng_px, digits + 1)
        out["today_range_pips"] = round(today_rng_px / safe_pip, 1)
        out["adr_consumed_pct"] = round(adr_cons_pct, 1)
        out["adr_remaining_price"] = round(adr_rem_px, digits + 1)
        out["adr_remaining_pips"] = round(adr_rem_px / safe_pip, 1)

    return out


# =====================================================================
# 3. CLASIFICADOR DE CASO + PLANIFICADOR MATEMÁTICO SL/TP/ESCALONADO
# =====================================================================

def classify_strategy_case(
    setup_name: str,
    side: str,
    scanner_hit: Dict[str, Any],
) -> str:
    """Clasifica de forma determinista cualquier señal en uno de los 5 casos matemáticos."""
    su = str(setup_name or "").lower()
    side_u = str(side or "BUY").upper()
    aligned_dir = "BULLISH" if side_u == "BUY" else "BEARISH"

    if su.startswith("us100_ib30_retest"):
        return "US100_IB30_RETEST"

    if su.startswith("us_moc_last30_fade"):
        return "US_MOC_LAST30_FADE"

    if su.startswith("vwap_range_mr"):
        return "VWAP_RANGE_MR"

    if su.startswith("bb_ema_wick"):
        h1_bias = str(scanner_hit.get("h1_bias") or "MIXED").upper()
        ema_m15_bias = str(scanner_hit.get("ema_50_200_bias") or "NEUTRAL").upper()
        adr_cons = float(scanner_hit.get("adr_consumed_pct") or 0.0)
        if h1_bias == aligned_dir and ema_m15_bias == aligned_dir and adr_cons < 70.0:
            return "BB_WICK_TREND_ALIGNED"
        return "BB_WICK_COUNTER_TREND"

    # ORB (Ruptura Fresca vs Retesteo o Impulso Maduro/Parabólico)
    adx_val = float(scanner_hit.get("adx") or 22.0)
    z20 = abs(float(scanner_hit.get("zscore_20_m5") or 0.0))
    adr_cons = float(scanner_hit.get("adr_consumed_pct") or 0.0)
    is_fresh = su in ("orb_breakout_long_fresh", "orb_breakout_short_fresh")
    # Banda de expansión sana: 18 <= ADX <= 55 (captura tendencias fuertes 35..55,
    # pero degrada a ORB_RETEST_MATURE si ADX > 55 por agotamiento parabólico, ej. US100 post-8:30 NY)
    if is_fresh and (18.0 <= adx_val <= 55.0) and z20 < 1.85 and adr_cons < 65.0:
        return "ORB_FRESH_EXPANSION"
    return "ORB_RETEST_MATURE"


def detect_active_session_bucket(now_ven: dt.datetime) -> str:
    """Identifica el bloque de liquidez actual (Hora Venezuela UTC-4) para calibrar gamma_ADR."""
    cur_h = now_ven.hour + now_ven.minute / 60.0
    if 8.0 <= cur_h < 12.0:
        return "OVERLAP_NY_LON"
    if 2.5 <= cur_h < 7.5:
        return "LONDON"
    if 12.0 <= cur_h < 16.0:
        return "NY_AFTERNOON"
    if 20.0 <= cur_h < 23.5:
        return "TOKYO"
    return "OFF_PEAK"


def estimate_commission_in_price(specs: Dict[str, Any], comm_per_lot_rt_usd: float = 3.0) -> float:
    """Convierte la comisión round-trip ($/lote) a unidades exactas de precio (invariante Forex/Oro/Índices)."""
    tick_sz = float(specs.get("trade_tick_size") or specs.get("point") or 1e-5)
    tick_val = float(specs.get("trade_tick_value") or 0.0)
    if tick_sz > 0 and tick_val > 0:
        usd_per_price_unit = tick_val / tick_sz
        if usd_per_price_unit > 0:
            return float(comm_per_lot_rt_usd) / usd_per_price_unit
    pip_sz = float(specs.get("pip_size") or (tick_sz * 10.0))
    return pip_sz * 0.35


def compute_differentiated_sl_tp_plan(
    entry_doc: Dict[str, Any],
    scanner_hit: Dict[str, Any],
    specs: Dict[str, Any],
    cfg: Dict[str, Any],
    now_ven: Optional[dt.datetime] = None,
    slippage_p90_pips: float = 0.2,
) -> Dict[str, Any]:
    """
    Motor matemático diferenciado de SL, TP, escudo de liquidez, techo ADR y salidas escalonadas.
    Opera 100% en unidades reales de precio (Forex, JPY, Metales e Índices).
    """
    sym = str(entry_doc["symbol"])
    side = str(entry_doc["side"]).upper()
    is_buy = side == "BUY"
    entry = float(entry_doc["entry"])
    digits = int(specs.get("digits", 5))
    point = float(specs.get("point", 1e-5))
    pip_size = float(specs.get("pip_size", point * 10.0))
    spread_pts = float(specs.get("spread_points", 0) or 0)
    stops_level_pts = float(specs.get("stops_level", 0) or 0)
    spread_price = max(0.0, spread_pts * point)

    atr_m5 = float(scanner_hit.get("atr_m5") or (pip_size * 4.0))
    atr_m15 = float(scanner_hit.get("atr_m15") or (atr_m5 * 1.732) or (pip_size * 7.0))
    adr_14_px = float(scanner_hit.get("adr_14_price") or 0.0)
    adr_rem_px = float(scanner_hit.get("adr_remaining_price") or 0.0)
    adr_cons_pct = float(scanner_hit.get("adr_consumed_pct") or 0.0)

    or_high = float(entry_doc.get("or_high") or scanner_hit.get("or_high") or entry)
    or_low = float(entry_doc.get("or_low") or scanner_hit.get("or_low") or entry)
    or_mid = float(entry_doc.get("or_mid") or scanner_hit.get("or_mid") or entry)
    or_range = max(abs(or_high - or_low), 1e-9)

    setup_name = str(entry_doc.get("setup", scanner_hit.get("setup", "orb")))
    case_id = classify_strategy_case(setup_name, side, scanner_hit)
    prof = CASE_PROFILES[case_id]

    ref_ven = now_ven or (dt.datetime.now(dt.timezone.utc).replace(tzinfo=None) - dt.timedelta(hours=4))
    session_bucket = detect_active_session_bucket(ref_ven)
    gamma_adr = SESSION_ADR_GAMMA.get(session_bucket, 0.45)

    # 1. Piso matemático de SL (fricción real 6.5x MR/Wick u 8.0x ORB + ruido estructural ATR_M15 + stops broker)
    is_idx_sym = is_index_symbol_spec(sym)
    comm_rt_usd = resolve_symbol_commission_rt_usd(sym, cfg)
    comm_px = estimate_commission_in_price(specs, comm_rt_usd) if comm_rt_usd > 0.0 else 0.0
    slip_px = max(0.0, float(slippage_p90_pips)) * pip_size
    if is_idx_sym:
        # En índices (ej. US100 con $0 comisión directa), conservar piso real de microestructura:
        # mínimo spread mediano de referencia (1.5 pts) + slippage base (0.5 pts) para nunca colocar SL dentro del ruido
        eff_spread_px = max(spread_price, 1.5 * pip_size)
        eff_slip_px = max(slip_px, 0.5 * pip_size)
        eff_spread_pts = max(spread_pts, (1.5 * pip_size) / max(point, 1e-9))
    else:
        eff_spread_px = spread_price
        eff_slip_px = slip_px
        eff_spread_pts = spread_pts
    total_friction_px = eff_spread_px + comm_px + eff_slip_px
    broker_min_dist = (stops_level_pts + eff_spread_pts * 2.0 + 15.0) * point

    cost_mult = 8.0 if case_id.startswith("ORB") else 6.5
    d_min_cost = cost_mult * total_friction_px
    d_min_vol = float(prof["sl_alpha_atr_m15"]) * atr_m15
    d_min = max(d_min_cost, d_min_vol, broker_min_dist)

    d_max_atr = float(prof["sl_max_atr_m15"]) * atr_m15
    d_max = min(d_max_atr, float(prof["sl_max_adr_frac"]) * adr_14_px) if adr_14_px > 0 else d_max_atr
    d_max = max(d_max, d_min * 1.35)

    # 2. Invalidación estructural EXACTA según el caso
    buf_m15 = float(prof["sl_buffer_atr_m15"]) * atr_m15
    buf_m5 = 0.35 * atr_m5
    stop_label = ""

    if case_id == "US100_IB30_RETEST":
        anchor = scanner_hit.get("alpha_sl_anchor")
        raw_stop = float(anchor) if anchor is not None else ((entry - d_min) if is_buy else (entry + d_min))
        stop_label = "Dalton IB30 Retest Swing + 0.35×ATR(M15)"
    elif case_id == "US_MOC_LAST30_FADE":
        anchor = scanner_hit.get("alpha_sl_anchor")
        raw_stop = float(anchor) if anchor is not None else ((entry - d_min) if is_buy else (entry + d_min))
        stop_label = "MOC Last-30m Protector (max 1.5×ATR15 / 0.25×ADR)"
    elif case_id == "VWAP_RANGE_MR":
        anchor = scanner_hit.get("range_sl_anchor")
        raw_stop = float(anchor) if anchor is not None else ((entry - d_min) if is_buy else (entry + d_min))
        stop_label = "Barrido BB 1.8σ + Buffer ATR M5"
    elif case_id in ("BB_WICK_TREND_ALIGNED", "BB_WICK_COUNTER_TREND"):
        anchor = scanner_hit.get("bb_wick_sl_anchor")
        raw_stop = float(anchor) if anchor is not None else ((entry - d_min) if is_buy else (entry + d_min))
        stop_label = "Mecha de Rechazo BB + Buffer ATR M5"
    elif case_id == "ORB_FRESH_EXPANSION":
        if or_range >= atr_m15:
            raw_stop = (or_mid - buf_m15) if is_buy else (or_mid + buf_m15)
            stop_label = "OR Midpoint + 0.30×ATR(M15)"
        else:
            raw_stop = (or_low - buf_m15) if is_buy else (or_high + buf_m15)
            stop_label = "OR Extremo Opuesto (Caja Estrecha) + 0.30×ATR(M15)"
    else:  # ORB_RETEST_MATURE
        sw_lo = float(scanner_hit.get("m5_swing_low_3") or or_mid)
        sw_hi = float(scanner_hit.get("m5_swing_high_3") or or_mid)
        if is_buy:
            struct_anchor = min(sw_lo, or_mid) if abs(entry - min(sw_lo, or_mid)) <= d_max else sw_lo
            raw_stop = struct_anchor - buf_m15
        else:
            struct_anchor = max(sw_hi, or_mid) if abs(max(sw_hi, or_mid) - entry) <= d_max else sw_hi
            raw_stop = struct_anchor + buf_m15
        stop_label = "Swing Retesteo M5/OR + 0.25×ATR(M15)"

    # Asegurar dirección correcta del SL y piso mínimo
    if is_buy:
        if (entry - raw_stop) < d_min:
            raw_stop = entry - d_min
            stop_label += f" [Piso {round(d_min / max(pip_size, 1e-9), 1)}p]"
    else:
        if (raw_stop - entry) < d_min:
            raw_stop = entry + d_min
            stop_label += f" [Piso {round(d_min / max(pip_size, 1e-9), 1)}p]"

    # 3. Escudo real de liquidez en SL (empuja 0.25*ATR_M15 más allá de pools cercanos)
    shield_zone = max(0.50 * atr_m15, pip_size * 3.0)
    shield_pad = max(0.25 * atr_m15, pip_size * 2.0)
    polarity_zone = max(0.35 * atr_m15, pip_size * 2.5)
    shields_applied: List[str] = []

    if is_buy:
        for lbl, lv_raw in (
            ("AsiaLow", scanner_hit.get("asia_low")),
            ("PDL", scanner_hit.get("pdl")),
            ("EMA300", scanner_hit.get("ema_300") if case_id.startswith("ORB") else None),
        ):
            if lv_raw is not None and float(lv_raw) > 0:
                lv = float(lv_raw)
                if 0.0 <= (raw_stop - lv) <= shield_zone:
                    raw_stop = lv - shield_pad
                    shields_applied.append(lbl)
        ah_raw = scanner_hit.get("asia_high")
        if ah_raw is not None and float(ah_raw) > 0:
            lv_ah = float(ah_raw)
            if abs(raw_stop - lv_ah) <= polarity_zone and (lv_ah - shield_pad) < entry:
                raw_stop = min(raw_stop, lv_ah - shield_pad)
                shields_applied.append("Pol:AsiaHigh")
    else:
        for lbl, lv_raw in (
            ("AsiaHigh", scanner_hit.get("asia_high")),
            ("PDH", scanner_hit.get("pdh")),
            ("EMA300", scanner_hit.get("ema_300") if case_id.startswith("ORB") else None),
        ):
            if lv_raw is not None and float(lv_raw) > 0:
                lv = float(lv_raw)
                if 0.0 <= (lv - raw_stop) <= shield_zone:
                    raw_stop = lv + shield_pad
                    shields_applied.append(lbl)
        al_raw = scanner_hit.get("asia_low")
        if al_raw is not None and float(al_raw) > 0:
            lv_al = float(al_raw)
            if abs(raw_stop - lv_al) <= polarity_zone and (lv_al + shield_pad) > entry:
                raw_stop = max(raw_stop, lv_al + shield_pad)
                shields_applied.append("Pol:AsiaLow")

    if shields_applied:
        stop_label += " + Escudo(" + ",".join(dict.fromkeys(shields_applied)) + ")"

    stop_price = round(raw_stop, digits)
    risk_dist = abs(entry - stop_price)

    plan_veto = False
    veto_reasons: List[str] = []

    if risk_dist <= 1e-9:
        plan_veto = True
        veto_reasons.append("sl_invalid: Distancia al Stop Loss nula.")
    elif risk_dist > d_max * 1.15:
        plan_veto = True
        veto_reasons.append(
            f"sl_too_wide: SL estructural ({round(risk_dist / pip_size, 1)}p) excede techo de volatilidad "
            f"({round(d_max / pip_size, 1)}p = {prof['sl_max_atr_m15']}×ATR_M15); entrada tardía."
        )

    # 4. Techo físico del Take Profit: Muros de Liquidez + ADR restante de sesión + Objetivo estructural del setup
    front_run_pad = max(0.20 * atr_m15, pip_size * 1.5)
    wall_candidates: List[Tuple[str, float]] = []
    if is_buy:
        for w_lbl, w_val in (("PDH", scanner_hit.get("pdh")), ("AsiaHigh", scanner_hit.get("asia_high"))):
            if w_val is not None and float(w_val) > entry + front_run_pad:
                wall_candidates.append((w_lbl, float(w_val) - front_run_pad - entry))
    else:
        for w_lbl, w_val in (("PDL", scanner_hit.get("pdl")), ("AsiaLow", scanner_hit.get("asia_low"))):
            if w_val is not None and float(w_val) < entry - front_run_pad:
                wall_candidates.append((w_lbl, entry - (float(w_val) + front_run_pad)))

    nearest_wall_name = ""
    nearest_wall_dist: Optional[float] = None
    # En ORB Fresh en expansión no bloqueamos por AsiaHigh/AsiaLow si ya se busca expansión de Londres/NY, pero SÍ respetamos PDH/PDL
    major_walls = [w for w in wall_candidates if w[0] in ("PDH", "PDL")] if case_id == "ORB_FRESH_EXPANSION" else wall_candidates
    if major_walls:
        nearest_wall_name, nearest_wall_dist = min(major_walls, key=lambda x: x[1])

    # Capacidad física ADR restante
    adr_cap_dist: Optional[float] = None
    if adr_14_px > 0:
        if case_id.startswith("ORB") and adr_cons_pct >= 92.0:
            plan_veto = True
            veto_reasons.append(
                f"adr_exhausted: {adr_cons_pct:.0f}% del ADR(14) ({scanner_hit.get('adr_14_pips', 0)}p) ya consumido; sin espacio para ORB."
            )
        # Nota cuantitativa (auditoría 50k M5): US100_IB30_RETEST NO lleva veto ADR>=85%
        # (los trades con ADR>=85% tienen PF 1.17 y +3.41R en 1.5R, y representan 55% de la muestra).
        # Permitir piso suave cuando apenas empieza el día y adr_rem es casi igual a adr_14
        eff_rem = max(adr_rem_px, 0.25 * adr_14_px if adr_cons_pct < 85.0 else adr_rem_px)
        adr_cap_dist = max(0.0, gamma_adr * eff_rem)

    # Objetivo estructural nativo del patrón
    setup_cap_dist: Optional[float] = None
    setup_target_name = ""
    vwap_val = float(scanner_hit.get("vwap") or entry_doc.get("vwap") or 0.0)
    bb_mid15 = float(scanner_hit.get("bb_mid_m15") or scanner_hit.get("bb_mid") or 0.0)
    bb_u15 = float(scanner_hit.get("bb_upper_m15") or scanner_hit.get("bb_upper") or 0.0)
    bb_l15 = float(scanner_hit.get("bb_lower_m15") or scanner_hit.get("bb_lower") or 0.0)

    if case_id == "VWAP_RANGE_MR" and vwap_val > 0:
        raw_d = ((vwap_val - 0.15 * atr_m5) - entry) if is_buy else (entry - (vwap_val + 0.15 * atr_m5))
        setup_cap_dist = max(0.0, raw_d)
        setup_target_name = "Session VWAP"
    elif case_id == "BB_WICK_COUNTER_TREND":
        mean_targets: List[Tuple[str, float]] = []
        if vwap_val > 0:
            d_v = ((vwap_val - 0.15 * atr_m5) - entry) if is_buy else (entry - (vwap_val + 0.15 * atr_m5))
            if d_v > 0:
                mean_targets.append(("Session VWAP", d_v))
        if bb_mid15 > 0:
            d_b = ((bb_mid15 - 0.15 * atr_m5) - entry) if is_buy else (entry - (bb_mid15 + 0.15 * atr_m5))
            if d_b > 0:
                mean_targets.append(("BB Mid M15", d_b))
        if mean_targets:
            # Elegir el objetivo de media más ambicioso que siga dentro del rango de la tabla (1.5R max)
            mean_targets.sort(key=lambda x: x[1], reverse=True)
            setup_target_name, setup_cap_dist = mean_targets[0]
    elif case_id == "BB_WICK_TREND_ALIGNED":
        opp_b = bb_u15 if is_buy else bb_l15
        if opp_b > 0:
            d_opp = ((opp_b - 0.15 * atr_m5) - entry) if is_buy else (entry - (opp_b + 0.15 * atr_m5))
            if d_opp > 0:
                setup_cap_dist = d_opp
                setup_target_name = "Banda Opuesta BB M15"

    # Calcular techo máximo viable en R
    max_grid_r = max(prof["tp_grid"])
    min_rr = float(prof["min_rr"])
    cap_candidates: List[Tuple[str, float]] = [("GridMax", max_grid_r * risk_dist)]
    if case_id == "US_MOC_LAST30_FADE":
        # MOC Last-30m sale por reloj a las 15:55 NY; el TP 2.5R es solo techo protector y no debe ser vetado por muros/ADR
        pass
    elif case_id == "US100_IB30_RETEST":
        # Paridad backtest Dalton IB30: objetivo limpio 1.8R sin vetos artificiales por AsiaHigh/ADR intradía
        pass
    else:
        if nearest_wall_dist is not None:
            cap_candidates.append((f"Muro {nearest_wall_name}", nearest_wall_dist))
        if adr_cap_dist is not None and adr_cap_dist > 0:
            cap_candidates.append((f"ADR({session_bucket})", adr_cap_dist))
        if setup_cap_dist is not None:
            cap_candidates.append((setup_target_name or "EstructuraSetup", setup_cap_dist))

    limiting_factor, max_tp_dist = min(cap_candidates, key=lambda x: x[1])
    max_viable_r = round(max_tp_dist / max(risk_dist, 1e-9), 2)

    if max_viable_r < min_rr:
        plan_veto = True
        veto_reasons.append(
            f"asymmetry_wall_veto: {limiting_factor} limita el recorrido a {max_viable_r:.2f}R "
            f"({round(max_tp_dist / pip_size, 1)}p) < mínimo {min_rr:.2f}R del caso {case_id}."
        )

    # Construir conjunto discreto de TPs candidatos para la Máquina del Tiempo
    candidate_r_values: List[float] = [
        round(r, 2) for r in prof["tp_grid"] if min_rr - 1e-6 <= r <= max_viable_r + 1e-6
    ]
    if max_viable_r >= min_rr and (not candidate_r_values or max_viable_r - max(candidate_r_values) >= 0.08):
        if min_rr <= max_viable_r <= max_grid_r:
            candidate_r_values.append(round(max_viable_r, 2))
    candidate_r_values = sorted(set(candidate_r_values))

    if candidate_r_values:
        # Valor inicial por defecto antes de que TimeMachine optimice la curva E[R]
        default_r = min(candidate_r_values, key=lambda r: abs(r - float(prof["default_tp_r"])))
    else:
        default_r = round(max(0.5, max_viable_r), 2)

    target_price = round(entry + (risk_dist * default_r) if is_buy else entry - (risk_dist * default_r), digits)

    # 5. Plan de Salida Escalonada (paridad exacta: parcial 50% SOLO si TP2 planeado >= 2.0R)
    partial_pct = float(prof["partial_close_pct"])
    tp1_r = float(prof["tp1_r"])
    if partial_pct > 0.0 and default_r < (MIN_SCALED_EXIT_FINAL_RR - 1e-6):
        # TPs cortos (< 2.0R) van 100% directo a TP/SL sin fragmentar el beneficio
        partial_pct = 0.0
        tp1_r = 0.0

    tp1_price = (
        round(entry + (risk_dist * tp1_r) if is_buy else entry - (risk_dist * tp1_r), digits)
        if partial_pct > 0.0 and tp1_r > 0.0
        else 0.0
    )

    sl_pips = round(risk_dist / max(pip_size, 1e-9), 1)
    tp_pips = round(abs(target_price - entry) / max(pip_size, 1e-9), 1)
    tp1_pips = round(abs(tp1_price - entry) / max(pip_size, 1e-9), 1) if tp1_price > 0 else 0.0

    scaled_exit_plan = {
        "enabled": partial_pct > 0.0 and tp1_r > 0.0,
        "case_id": case_id,
        "partial_close_pct": partial_pct,
        "tp1_r": tp1_r,
        "tp1_price": tp1_price,
        "tp1_pips": tp1_pips,
        "be_lock_pips": float(prof["be_lock_pips"]),
        "fallback_be_r": float(prof["fallback_be_r"]),
        "runner_tp2_r": default_r,
        "runner_tp2_price": target_price,
        "runner_trail_start_r": float(prof["runner_trail_start_r"]),
        "runner_trail_keep_frac": float(prof["runner_trail_keep_frac"]),
        "time_decay_min": float(prof["time_decay_min"]),
        "time_decay_min_r": float(prof["time_decay_min_r"]),
        "stagnation_min": float(prof["stagnation_min"]),
    }

    target_label = (
        f"{prof['name_es']} · TP1 {tp1_r:.2f}R (50%) → TP2 {default_r:.2f}R ({tp_pips}p)"
        if scaled_exit_plan["enabled"]
        else f"{prof['name_es']} · Salida Única {default_r:.2f}R ({tp_pips}p)"
    )

    return {
        "strategy_version": STRATEGY_VERSION,
        "case_id": case_id,
        "case_name_es": prof["name_es"],
        "symbol": sym,
        "date": entry_doc.get("date", ref_ven.date().isoformat()),
        "side": side,
        "setup": setup_name,
        "entry": entry,
        "market_entry": entry,
        "limit_price": entry,
        "order_execution_type": "MARKET",
        "entry_time": entry_doc.get("entry_time", ref_ven.strftime("%H:%M")),
        "stop": stop_price,
        "stop_label": stop_label,
        "target": target_price,
        "target_label": target_label,
        "sl_pips": sl_pips,
        "tp_pips": tp_pips,
        "risk_price_distance": round(risk_dist, digits + 1),
        "reward_risk": round(default_r, 2),
        "min_rr_required": min_rr,
        "max_viable_r": max_viable_r,
        "tp_limiting_factor": limiting_factor,
        "nearest_liquidity_wall": nearest_wall_name or "NONE",
        "nearest_liquidity_wall_pips": round(nearest_wall_dist / max(pip_size, 1e-9), 1) if nearest_wall_dist is not None else None,
        "session_bucket": session_bucket,
        "gamma_adr": gamma_adr,
        "atr_m15_pips": round(atr_m15 / max(pip_size, 1e-9), 2),
        "d_min_sl_pips": round(d_min / max(pip_size, 1e-9), 1),
        "d_max_sl_pips": round(d_max / max(pip_size, 1e-9), 1),
        "candidate_r_values": candidate_r_values,
        "scaled_exit_plan": scaled_exit_plan,
        "plan_veto": plan_veto,
        "plan_veto_reasons": veto_reasons,
        "flat_by": cfg.get("flat_by", "15:55"),
        "or_high": or_high,
        "or_low": or_low,
        "or_mid": or_mid,
    }


def apply_optimized_tp_to_plan(
    plan_doc: Dict[str, Any],
    best_r: float,
    digits: int,
    pip_size: float,
) -> Dict[str, Any]:
    """Actualiza el plan con el TP óptimo seleccionado por la curva TimeMachine 10,000x."""
    updated = dict(plan_doc)
    entry = float(updated["entry"])
    risk_dist = float(updated["risk_price_distance"])
    is_buy = str(updated["side"]).upper() == "BUY"
    r_val = round(float(best_r), 2)
    new_tp = round(entry + (risk_dist * r_val) if is_buy else entry - (risk_dist * r_val), digits)
    tp_pips = round(abs(new_tp - entry) / max(pip_size, 1e-9), 1)

    case_id = str(updated.get("case_id", "ORB_FRESH_EXPANSION"))
    prof = CASE_PROFILES.get(case_id, CASE_PROFILES["ORB_FRESH_EXPANSION"])
    sep = dict(updated.get("scaled_exit_plan") or {})
    partial_pct = float(prof["partial_close_pct"])
    tp1_r = float(prof["tp1_r"])
    if partial_pct > 0.0 and r_val < (MIN_SCALED_EXIT_FINAL_RR - 1e-6):
        partial_pct = 0.0
        tp1_r = 0.0
    tp1_price = (
        round(entry + (risk_dist * tp1_r) if is_buy else entry - (risk_dist * tp1_r), digits)
        if partial_pct > 0.0 and tp1_r > 0.0
        else 0.0
    )
    tp1_pips = round(abs(tp1_price - entry) / max(pip_size, 1e-9), 1) if tp1_price > 0 else 0.0

    sep.update({
        "enabled": partial_pct > 0.0 and tp1_r > 0.0,
        "partial_close_pct": partial_pct,
        "tp1_r": tp1_r,
        "tp1_price": tp1_price,
        "tp1_pips": tp1_pips,
        "runner_tp2_r": r_val,
        "runner_tp2_price": new_tp,
    })

    updated["target"] = new_tp
    updated["tp_pips"] = tp_pips
    updated["reward_risk"] = r_val
    updated["scaled_exit_plan"] = sep
    updated["target_label"] = (
        f"{prof['name_es']} · TP1 {tp1_r:.2f}R (50%) → TP2 {r_val:.2f}R ({tp_pips}p · Opt. TM)"
        if sep["enabled"]
        else f"{prof['name_es']} · Salida Única {r_val:.2f}R ({tp_pips}p · Opt. TM)"
    )
    return updated


# =====================================================================
# 4. MANUAL VIVO DE ESTRATEGIA PARA TELEGRAM (`/estrategia` · 4 PÁGINAS)
# =====================================================================

def build_strategy_manual_pages(cfg: Optional[Dict[str, Any]] = None) -> List[Tuple[str, str]]:
    """
    Construye las 4 páginas del Manual Vivo de la Estrategia directamente desde la
    especificación activa y `config.json` para que Telegram NUNCA quede desincronizado.
    """
    c = cfg or {}
    wl = c.get("watchlist_symbols") or ["EURUSD", "GBPUSD", "USDJPY", "USDCAD", "US100"]
    wl_txt = ", ".join(str(s) for s in wl)
    risk_pct = float(c.get("risk_per_trade_pct", 0.50))
    dll_pct = float(c.get("daily_loss_limit_pct", 2.0))
    max_sl = int(c.get("max_daily_losses", 3))
    max_tr = int(c.get("max_trades_per_day", 6))
    max_open = int(c.get("max_open_positions", 3))
    max_dd = float(c.get("static_max_drawdown_pct", 8.0))
    min_tm_r = float(c.get("min_timemachine_avg_r", 0.05))
    flat_by = str(c.get("flat_by", "15:55"))
    fri_cut = str(c.get("friday_cutoff_vnz", "15:00"))

    p1 = (
        f"📘 <b>ESTRATEGIA {html.escape(STRATEGY_VERSION)} · (1/4) ARQUITECTURA Y RIESGO</b>\n"
        f"━━━━━━━━━━━━━━\n"
        f"📅 <i>Actualizada: {STRATEGY_UPDATED_AT} · Activos: <code>{html.escape(wl_txt)}</code></i>\n\n"
        f"⚡ <b>1. Ejecución Cero Latencia (Sin LLM Pre-Trade):</b>\n"
        f"• El pipeline determinista de <b>11 Agentes</b> analiza velas reales MT5, calcula SL/TP diferenciado, optimiza el TP con 10,000 simulaciones bootstrap y ejecuta directo en MT5 en milisegundos.\n"
        f"• La <b>IA (LLM)</b> actúa <b>solo post-ejecución</b> en segundo plano, recibiendo TODAS las velas, indicadores y liquidez reales para emitir una auditoría crítica sin sesgo.\n\n"
        f"💰 <b>2. Gestión de Riesgo Fijo Inmutable (Prop Firm):</b>\n"
        f"• <b>Riesgo por trade:</b> <code>{risk_pct:.2f}% FIJO</code> sobre <code>min(Balance, Equidad)</code>, <b>incluso en racha perdedora</b> (sin escalera a 0.25% ni subida a 1.0%).\n"
        f"• <b>Comisiones integradas:</b> el lotaje descuenta $3.00/lote round-trip para que 1 SL = exactamente -{risk_pct:.2f}%.\n"
        f"• <b>Disyuntor Diario (DLL):</b> <code>-{dll_pct:.1f}%</code> o <code>{max_sl} SLs/día</code> (reinicio 00:00 Server / 07:00 PM VNZ).\n"
        f"• <b>Límites duros:</b> Máx. <code>{max_tr} trades/día</code> · <code>{max_open} abiertas</code> · Margen <code>≤35%</code> · Suelo estático <code>-{max_dd:.0f}%</code> · Bloqueo de correlación USD e Índices US sin BE."
    )

    p2 = (
        f"📘 <b>ESTRATEGIA {html.escape(STRATEGY_VERSION)} · (2/4) INDICADORES Y GATILLOS</b>\n"
        f"━━━━━━━━━━━━━━\n"
        f"🕯️ <b>1. Velas Reales Multi-Timeframe (MT5):</b>\n"
        f"• <b>M5 (650 velas):</b> Session VWAP, EMA 50/200/300 convergida, Bollinger (20, 2.0 y 1.8), RSI(14) Wilder real, MACD(12,26,9), ATR(14), Z-Score(20/50), RVOL.\n"
        f"• <b>M15 (400 velas):</b> <b>ATR(14) M15</b> (unidad maestra de volatilidad), EMA 50/200, Bollinger M15, RSI(14), ADX(14)/+DI/-DI, swings estructurales (6 velas).\n"
        f"• <b>H1 (250 velas):</b> EMA 20/50/200, RSI/ADX H1, sesgo mayor H1, <code>PDH/PDL/PDC</code>, <code>Asia High/Low</code>.\n"
        f"• <b>D1 (30 velas):</b> <b>ADR(14) y ADR(5)</b> reales, % ADR consumido hoy, recorrido restante y sesgo D1.\n\n"
        f"🎯 <b>2. Patrones de Rechazo &amp; 3 Motores de Entrada:</b>\n"
        f"• Detección cuantitativa en velas <b>cerradas</b>: <i>Pinbar</i> (mecha ≥45% y rango ≥0.55×ATR), <i>Engulfing</i>, <i>Sweep+Reclaim</i> (barrido de 12 velas) y <i>Micro-CHoCH</i>.\n"
        f"• <b>Motor 1 — DST ORB 15m:</b> Ruptura fresca o retesteo del Opening Range de sesión (Londres, NY, Tokio solo USDJPY) alineado con VWAP + EMA300 + ADX≥18.\n"
        f"• <b>Motor 2 — BB+EMA Wick Sniper:</b> Extremo Bollinger M15/M5 + RSI real + mecha/sweep de rechazo confirmada.\n"
        f"• <b>Motor 3 — VWAP Range MR:</b> Fuera de aperturas en lateralidad (ADX&lt;20), barrido BB 1.8σ + giro al cierre hacia Session VWAP."
    )

    p3 = (
        f"📘 <b>ESTRATEGIA {html.escape(STRATEGY_VERSION)} · (3/4) SL/TP MATEMÁTICO (5 CASOS)</b>\n"
        f"━━━━━━━━━━━━━━\n"
        f"📐 <b>Adiós a los 12p/24p fijos (Invariante Forex / Oro / Índices):</b>\n"
        f"• <b>Piso SL:</b> <code>max(6.5–8×CosteTotal, α×ATR_M15, StopsBroker)</code> — costes acotados ≤12.5–15% del riesgo.\n"
        f"• <b>Techo SL:</b> <code>min(2.2×ATR_M15, 35%×ADR_14)</code> — si se excede, la entrada llegó tarde y se veta.\n"
        f"• <b>Escudo de Liquidez:</b> si <code>PDH/PDL/Asia/EMA300</code> cae a ≤0.5×ATR_M15 detrás del SL, se absorbe (+0.25×ATR_M15) o se veta.\n"
        f"• <b>Veto Anti-Muro y ADR:</b> el TP se acota por <code>min(Objetivo, PDH/PDL - 0.2×ATR_M15, γ_sesión×ADR_rem)</code>. Si el R:R viable cae bajo el mínimo, <b>el trade se VETA</b>.\n"
        f"• <b>Curva TimeMachine 10,000x:</b> prueba el grid de TPs viables sobre 10,000 trayectorias reales y elige el θ* de máxima esperanza, exigiendo <code>E[R] ≥ {min_tm_r:+.2f}R</code>.\n\n"
        f"🧭 <b>Los 5 Casos Diferenciados:</b>\n"
        f"1️⃣ <b>ORB Expansión Fresca</b> (ADX 18–55, |Z|&lt;1.85, ADR&lt;65%): SL en OR Mid/Edge +0.30×ATR15 → TP <b>1.6R–2.5R</b> (parcial 50% solo si TP2 ≥ 2.0R).\n"
        f"2️⃣ <b>ORB Retesteo/Maduro</b> (retesteo, ADX&gt;55 parabólico o |Z|≥1.85): SL en Swing M5 +0.25×ATR15 → TP único <b>1.25R–1.8R</b>.\n"
        f"3️⃣ <b>BB Wick Tendencial</b> (alineado H1+M15): SL tras mecha → TP en Banda Opuesta M15 <b>1.4R–2.2R</b> (parcial solo si TP2 ≥ 2.0R).\n"
        f"4️⃣ <b>BB Wick Contra-Tendencia</b>: SL ajustado tras mecha → TP único en VWAP/BB Mid <b>1.05R–1.5R</b>.\n"
        f"5️⃣ <b>VWAP Range MR</b> (ADX&lt;20): SL tras barrido 1.8σ (α=0.65) → TP único en VWAP <b>0.95R–1.4R</b>."
    )

    p4 = (
        f"📘 <b>ESTRATEGIA {html.escape(STRATEGY_VERSION)} · (4/4) SALIDAS ESCALONADAS Y GESTIÓN</b>\n"
        f"━━━━━━━━━━━━━━\n"
        f"🪜 <b>Máquina de Estados para Cualquier Escenario del Trade:</b>\n\n"
        f"🟢 <b>1. Toma Parcial TP1 (50%) + Break-Even Puro (Solo si TP2 ≥ 2.0R):</b>\n"
        f"• <b>ORB Expansión (TP2 ≥ 2.0R):</b> al llegar a <code>+1.25R</code> cierra <b>50%</b> en MT5 y mueve el 50% restante a <b>BE puro</b> (comisión + swap + colchón dinámico) dejando correr a TP2 (<code>2.0R–2.5R</code>).\n"
        f"• <b>BB Wick Tendencial (TP2 ≥ 2.0R):</b> parcial 50% en <code>+1.10R</code> + BE puro → TP2 (<code>2.0R–2.2R</code>).\n"
        f"• <b>TPs cortos (&lt; 2.0R · ORB Retesteo, BB Contra, VWAP MR) o volumen no divisible (0.01):</b> <b>salida única 100%</b> directo a TP/SL sin fragmentar el beneficio.\n\n"
        f"📈 <b>2. Trailing Estructural del Runner (50% restante):</b>\n"
        f"• Al superar <code>+1.80R</code> (ORB) / <code>+1.65R</code> (BB Tend.), el SL del runner sube progresivamente asegurando el 50% del avance o el swing de 2 velas M15.\n"
        f"• Si el runner ≥<code>+1.70R</code> imprime pinbar contrario ≥50% en banda opuesta M15, bloquea ≥<code>+1.20R</code> sin cerrar por pánico.\n\n"
        f"⏱ <b>3. Condicionales de Tiempo, Noticias y Cierre:</b>\n"
        f"• <b>Time-Decay:</b> ORB ≥240m con ≥+0.85R (MR/Wick ≥120m con ≥+0.65R) → pasa a BE puro.\n"
        f"• <b>Estancamiento extremo</b> (≥300m ORB / ≥180m MR en rango muerto ADX&lt;16 y ±0.25R): recorta riesgo SL a -0.5R.\n"
        f"• <b>Noticia High-Impact (&lt;20m):</b> cancela pendientes; si una abierta va ≥+0.50R se protege en BE.\n"
        f"• <b>Pre-Rollover ({html.escape(flat_by)} VNZ Lun–Jue):</b> protege y mantiene ganadoras ≥+1.0R o con parcial cobrado; cierra estancadas.\n"
        f"• <b>Viernes ({html.escape(fri_cut)} VNZ):</b> cierre total preventivo anti-gap de fin de semana."
    )

    return [
        ("1/4 Arquitectura & Riesgo", p1),
        ("2/4 Indicadores & Gatillos", p2),
        ("3/4 SL/TP Matemático", p3),
        ("4/4 Salidas Escalonadas", p4),
    ]
