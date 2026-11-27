"""
FASE 3: Arquitectura del Comité Multi-Agente para un Trader de Alta Rentabilidad (agents.py)
Integra la filosofía de `virattt/ai-hedge-fund` (agentes cuantitativos/institucionales) y
`TauricResearch/TradingAgents` (debate dialéctico Bull vs. Bear y Risk Management con poder de veto)
conectado en tiempo real a MetaTrader 5.

Todos los 7 agentes devuelven su salida validada en JSON mediante modelos Pydantic con:
- signal: "BULLISH" | "BEARISH" | "NEUTRAL"
- confidence: float (0 - 100%)
- key_levels: Dict[str, float]
- reasoning: str
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from typing import Any, Callable, Dict, List, Literal, Optional, Tuple

import numpy as np
import pandas as pd
from pydantic import BaseModel, Field
from scipy import stats

from llm_manager import LLMManager, get_llm_manager
from mt5_execution_engine import MT5ExecutionEngine

try:
    from economic_calendar import get_dst_session_profile, get_economic_calendar
except Exception:
    get_economic_calendar = None
    get_dst_session_profile = None

SignalType = Literal["BULLISH", "BEARISH", "NEUTRAL"]
ActionType = Literal["BUY", "SELL", "WAIT"]


# =====================================================================
# ESQUEMAS PYDANTIC ESTRUCTURADOS (JSON OBLIGATORIO)
# =====================================================================

class KeyLevels(BaseModel):
    support_1: float = Field(..., description="Nivel de soporte inmediato o Order Block alcista")
    support_2: float = Field(..., description="Nivel de soporte estructural secundario / liquidez SSL")
    resistance_1: float = Field(..., description="Nivel de resistencia inmediata o Order Block bajista")
    resistance_2: float = Field(..., description="Nivel de resistencia estructural secundaria / liquidez BSL")
    equilibrium: float = Field(..., description="Precio de equilibrio / VWAP / EMA50 o 50% fib")


class AgentSignalOutput(BaseModel):
    agent_id: str = Field(..., description="Identificador interno del agente")
    agent_name: str = Field(..., description="Nombre descriptivo del agente")
    symbol: str = Field(..., description="Símbolo analizado en MT5")
    signal: SignalType = Field(..., description="Señal direccional: BULLISH, BEARISH o NEUTRAL")
    confidence: float = Field(..., ge=0.0, le=100.0, description="Nivel de confianza de 0 a 100%")
    key_levels: KeyLevels = Field(..., description="Niveles clave de precio calculados")
    reasoning: str = Field(..., description="Tesis cuantitativa e institucional detallada")
    metrics: Dict[str, Any] = Field(default_factory=dict, description="Métricas técnicas/cuantitativas de respaldo")


class DialecticalDebateOutput(BaseModel):
    agent_id: str = Field(default="agent_5_debate")
    agent_name: str = Field(default="Agente 5 - Investigador de Debate Dialéctico (Bull vs. Bear)")
    symbol: str
    signal: SignalType = Field(..., description="Señal resultante tras el contrainterrogatorio")
    confidence: float = Field(..., ge=0.0, le=100.0)
    key_levels: KeyLevels
    bull_case: str = Field(..., description="El argumento alcista más sólido extraído del comité")
    bear_case: str = Field(..., description="El argumento bajista o riesgo de trampa más peligroso")
    fakeout_trap_warning: str = Field(..., description="Diagnóstico específico de riesgo de falso rompimiento (fakeout)")
    reasoning: str = Field(..., description="Síntesis dialéctica del debate Bull vs. Bear")


class RiskManagementOutput(BaseModel):
    agent_id: str = Field(default="agent_6_risk")
    agent_name: str = Field(default="Agente 6 - Gestor de Riesgo Institucional (Poder de Veto)")
    symbol: str
    signal: SignalType = Field(..., description="Señal direccional validada o NEUTRAL si hay veto")
    confidence: float = Field(..., ge=0.0, le=100.0)
    key_levels: KeyLevels
    approved: bool = Field(..., description="True si la operación aprueba todos los filtros institucionales")
    veto: bool = Field(..., description="True si el Gestor de Riesgo ejerce su poder de veto absoluto")
    veto_reasons: List[str] = Field(default_factory=list, description="Motivos del veto si aplica")
    proposed_side: Literal["BUY", "SELL"] = Field(..., description="Dirección técnica evaluada para cálculo de SL/TP")
    entry_price: float = Field(..., description="Precio de entrada exacto en MT5")
    stop_loss: float = Field(..., description="Stop Loss técnico exacto (estructura + múltiplo ATR)")
    take_profit_1: float = Field(..., description="Take Profit 1 (mínimo 1:2 R:R)")
    take_profit_2: float = Field(..., description="Take Profit 2 (1:2.5 a 1:3 R:R en tendencia)")
    sl_pips: float = Field(..., description="Distancia al Stop Loss en pips")
    tp1_pips: float = Field(..., description="Distancia al Take Profit 1 en pips")
    tp2_pips: float = Field(..., description="Distancia al Take Profit 2 en pips")
    rr_ratio_tp1: float = Field(..., description="Ratio Riesgo/Beneficio hacia TP1")
    rr_ratio_tp2: float = Field(..., description="Ratio Riesgo/Beneficio hacia TP2")
    calculated_lots: float = Field(..., description="Lotaje matemático exacto ajustado al step de MT5")
    risk_pct: float = Field(..., description="Porcentaje de riesgo de la cuenta utilizado")
    risk_usd: float = Field(..., description="Capital exacto en riesgo en USD")
    potential_profit_tp1_usd: float = Field(..., description="Beneficio estimado en TP1 en USD")
    potential_profit_tp2_usd: float = Field(..., description="Beneficio estimado en TP2 en USD")
    spread_points: int = Field(..., description="Spread actual en puntos en MT5")
    max_allowed_spread_points: int = Field(..., description="Spread máximo permitido para el símbolo")
    currency_exposure_ok: bool = Field(..., description="True si no hay sobreexposición a la misma divisa")
    daily_drawdown_ok: bool = Field(..., description="True si el drawdown diario es menor al límite del 3%")
    reasoning: str = Field(..., description="Firma de auditoría de riesgo y justificación matemática")


class PortfolioManagerOutput(BaseModel):
    agent_id: str = Field(default="agent_7_pm")
    agent_name: str = Field(default="Agente 7 - Director de Cartera y Ejecución (Portfolio Manager)")
    symbol: str
    decision: ActionType = Field(..., description="Decisión final ejecutable: BUY, SELL o WAIT")
    signal: SignalType = Field(..., description="BULLISH, BEARISH o NEUTRAL")
    confidence: float = Field(..., ge=0.0, le=100.0)
    key_levels: KeyLevels
    entry_price: float
    stop_loss: float
    take_profit_1: float
    take_profit_2: float
    calculated_lots: float
    rr_ratio: float
    risk_usd: float
    vetoed_by_risk: bool
    consensus_score: float = Field(..., description="Puntuación ponderada del comité (-100 a +100)")
    reasoning: str = Field(..., description="Veredicto ejecutivo final del Director de Cartera")


# Esquema auxiliar compacto para las respuestas del LLM
class _LLMAgentResponse(BaseModel):
    signal: SignalType
    confidence: float = Field(..., ge=0.0, le=100.0)
    support_1: float
    support_2: float
    resistance_1: float
    resistance_2: float
    equilibrium: float
    reasoning: str


class _LLMDebateResponse(BaseModel):
    signal: SignalType
    confidence: float = Field(..., ge=0.0, le=100.0)
    bull_case: str
    bear_case: str
    fakeout_trap_warning: str
    reasoning: str


class _LLMPortfolioResponse(BaseModel):
    decision: ActionType
    signal: SignalType
    confidence: float = Field(..., ge=0.0, le=100.0)
    reasoning: str


# =====================================================================
# FUNCIONES MATEMÁTICAS Y CUANTITATIVAS SOBRE DATOS OHLCV DE MT5
# =====================================================================

def compute_ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()


def compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    rsi = 100.0 - (100.0 / (1.0 + rs))
    return rsi.fillna(50.0)


def compute_macd(series: pd.Series, fast: int = 12, slow: int = 26, signal: int = 9) -> Tuple[pd.Series, pd.Series, pd.Series]:
    ema_fast = compute_ema(series, fast)
    ema_slow = compute_ema(series, slow)
    macd_line = ema_fast - ema_slow
    signal_line = compute_ema(macd_line, signal)
    hist = macd_line - signal_line
    return macd_line, signal_line, hist


def compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    high = df["high"]
    low = df["low"]
    close_prev = df["close"].shift(1)
    tr1 = high - low
    tr2 = (high - close_prev).abs()
    tr3 = (low - close_prev).abs()
    tr = pd.concat([tr1, tr2, tr3], axis=1).max(axis=1)
    return tr.ewm(alpha=1.0 / period, min_periods=period, adjust=False).mean().bfill()


def compute_bollinger(series: pd.Series, period: int = 20, std_dev: float = 2.0) -> Tuple[pd.Series, pd.Series, pd.Series, pd.Series]:
    mid = series.rolling(window=period, min_periods=5).mean().bfill()
    std = series.rolling(window=period, min_periods=5).std().bfill()
    upper = mid + std_dev * std
    lower = mid - std_dev * std
    bandwidth = ((upper - lower) / mid.replace(0, np.nan)).fillna(0.0) * 100.0
    return upper, mid, lower, bandwidth


# =====================================================================
# AGENTE 1: INSTITUCIONAL SMC / PRICE ACTION (SMART MONEY CONCEPTS)
# =====================================================================

class SMCInstitutionalAgent:
    """
    Agente 1 - Institucional SMC / Price Action:
    Detecta HH/HL/LH/LL, Break of Structure (BOS), Change of Character (CHoCH),
    Equal Highs/Lows (liquidez), Fair Value Gaps (FVG) y Order Blocks institucionales.
    """

    name = "Agente 1 - Institucional SMC / Price Action"
    agent_id = "agent_1_smc"

    @staticmethod
    def compute_smc_metrics(df_h1: pd.DataFrame, df_m15: pd.DataFrame, digits: int, point: float) -> Dict[str, Any]:
        closes = df_h1["close"].values
        highs = df_h1["high"].values
        lows = df_h1["low"].values
        opens = df_h1["open"].values
        current_price = float(closes[-1])
        atr_val = float(compute_atr(df_h1, 14).iloc[-1])

        # 1. Detectar Swing Highs y Swing Lows (ventana fractal 3 velas a cada lado)
        swing_highs: List[Tuple[int, float]] = []
        swing_lows: List[Tuple[int, float]] = []
        for i in range(3, len(df_h1) - 3):
            if highs[i] == max(highs[i - 3 : i + 4]):
                swing_highs.append((i, float(highs[i])))
            if lows[i] == min(lows[i - 3 : i + 4]):
                swing_lows.append((i, float(lows[i])))

        last_sh = swing_highs[-1][1] if swing_highs else float(np.max(highs[-40:]))
        prev_sh = swing_highs[-2][1] if len(swing_highs) >= 2 else last_sh
        last_sl = swing_lows[-1][1] if swing_lows else float(np.min(lows[-40:]))
        prev_sl = swing_lows[-2][1] if len(swing_lows) >= 2 else last_sl

        # Estructura HH/HL vs LH/LL
        if last_sh > prev_sh and last_sl >= prev_sl:
            structure_tag = "HH + HL (Estructura Alcista Institucional)"
            struct_bias = 1
        elif last_sh <= prev_sh and last_sl < prev_sl:
            structure_tag = "LH + LL (Estructura Bajista Institucional)"
            struct_bias = -1
        elif last_sh > prev_sh and last_sl < prev_sl:
            structure_tag = "Expansión Externa (Posible CHoCH en formación)"
            struct_bias = 1 if current_price > (last_sh + last_sl) / 2 else -1
        else:
            structure_tag = "Compresión Interna / Acumulación"
            struct_bias = 0

        # 2. Detectar BOS y CHoCH recientes en M15/H1
        m15_closes = df_m15["close"].values
        m15_highs = df_m15["high"].values
        m15_lows = df_m15["low"].values
        recent_m15_high = float(np.max(m15_highs[-30:-3]))
        recent_m15_low = float(np.min(m15_lows[-30:-3]))

        bos_choch_status = "Rango Estructural Activo"
        if current_price > last_sh:
            bos_choch_status = "BOS Alcista H1 Confirmado" if struct_bias >= 0 else "CHoCH Alcista H1 Confirmado"
            struct_bias = 1
        elif current_price < last_sl:
            bos_choch_status = "BOS Bajista H1 Confirmado" if struct_bias <= 0 else "CHoCH Bajista H1 Confirmado"
            struct_bias = -1
        elif m15_closes[-1] > recent_m15_high:
            bos_choch_status = "BOS/CHoCH Alcista en M15 (Intradía)"
        elif m15_closes[-1] < recent_m15_low:
            bos_choch_status = "BOS/CHoCH Bajista en M15 (Intradía)"

        # 3. Detectar Fair Value Gaps (FVG / Imbalances) no mitigados en las últimas 40 velas H1
        bullish_fvgs: List[Tuple[float, float]] = []
        bearish_fvgs: List[Tuple[float, float]] = []
        start_idx = max(2, len(df_h1) - 45)
        for i in range(start_idx, len(df_h1)):
            # FVG Alcista: low[i] > high[i-2]
            if lows[i] > highs[i - 2] + point * 3:
                top_fvg = float(lows[i])
                bot_fvg = float(highs[i - 2])
                # Verificar si no fue completamente mitigado después
                subsequent_min = float(np.min(lows[i:])) if i < len(df_h1) else top_fvg
                if subsequent_min > bot_fvg:
                    bullish_fvgs.append((round(bot_fvg, digits), round(top_fvg, digits)))
            # FVG Bajista: high[i] < low[i-2]
            if highs[i] < lows[i - 2] - point * 3:
                top_fvg = float(lows[i - 2])
                bot_fvg = float(highs[i])
                subsequent_max = float(np.max(highs[i:])) if i < len(df_h1) else bot_fvg
                if subsequent_max < top_fvg:
                    bearish_fvgs.append((round(bot_fvg, digits), round(top_fvg, digits)))

        # 4. Detectar Order Blocks Institucionales (OB Alcista en demanda y OB Bajista en oferta)
        bullish_ob = round(last_sl, digits)
        bearish_ob = round(last_sh, digits)
        for i in range(len(df_h1) - 35, len(df_h1) - 2):
            body = abs(closes[i + 1] - opens[i + 1])
            # Última vela bajista antes de desplazamiento alcista fuerte
            if closes[i] < opens[i] and closes[i + 1] > opens[i + 1] and body > atr_val * 0.9:
                if lows[i] < current_price:
                    bullish_ob = round(float(lows[i]), digits)
            # Última vela alcista antes de desplazamiento bajista fuerte
            if closes[i] > opens[i] and closes[i + 1] < opens[i + 1] and body > atr_val * 0.9:
                if highs[i] > current_price:
                    bearish_ob = round(float(highs[i]), digits)

        # 5. Liquidez Equal Highs (BSL) / Equal Lows (SSL)
        tol = atr_val * 0.18
        eq_highs = abs(last_sh - prev_sh) <= tol
        eq_lows = abs(last_sl - prev_sl) <= tol
        bsl_level = round(max(last_sh, float(np.max(highs[-50:]))), digits)
        ssl_level = round(min(last_sl, float(np.min(lows[-50:]))), digits)
        equilibrium = round((bsl_level + ssl_level) / 2.0, digits)
        zone = "DISCOUNT (Zona de Compra Institucional)" if current_price < equilibrium else "PREMIUM (Zona de Venta Institucional)"

        # Señal cuantitativa base de SMC
        score = 0
        if struct_bias > 0:
            score += 35
        elif struct_bias < 0:
            score -= 35
        if "Alcista" in bos_choch_status:
            score += 25
        elif "Bajista" in bos_choch_status:
            score -= 25
        if len(bullish_fvgs) > len(bearish_fvgs):
            score += 15
        elif len(bearish_fvgs) > len(bullish_fvgs):
            score -= 15
        if current_price < equilibrium and struct_bias >= 0:
            score += 10
        elif current_price > equilibrium and struct_bias <= 0:
            score -= 10

        if score >= 20:
            q_signal: SignalType = "BULLISH"
        elif score <= -20:
            q_signal = "BEARISH"
        else:
            q_signal = "NEUTRAL"
        q_conf = float(min(92.0, max(52.0, 50.0 + abs(score) * 0.6)))

        return {
            "current_price": round(current_price, digits),
            "structure": structure_tag,
            "bos_choch": bos_choch_status,
            "bullish_ob": bullish_ob,
            "bearish_ob": bearish_ob,
            "bsl_liquidity": bsl_level,
            "ssl_liquidity": ssl_level,
            "equal_highs_detected": eq_highs,
            "equal_lows_detected": eq_lows,
            "unmitigated_bullish_fvg_count": len(bullish_fvgs),
            "unmitigated_bearish_fvg_count": len(bearish_fvgs),
            "latest_bull_fvg": bullish_fvgs[-1] if bullish_fvgs else None,
            "latest_bear_fvg": bearish_fvgs[-1] if bearish_fvgs else None,
            "equilibrium_50pct": equilibrium,
            "dealing_range_zone": zone,
            "quant_signal": q_signal,
            "quant_confidence": round(q_conf, 1),
        }

    def analyze(
        self,
        symbol: str,
        mtf_data: Dict[str, pd.DataFrame],
        specs: Dict[str, Any],
        llm: LLMManager,
    ) -> AgentSignalOutput:
        digits = specs["digits"]
        point = specs["point"]
        smc = self.compute_smc_metrics(mtf_data["H1"], mtf_data["M15"], digits, point)

        default_levels = KeyLevels(
            support_1=smc["bullish_ob"],
            support_2=smc["ssl_liquidity"],
            resistance_1=smc["bearish_ob"],
            resistance_2=smc["bsl_liquidity"],
            equilibrium=smc["equilibrium_50pct"],
        )

        system_prompt = (
            "Eres el Agente 1 - Analista Institucional SMC (Smart Money Concepts / ICT) de un Hedge Fund algorítmico. "
            "Analiza la estructura de mercado (HH/HL/LH/LL), BOS, CHoCH, Order Blocks, Fair Value Gaps (FVG) y piscinas "
            "de liquidez (BSL/SSL). Responde en español con precisión institucional en formato JSON."
        )
        user_prompt = (
            f"Símbolo MT5: {symbol} | Precio Actual: {smc['current_price']}\n"
            f"Datos SMC Calculados en Tiempo Real (H1/M15):\n{json.dumps(smc, ensure_ascii=False, indent=2)}\n"
            "Emite tu veredicto estructurado indicando signal (BULLISH, BEARISH, NEUTRAL), confidence (0-100), "
            "niveles exactos y reasoning técnico de 2-3 oraciones concisas."
        )

        def _fallback(err_msg: str) -> _LLMAgentResponse:
            return _LLMAgentResponse(
                signal=smc["quant_signal"],
                confidence=smc["quant_confidence"],
                support_1=default_levels.support_1,
                support_2=default_levels.support_2,
                resistance_1=default_levels.resistance_1,
                resistance_2=default_levels.resistance_2,
                equilibrium=default_levels.equilibrium,
                reasoning=(
                    f"{smc['structure']} con {smc['bos_choch']}. "
                    f"Order Block de demanda en {smc['bullish_ob']}, oferta en {smc['bearish_ob']}, "
                    f"FVGs activos (Bull:{smc['unmitigated_bullish_fvg_count']} / Bear:{smc['unmitigated_bearish_fvg_count']}) "
                    f"en {smc['dealing_range_zone']}."
                ),
            )

        res = llm.generate_structured(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            response_model=_LLMAgentResponse,
            fallback_factory=_fallback,
        )

        return AgentSignalOutput(
            agent_id=self.agent_id,
            agent_name=self.name,
            symbol=symbol,
            signal=res.signal,
            confidence=round(float(res.confidence), 1),
            key_levels=KeyLevels(
                support_1=round(res.support_1 or default_levels.support_1, digits),
                support_2=round(res.support_2 or default_levels.support_2, digits),
                resistance_1=round(res.resistance_1 or default_levels.resistance_1, digits),
                resistance_2=round(res.resistance_2 or default_levels.resistance_2, digits),
                equilibrium=round(res.equilibrium or default_levels.equilibrium, digits),
            ),
            reasoning=res.reasoning,
            metrics=smc,
        )


# =====================================================================
# AGENTE 2: ANALISTA TÉCNICO MULTI-TIMEFRAME (MTF CONFLUENCE)
# =====================================================================

class MTFTechnicalAgent:
    """
    Agente 2 - Analista Técnico Multi-Timeframe (MTF Confluence):
    Cruza simultáneamente H4 (Tendencia Macro), H1 (Estructura Intermedia) y M15 (Timing de Entrada).
    Calcula EMAs (20, 50, 200), RSI (14) con divergencias, MACD, Bandas de Bollinger y ATR (14).
    """

    name = "Agente 2 - Analista Técnico Multi-Timeframe (MTF)"
    agent_id = "agent_2_mtf"

    @staticmethod
    def _tf_snapshot(df: pd.DataFrame, digits: int) -> Dict[str, Any]:
        close = df["close"]
        ema20 = float(compute_ema(close, 20).iloc[-1])
        ema50 = float(compute_ema(close, 50).iloc[-1])
        ema200 = float(compute_ema(close, 200).iloc[-1])
        rsi_series = compute_rsi(close, 14)
        rsi_val = float(rsi_series.iloc[-1])
        macd_l, macd_s, macd_h = compute_macd(close)
        bb_u, bb_m, bb_l, bb_bw = compute_bollinger(close, 20, 2.0)
        atr_series = compute_atr(df, 14)
        atr_now = float(atr_series.iloc[-1])
        atr_mean = float(atr_series.iloc[-30:].mean())
        curr = float(close.iloc[-1])

        # Detección de divergencia RSI en las últimas 25 velas
        p_now = curr
        p_prev_high = float(close.iloc[-25:-5].max())
        p_prev_low = float(close.iloc[-25:-5].min())
        r_prev_high = float(rsi_series.iloc[-25:-5].max())
        r_prev_low = float(rsi_series.iloc[-25:-5].min())

        divergence = "NONE"
        if p_now >= p_prev_high and rsi_val < r_prev_high - 4.0:
            divergence = "BEARISH_RSI_DIVERGENCE"
        elif p_now <= p_prev_low and rsi_val > r_prev_low + 4.0:
            divergence = "BULLISH_RSI_DIVERGENCE"

        if curr > ema20 > ema50 > ema200:
            trend = "STRONG_BULLISH"
            score = 2
        elif curr > ema50:
            trend = "BULLISH"
            score = 1
        elif curr < ema20 < ema50 < ema200:
            trend = "STRONG_BEARISH"
            score = -2
        elif curr < ema50:
            trend = "BEARISH"
            score = -1
        else:
            trend = "NEUTRAL"
            score = 0

        bb_u_val = float(bb_u.iloc[-1])
        bb_l_val = float(bb_l.iloc[-1])
        bb_percent_b = round((curr - bb_l_val) / max(bb_u_val - bb_l_val, 1e-9), 3)
        bar_w = df.iloc[-2] if len(df) >= 2 else df.iloc[-1]
        w_rng = max(float(bar_w["high"] - bar_w["low"]), 1e-9)
        u_wick_ratio = round(max(0.0, float(bar_w["high"]) - max(float(bar_w["open"]), float(bar_w["close"]))) / w_rng, 2)
        l_wick_ratio = round(max(0.0, min(float(bar_w["open"]), float(bar_w["close"])) - float(bar_w["low"])) / w_rng, 2)

        return {
            "close": round(curr, digits),
            "ema20": round(ema20, digits),
            "ema50": round(ema50, digits),
            "ema200": round(ema200, digits),
            "rsi_14": round(rsi_val, 2),
            "rsi_divergence": divergence,
            "macd_hist": round(float(macd_h.iloc[-1]), digits + 1),
            "macd_cross": "BULLISH" if float(macd_l.iloc[-1]) > float(macd_s.iloc[-1]) else "BEARISH",
            "bb_upper": round(bb_u_val, digits),
            "bb_mid": round(float(bb_m.iloc[-1]), digits),
            "bb_lower": round(bb_l_val, digits),
            "bb_percent_b": bb_percent_b,
            "bb_bandwidth_pct": round(float(bb_bw.iloc[-1]), 3),
            "upper_wick_ratio": u_wick_ratio,
            "lower_wick_ratio": l_wick_ratio,
            "atr_14": round(atr_now, digits),
            "volatility_regime": "EXPANSION" if atr_now > atr_mean * 1.08 else ("CONTRACTION" if atr_now < atr_mean * 0.88 else "NORMAL"),
            "trend": trend,
            "score": score,
        }

    def analyze(
        self,
        symbol: str,
        mtf_data: Dict[str, pd.DataFrame],
        specs: Dict[str, Any],
        llm: LLMManager,
    ) -> AgentSignalOutput:
        digits = specs["digits"]
        h4 = self._tf_snapshot(mtf_data["H4"], digits)
        h1 = self._tf_snapshot(mtf_data["H1"], digits)
        m15 = self._tf_snapshot(mtf_data["M15"], digits)

        total_score = h4["score"] * 0.45 + h1["score"] * 0.35 + m15["score"] * 0.20
        if m15["macd_cross"] == "BULLISH":
            total_score += 0.25
        else:
            total_score -= 0.25
        if m15["bb_percent_b"] <= 0.15 and m15["lower_wick_ratio"] >= 0.30:
            total_score += 0.20
        elif m15["bb_percent_b"] >= 0.85 and m15["upper_wick_ratio"] >= 0.30:
            total_score -= 0.20

        if total_score >= 0.45:
            q_signal: SignalType = "BULLISH"
        elif total_score <= -0.45:
            q_signal = "BEARISH"
        else:
            q_signal = "NEUTRAL"

        q_conf = float(min(94.0, max(50.0, 52.0 + abs(total_score) * 20.0)))

        default_levels = KeyLevels(
            support_1=round(min(h1["bb_lower"], h1["ema50"]), digits),
            support_2=round(min(h4["bb_lower"], h4["ema200"]), digits),
            resistance_1=round(max(h1["bb_upper"], h1["ema50"]), digits),
            resistance_2=round(max(h4["bb_upper"], h4["ema200"]), digits),
            equilibrium=h1["ema50"],
        )

        payload = {"H4_Macro": h4, "H1_Intermediate": h1, "M15_Timing": m15}
        system_prompt = (
            "Eres el Agente 2 - Analista Técnico Multi-Timeframe (MTF Confluence). "
            "Evalúa la alineación entre H4 (Tendencia Macro), H1 (Estructura Intermedia) y M15 (Timing), "
            "junto con EMAs (20/50/200), RSI(14) + divergencias, MACD, Bandas de Bollinger y ATR(14). "
            "Responde en español con formato JSON estricto."
        )
        user_prompt = (
            f"Símbolo: {symbol}\nDatos MTF en tiempo real desde MT5:\n"
            f"{json.dumps(payload, ensure_ascii=False, indent=2)}\n"
            "Devuelve signal (BULLISH, BEARISH, NEUTRAL), confidence (0-100), niveles clave y reasoning."
        )

        def _fallback(err: str) -> _LLMAgentResponse:
            return _LLMAgentResponse(
                signal=q_signal,
                confidence=round(q_conf, 1),
                support_1=default_levels.support_1,
                support_2=default_levels.support_2,
                resistance_1=default_levels.resistance_1,
                resistance_2=default_levels.resistance_2,
                equilibrium=default_levels.equilibrium,
                reasoning=(
                    f"Confluencia MTF: H4 ({h4['trend']}), H1 ({h1['trend']}, RSI={h1['rsi_14']}, "
                    f"Volatilidad={h1['volatility_regime']}), M15 ({m15['trend']}, MACD={m15['macd_cross']}). "
                    f"ATR(14) H1={h1['atr_14']}."
                ),
            )

        res = llm.generate_structured(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            response_model=_LLMAgentResponse,
            fallback_factory=_fallback,
        )

        return AgentSignalOutput(
            agent_id=self.agent_id,
            agent_name=self.name,
            symbol=symbol,
            signal=res.signal,
            confidence=round(float(res.confidence), 1),
            key_levels=KeyLevels(
                support_1=round(res.support_1 or default_levels.support_1, digits),
                support_2=round(res.support_2 or default_levels.support_2, digits),
                resistance_1=round(res.resistance_1 or default_levels.resistance_1, digits),
                resistance_2=round(res.resistance_2 or default_levels.resistance_2, digits),
                equilibrium=round(res.equilibrium or default_levels.equilibrium, digits),
            ),
            reasoning=res.reasoning,
            metrics=payload,
        )


# =====================================================================
# AGENTE 3: CUANTITATIVO Y ESTADÍSTICO (JIM SIMONS / MEDALLION)
# =====================================================================

class QuantMedallionAgent:
    """
    Agente 3 - Cuantitativo y Estadístico (Inspirado en Jim Simons / Medallion):
    Evalúa Z-Score del precio respecto a su media (reversión a la media vs. continuación),
    anomalías en el volumen de ticks (tick_volume), eficiencia fractal (Kaufman ER / Hurst proxy)
    y probabilidades estadísticas de cierre de vela.
    """

    name = "Agente 3 - Cuantitativo y Estadístico (Medallion)"
    agent_id = "agent_3_quant"

    @staticmethod
    def compute_quant_metrics(df_h1: pd.DataFrame, df_m15: pd.DataFrame, digits: int) -> Dict[str, Any]:
        closes = df_h1["close"]
        vols = df_h1["tick_volume"]
        curr = float(closes.iloc[-1])

        mean20 = float(closes.rolling(20).mean().iloc[-1])
        std20 = float(closes.rolling(20).std().iloc[-1]) or 1e-6
        z_score_20 = (curr - mean20) / std20

        mean50 = float(closes.rolling(50).mean().iloc[-1])
        std50 = float(closes.rolling(50).std().iloc[-1]) or 1e-6
        z_score_50 = (curr - mean50) / std50

        # Eficiencia Fractal de Kaufman (ER) sobre 20 periodos
        net_change = abs(float(closes.iloc[-1] - closes.iloc[-21]))
        sum_abs_changes = float(closes.diff().abs().iloc[-20:].sum()) or 1e-6
        fractal_efficiency = min(1.0, net_change / sum_abs_changes)

        # Anomalía de Volumen de Ticks (Z-Score de tick_volume)
        vol_mean = float(vols.rolling(30).mean().iloc[-1]) or 1.0
        vol_std = float(vols.rolling(30).std().iloc[-1]) or 1.0
        vol_zscore = (float(vols.iloc[-1]) - vol_mean) / vol_std

        # Probabilidad Estadística Empírica de Cierre Alcista y Autocorrelación de Retornos
        returns = closes.pct_change().dropna()
        bull_close_prob = float((df_h1["close"] > df_h1["open"]).iloc[-60:].mean() * 100.0)
        autocorr_lag1 = float(returns.autocorr(lag=1)) if len(returns) > 30 else 0.0
        skewness = float(stats.skew(returns.iloc[-60:])) if len(returns) >= 60 else 0.0

        # Lógica de Régimen Medallion:
        # Si eficiencia fractal > 0.42 -> Régimen de Momentum/Continuación
        # Si eficiencia fractal < 0.28 y |Z| > 1.8 -> Régimen de Reversión a la Media (Ornstein-Uhlenbeck)
        if fractal_efficiency >= 0.40:
            regime = "MOMENTUM_CONTINUATION"
            if z_score_20 > 0.25:
                q_sig: SignalType = "BULLISH"
            elif z_score_20 < -0.25:
                q_sig = "BEARISH"
            else:
                q_sig = "NEUTRAL"
        elif abs(z_score_20) >= 1.85 and fractal_efficiency < 0.32:
            regime = "MEAN_REVERSION_EXTREME"
            q_sig = "BEARISH" if z_score_20 > 0 else "BULLISH"
        else:
            regime = "STATISTICAL_DRIFT"
            if z_score_50 > 0.4 and bull_close_prob >= 52.0:
                q_sig = "BULLISH"
            elif z_score_50 < -0.4 and bull_close_prob <= 48.0:
                q_sig = "BEARISH"
            else:
                q_sig = "NEUTRAL"

        q_conf = float(min(91.0, max(51.0, 54.0 + abs(z_score_20) * 10.0 + fractal_efficiency * 22.0)))

        return {
            "price_zscore_20": round(z_score_20, 3),
            "price_zscore_50": round(z_score_50, 3),
            "fractal_efficiency_ratio": round(fractal_efficiency, 3),
            "tick_volume_zscore": round(vol_zscore, 3),
            "tick_volume_anomaly": vol_zscore > 1.5,
            "bullish_bar_close_prob_pct": round(bull_close_prob, 1),
            "return_autocorr_lag1": round(autocorr_lag1, 3),
            "return_skewness": round(skewness, 3),
            "quant_regime": regime,
            "mean_20": round(mean20, digits),
            "upper_2sigma": round(mean20 + 2.0 * std20, digits),
            "lower_2sigma": round(mean20 - 2.0 * std20, digits),
            "upper_3sigma": round(mean20 + 3.0 * std20, digits),
            "lower_3sigma": round(mean20 - 3.0 * std20, digits),
            "quant_signal": q_sig,
            "quant_confidence": round(q_conf, 1),
        }

    def analyze(
        self,
        symbol: str,
        mtf_data: Dict[str, pd.DataFrame],
        specs: Dict[str, Any],
        llm: LLMManager,
    ) -> AgentSignalOutput:
        digits = specs["digits"]
        qm = self.compute_quant_metrics(mtf_data["H1"], mtf_data["M15"], digits)

        default_levels = KeyLevels(
            support_1=qm["lower_2sigma"],
            support_2=qm["lower_3sigma"],
            resistance_1=qm["upper_2sigma"],
            resistance_2=qm["upper_3sigma"],
            equilibrium=qm["mean_20"],
        )

        system_prompt = (
            "Eres el Agente 3 - Analista Cuantitativo y Estadístico inspirado en Jim Simons (Renaissance Medallion). "
            "Evalúa el Z-Score del precio (reversión a la media vs. continuación de momentum), anomalías en tick_volume, "
            "eficiencia fractal de Kaufman y probabilidades empíricas de cierre de vela. Responde en español en JSON."
        )
        user_prompt = (
            f"Símbolo: {symbol}\nMétricas Estadísticas H1/M15:\n"
            f"{json.dumps(qm, ensure_ascii=False, indent=2)}\n"
            "Emite tu veredicto JSON con signal, confidence, niveles sigma y reasoning estadístico."
        )

        def _fallback(err: str) -> _LLMAgentResponse:
            return _LLMAgentResponse(
                signal=qm["quant_signal"],
                confidence=qm["quant_confidence"],
                support_1=default_levels.support_1,
                support_2=default_levels.support_2,
                resistance_1=default_levels.resistance_1,
                resistance_2=default_levels.resistance_2,
                equilibrium=default_levels.equilibrium,
                reasoning=(
                    f"Régimen estadístico {qm['quant_regime']}: Z-Score(20)={qm['price_zscore_20']:+.2f}, "
                    f"Eficiencia Fractal ER={qm['fractal_efficiency_ratio']:.2f}, "
                    f"Z-Volumen={qm['tick_volume_zscore']:+.2f}, Prob. cierre alcista={qm['bullish_bar_close_prob_pct']}%."
                ),
            )

        res = llm.generate_structured(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            response_model=_LLMAgentResponse,
            fallback_factory=_fallback,
        )

        return AgentSignalOutput(
            agent_id=self.agent_id,
            agent_name=self.name,
            symbol=symbol,
            signal=res.signal,
            confidence=round(float(res.confidence), 1),
            key_levels=KeyLevels(
                support_1=round(res.support_1 or default_levels.support_1, digits),
                support_2=round(res.support_2 or default_levels.support_2, digits),
                resistance_1=round(res.resistance_1 or default_levels.resistance_1, digits),
                resistance_2=round(res.resistance_2 or default_levels.resistance_2, digits),
                equilibrium=round(res.equilibrium or default_levels.equilibrium, digits),
            ),
            reasoning=res.reasoning,
            metrics=qm,
        )


# =====================================================================
# AGENTE 4: ESTRATEGA MACRO Y FLUJO DE SESIONES (DRUCKENMILLER & PTJ)
# =====================================================================

class MacroSessionAgent:
    """
    Agente 4 - Estratega Macro y Flujo de Sesiones (Stanley Druckenmiller & Paul Tudor Jones):
    Evalúa la correlación del Dólar (DXY sintético calculado con los pares de MT5),
    identifica la sesión bursátil activa (Londres, Nueva York, Tokio o solapamiento Londres/NY - Killzones)
    y filtra mercados laterales sin volumen.
    """

    name = "Agente 4 - Estratega Macro y Flujo de Sesiones (Macro/Killzones)"
    agent_id = "agent_4_macro"

    @staticmethod
    def get_active_session_info() -> Dict[str, Any]:
        """
        Determina la sesión institucional activa sincronizada con `get_dst_session_profile`
        (DST real de Londres/NY y cierre/apertura de fin de semana 17:00 EDT / 18:00 EST en hora VNZ).
        """
        now_utc = datetime.now(timezone.utc)
        now_ven = now_utc - timedelta(hours=4)
        ven_hm = now_ven.hour + now_ven.minute / 60.0
        wd = now_ven.weekday()  # 0=Lun .. 4=Vie, 5=Sab, 6=Dom

        dst_prof = None
        if get_dst_session_profile is not None:
            try:
                dst_prof = get_dst_session_profile(now_utc)
            except Exception:
                dst_prof = None

        is_us_dst = int(dst_prof.get("ny_offset_h", -5)) == -4 if dst_prof else False
        market_boundary_vnz = 17.0 if is_us_dst else 18.0
        is_weekend = (
            (wd == 5)
            or (wd == 4 and ven_hm >= market_boundary_vnz)
            or (wd == 6 and ven_hm < market_boundary_vnz)
        )

        if is_weekend:
            session_name = "Weekend / Cierre Institucional (Liquidez Congelada)"
            is_killzone = False
        elif dst_prof is not None:
            season_lbl = str(dst_prof.get("season_label", ""))
            if bool(dst_prof.get("in_open_window", False)):
                is_killzone = True
                session_name = f"Ventana Post-Apertura DST ({season_lbl})"
                for h_ini, m_ini, h_fin, m_fin, lbl, _syms in dst_prof.get("windows_vnz", []):
                    ini_hm = h_ini + m_ini / 60.0
                    fin_hm = h_fin + m_fin / 60.0
                    if ini_hm <= ven_hm < fin_hm:
                        session_name = str(lbl)
                        break
            elif bool(dst_prof.get("is_rollover_utc", False)):
                session_name = f"Transición NY Close / Rollover (21:00-23:59 UTC · {season_lbl} - Baja Liquidez)"
                is_killzone = False
            elif bool(dst_prof.get("in_pre_open_block", False)):
                session_name = f"Pre-Apertura Institucional DST ({season_lbl} - Ventana 1h bloqueada)"
                is_killzone = False
            else:
                session_name = f"Fuera de Ventana Post-Apertura DST ({season_lbl})"
                is_killzone = False
        else:
            if 3.0 <= ven_hm < 4.0:
                session_name = "Apertura Europea / Londres (03:00-04:00 VNZ)"
                is_killzone = True
            elif 9.0 <= ven_hm < 11.0:
                session_name = "Apertura Nueva York (09:00-11:00 VNZ)"
                is_killzone = True
            elif 21.0 <= ven_hm < 23.0:
                session_name = "Tokio Post-Apertura (21:00-23:00 VNZ)"
                is_killzone = True
            else:
                session_name = "Fuera de Ventana Institucional"
                is_killzone = False

        return {
            "utc_time": now_utc.strftime("%Y-%m-%d %H:%M UTC"),
            "venezuela_time": now_ven.strftime("%Y-%m-%d %H:%M UTC-4"),
            "active_session": session_name,
            "is_high_volume_killzone": is_killzone,
        }

    def analyze(
        self,
        symbol: str,
        mtf_data: Dict[str, pd.DataFrame],
        specs: Dict[str, Any],
        dxy_info: Dict[str, Any],
        llm: LLMManager,
    ) -> AgentSignalOutput:
        digits = specs["digits"]
        df_h4 = mtf_data["H4"]
        df_h1 = mtf_data["H1"]
        curr = float(df_h1["close"].iloc[-1])

        session_info = self.get_active_session_info()
        usd_bias = dxy_info.get("usd_bias", "USD_NEUTRAL")
        dxy_chg = dxy_info.get("dxy_24h_change_pct", 0.0)

        cal_info: Dict[str, Any] = {}
        cal_block = False
        cal_reason = ""
        cal_reduce = False
        if get_economic_calendar is not None:
            try:
                cal_info = get_economic_calendar().check_now(symbol=symbol)
                cal_block = bool(cal_info.get("block_new_entries", False))
                cal_reason = str(cal_info.get("block_reason", ""))
                cal_reduce = bool(cal_info.get("reduce_size_events"))
            except Exception:
                cal_info = {}

        # Determinar impacto del DXY sobre el símbolo analizado
        sym_up = symbol.upper()
        if sym_up.startswith("USD"):
            # USD es divisa base (USDJPY, USDCHF, USDCAD) -> correlación positiva con DXY
            macro_pair_bias: SignalType = (
                "BULLISH" if usd_bias == "USD_BULLISH" else ("BEARISH" if usd_bias == "USD_BEARISH" else "NEUTRAL")
            )
        else:
            # USD es divisa cotizada (EURUSD, GBPUSD, AUDUSD, NZDUSD, XAUUSD) -> correlación inversa con DXY
            macro_pair_bias = (
                "BEARISH" if usd_bias == "USD_BULLISH" else ("BULLISH" if usd_bias == "USD_BEARISH" else "NEUTRAL")
            )

        # Filtro de mercado lateral sin volumen
        vol_ratio = float(df_h1["tick_volume"].iloc[-3:].mean() / (df_h1["tick_volume"].iloc[-30:].mean() or 1.0))
        h4_high_20 = float(df_h4["high"].iloc[-20:].max())
        h4_low_20 = float(df_h4["low"].iloc[-20:].min())
        h4_mid = round((h4_high_20 + h4_low_20) / 2.0, digits)
        is_sideways_low_vol = vol_ratio < 0.55 and abs(dxy_chg) < 0.04

        if cal_block:
            q_sig: SignalType = "NEUTRAL"
            q_conf = 30.0
        elif is_sideways_low_vol:
            q_sig = "NEUTRAL"
            q_conf = 52.0
        elif macro_pair_bias != "NEUTRAL":
            q_sig = macro_pair_bias
            q_conf = 76.0 if session_info["is_high_volume_killzone"] else 66.0
        else:
            q_sig = "BULLISH" if curr > h4_mid else "BEARISH"
            q_conf = 61.0

        if cal_reduce and not cal_block:
            q_conf = max(54.0, q_conf - 6.0)

        macro_payload = {
            **session_info,
            "synthetic_dxy": dxy_info,
            "symbol_dxy_implied_bias": macro_pair_bias,
            "relative_tick_volume_ratio": round(vol_ratio, 2),
            "is_sideways_low_volume_filtered": is_sideways_low_vol,
            "economic_calendar_block": cal_block,
            "economic_calendar_reason": cal_reason,
            "economic_calendar_reduce_size": cal_reduce,
            "h4_range_high": round(h4_high_20, digits),
            "h4_range_low": round(h4_low_20, digits),
            "h4_equilibrium": h4_mid,
        }

        default_levels = KeyLevels(
            support_1=round(float(df_h1["low"].iloc[-24:].min()), digits),
            support_2=round(h4_low_20, digits),
            resistance_1=round(float(df_h1["high"].iloc[-24:].max()), digits),
            resistance_2=round(h4_high_20, digits),
            equilibrium=h4_mid,
        )

        system_prompt = (
            "Eres el Agente 4 - Estratega Macro y Flujo de Sesiones inspirado en Stanley Druckenmiller y Paul Tudor Jones. "
            "Evalúa la correlación con el DXY sintético en tiempo real, la sesión bursátil activa (Killzones Londres/NY/Tokio) "
            "y filtra mercados laterales sin volumen. Responde en español en formato JSON."
        )
        user_prompt = (
            f"Símbolo: {symbol} | Precio: {curr}\n"
            f"Contexto Macro y Flujo de Sesiones:\n{json.dumps(macro_payload, ensure_ascii=False, indent=2)}\n"
            "Devuelve signal, confidence, niveles macro y reasoning."
        )

        def _fallback(err: str) -> _LLMAgentResponse:
            return _LLMAgentResponse(
                signal=q_sig,
                confidence=round(q_conf, 1),
                support_1=default_levels.support_1,
                support_2=default_levels.support_2,
                resistance_1=default_levels.resistance_1,
                resistance_2=default_levels.resistance_2,
                equilibrium=default_levels.equilibrium,
                reasoning=(
                    f"Sesión activa: {session_info['active_session']}. DXY sintético en {dxy_info.get('dxy_value')} "
                    f"({dxy_chg:+.2f}% 24h, sesgo {usd_bias}) implica presión {macro_pair_bias} sobre {symbol}. "
                    f"Ratio de volumen relativo={vol_ratio:.2f}x."
                ),
            )

        res = llm.generate_structured(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            response_model=_LLMAgentResponse,
            fallback_factory=_fallback,
        )

        return AgentSignalOutput(
            agent_id=self.agent_id,
            agent_name=self.name,
            symbol=symbol,
            signal=res.signal,
            confidence=round(float(res.confidence), 1),
            key_levels=KeyLevels(
                support_1=round(res.support_1 or default_levels.support_1, digits),
                support_2=round(res.support_2 or default_levels.support_2, digits),
                resistance_1=round(res.resistance_1 or default_levels.resistance_1, digits),
                resistance_2=round(res.resistance_2 or default_levels.resistance_2, digits),
                equilibrium=round(res.equilibrium or default_levels.equilibrium, digits),
            ),
            reasoning=res.reasoning,
            metrics=macro_payload,
        )


# =====================================================================
# AGENTE 5: INVESTIGADOR DE DEBATE DIALÉCTICO (BULL VS. BEAR STRESS-TESTER)
# =====================================================================

class DialecticalDebateAgent:
    """
    Agente 5 - Investigador de Debate Dialéctico (Bull vs. Bear Stress-Tester de TradingAgents):
    Recibe las tesis de los 4 agentes anteriores y genera un contrainterrogatorio:
    redacta el argumento alcista más fuerte y el argumento bajista/riesgo de trampa más peligroso
    para evitar entradas por falsos rompimientos (fakeouts).
    """

    name = "Agente 5 - Investigador de Debate Dialéctico (Bull vs. Bear)"
    agent_id = "agent_5_debate"

    def analyze(
        self,
        symbol: str,
        prior_signals: List[AgentSignalOutput],
        specs: Dict[str, Any],
        llm: LLMManager,
    ) -> DialecticalDebateOutput:
        digits = specs["digits"]

        bull_votes = [a for a in prior_signals if a.signal == "BULLISH"]
        bear_votes = [a for a in prior_signals if a.signal == "BEARISH"]
        bull_score = sum(a.confidence for a in bull_votes)
        bear_score = sum(a.confidence for a in bear_votes)

        if bull_score > bear_score + 25:
            q_sig: SignalType = "BULLISH"
            q_conf = min(90.0, bull_score / max(1, len(bull_votes)))
        elif bear_score > bull_score + 25:
            q_sig = "BEARISH"
            q_conf = min(90.0, bear_score / max(1, len(bear_votes)))
        else:
            q_sig = "NEUTRAL"
            q_conf = 58.0

        # Promediar niveles clave de los 4 agentes
        s1 = round(float(np.mean([a.key_levels.support_1 for a in prior_signals])), digits)
        s2 = round(float(np.mean([a.key_levels.support_2 for a in prior_signals])), digits)
        r1 = round(float(np.mean([a.key_levels.resistance_1 for a in prior_signals])), digits)
        r2 = round(float(np.mean([a.key_levels.resistance_2 for a in prior_signals])), digits)
        eq = round(float(np.mean([a.key_levels.equilibrium for a in prior_signals])), digits)
        consensus_levels = KeyLevels(support_1=s1, support_2=s2, resistance_1=r1, resistance_2=r2, equilibrium=eq)

        summary_for_llm = [
            {
                "agent": a.agent_name,
                "signal": a.signal,
                "confidence": a.confidence,
                "levels": a.key_levels.model_dump(),
                "thesis": a.reasoning,
            }
            for a in prior_signals
        ]

        system_prompt = (
            "Eres el Agente 5 - Investigador de Debate Dialéctico (Bull vs. Bear Stress-Tester de TradingAgents). "
            "Tu misión es someter a contrainterrogatorio las tesis de los 4 analistas previos: "
            "1) Formula el argumento alcista (bull_case) más contundente. "
            "2) Formula el argumento bajista (bear_case) más peligroso. "
            "3) Detecta el riesgo de trampa de liquidez o falso rompimiento (fakeout_trap_warning). "
            "Responde en español en formato JSON estricto."
        )
        user_prompt = (
            f"Símbolo: {symbol}\nTesis de los 4 Analistas Especialistas:\n"
            f"{json.dumps(summary_for_llm, ensure_ascii=False, indent=2)}\n"
            "Emite el resultado del debate dialéctico en JSON."
        )

        def _fallback(err: str) -> _LLMDebateResponse:
            bull_txt = (
                "; ".join(f"{a.agent_name}: {a.reasoning}" for a in bull_votes)
                if bull_votes
                else f"Rebote potencial desde soporte institucional {s1} hacia liquidez en {r1}."
            )
            bear_txt = (
                "; ".join(f"{a.agent_name}: {a.reasoning}" for a in bear_votes)
                if bear_votes
                else f"Rechazo en zona de oferta {r1} con presión hacia {s1}."
            )
            return _LLMDebateResponse(
                signal=q_sig,
                confidence=round(q_conf, 1),
                bull_case=bull_txt[:350],
                bear_case=bear_txt[:350],
                fakeout_trap_warning=(
                    f"Vigilar barrido de liquidez (inducement) en torno a {s1} / {r1} antes de confirmar desplazamiento real."
                ),
                reasoning=(
                    f"Contrainterrogatorio Bull vs. Bear: {len(bull_votes)} votos alcistas vs {len(bear_votes)} bajistas. "
                    f"Se pondera ventaja {q_sig} exigiendo confirmación estructural para descartar fakeout."
                ),
            )

        res = llm.generate_structured(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            response_model=_LLMDebateResponse,
            fallback_factory=_fallback,
        )

        return DialecticalDebateOutput(
            symbol=symbol,
            signal=res.signal,
            confidence=round(float(res.confidence), 1),
            key_levels=consensus_levels,
            bull_case=res.bull_case,
            bear_case=res.bear_case,
            fakeout_trap_warning=res.fakeout_trap_warning,
            reasoning=res.reasoning,
        )


# =====================================================================
# AGENTE 6: GESTOR DE RIESGO INSTITUCIONAL (PODER DE VETO ABSOLUTO)
# =====================================================================

class RiskManagementAgent:
    """
    Agente 6 - Gestor de Riesgo Institucional (Risk Management Agent - Poder de Veto):
    - Tiene poder de veto absoluto. Ninguna operación se ejecuta sin su firma.
    - Filtro de Spread en Vivo desde MT5.
    - Cálculo Matemático Exacto de Lotaje (Position Sizing) usando balance real de MT5, % riesgo,
      distancia exacta al SL (estructura + múltiplo ATR) y trade_tick_value / trade_tick_size.
    - Filtro de Ratio Riesgo/Beneficio (R:R >= 1:2, buscando 1:2.5 o 1:3 en tendencias fuertes).
    - Control de Exposición por Divisa y Drawdown Diario máximo (3%).
    """

    name = "Agente 6 - Gestor de Riesgo Institucional (Poder de Veto)"
    agent_id = "agent_6_risk"

    # Límites institucionales de spread en puntos (IC Markets Raw Spread)
    MAX_SPREAD_POINTS_BY_SYMBOL: Dict[str, int] = {
        "EURUSD": 25,
        "GBPUSD": 30,
        "USDJPY": 28,
        "USDCHF": 30,
        "AUDUSD": 30,
        "NZDUSD": 35,
        "USDCAD": 30,
        "XAUUSD": 65,
        "US500": 70,
        "USTEC": 250,
        "US30": 350,
        "JP225": 1200,
        "UK100": 150,
    }

    def analyze(
        self,
        symbol: str,
        mtf_data: Dict[str, pd.DataFrame],
        specs: Dict[str, Any],
        account_info: Dict[str, Any],
        open_positions: List[Dict[str, Any]],
        prior_signals: List[AgentSignalOutput],
        debate_output: DialecticalDebateOutput,
        engine: MT5ExecutionEngine,
        risk_pct: float = 1.0,
        min_rr: float = 2.0,
        max_daily_dd_pct: float = 3.0,
        pending_orders: Optional[List[Dict[str, Any]]] = None,
        setup_mode: str = "ORB",
        proposed_side_hint: Optional[str] = None,
        min_rr_override: Optional[float] = None,
        adx_hint: Optional[float] = None,
        target_sl_override: Optional[float] = None,
        target_tp_override: Optional[float] = None,
    ) -> RiskManagementOutput:
        digits = specs["digits"]
        point = specs["point"]
        pip_size = specs["pip_size"]
        bid = specs["bid"]
        ask = specs["ask"]

        setup_u = str(setup_mode).upper()
        is_range_mr = setup_u in ("VWAP_RANGE_MR", "BB_EMA_WICK")
        eff_min_rr = (
            float(min_rr_override)
            if min_rr_override is not None
            else (0.85 if is_range_mr else float(min_rr))
        )

        # 1. Determinar dirección técnica propuesta por el comité (o señal Range MR confirmada)
        if is_range_mr and proposed_side_hint in ("BUY", "SELL"):
            proposed_side: Literal["BUY", "SELL"] = proposed_side_hint  # type: ignore[assignment]
        else:
            bull_weight = sum(a.confidence for a in prior_signals if a.signal == "BULLISH")
            bear_weight = sum(a.confidence for a in prior_signals if a.signal == "BEARISH")
            if debate_output.signal == "BULLISH":
                bull_weight += debate_output.confidence * 1.2
            elif debate_output.signal == "BEARISH":
                bear_weight += debate_output.confidence * 1.2
            proposed_side = "BUY" if bull_weight >= bear_weight else "SELL"
        entry_price = ask if proposed_side == "BUY" else bid

        # 2. Calcular Stop Loss y Take Profit (usar niveles exactos si Range MR los provee, o estructura M15/ATR)
        atr_h1 = float(compute_atr(mtf_data["H1"], 14).iloc[-1])
        atr_m15 = float(compute_atr(mtf_data["M15"], 14).iloc[-1])
        effective_atr = max(atr_m15 * 1.35, pip_size * 8.0)

        recent_low_m15 = float(mtf_data["M15"]["low"].iloc[-12:].min())
        recent_high_m15 = float(mtf_data["M15"]["high"].iloc[-12:].max())

        if (
            is_range_mr
            and target_sl_override is not None
            and target_tp_override is not None
            and abs(entry_price - float(target_sl_override)) > pip_size * 2.0
        ):
            stop_loss = engine.normalize_price(symbol, float(target_sl_override))
            actual_sl_dist = abs(entry_price - stop_loss)
            take_profit_1 = engine.normalize_price(symbol, float(target_tp_override))
            take_profit_2 = take_profit_1
        else:
            if proposed_side == "BUY":
                struct_sl = min(recent_low_m15 - atr_m15 * 0.25, entry_price - effective_atr)
                sl_dist = min(abs(entry_price - struct_sl), atr_m15 * 2.2)
                sl_dist = max(sl_dist, pip_size * 6.0)
                stop_loss = engine.normalize_price(symbol, entry_price - sl_dist)
            else:
                struct_sl = max(recent_high_m15 + atr_m15 * 0.25, entry_price + effective_atr)
                sl_dist = min(abs(struct_sl - entry_price), atr_m15 * 2.2)
                sl_dist = max(sl_dist, pip_size * 6.0)
                stop_loss = engine.normalize_price(symbol, entry_price + sl_dist)

            actual_sl_dist = abs(entry_price - stop_loss)

            # 3. Calcular Take Profit 1 y Take Profit 2
            tp1_mult = max(eff_min_rr, 1.2 if is_range_mr else 2.1)
            tp2_mult = max(eff_min_rr + 0.4, 1.6 if is_range_mr else 3.0)
            if proposed_side == "BUY":
                take_profit_1 = engine.normalize_price(symbol, entry_price + actual_sl_dist * tp1_mult)
                take_profit_2 = engine.normalize_price(symbol, entry_price + actual_sl_dist * tp2_mult)
            else:
                take_profit_1 = engine.normalize_price(symbol, entry_price - actual_sl_dist * tp1_mult)
                take_profit_2 = engine.normalize_price(symbol, entry_price - actual_sl_dist * tp2_mult)

        sl_pips = round(actual_sl_dist / pip_size, 1)
        tp1_pips = round(abs(take_profit_1 - entry_price) / pip_size, 1)
        tp2_pips = round(abs(take_profit_2 - entry_price) / pip_size, 1)
        rr_tp1 = round(abs(take_profit_1 - entry_price) / actual_sl_dist, 2) if actual_sl_dist > 0 else 0.0
        rr_tp2 = round(abs(take_profit_2 - entry_price) / actual_sl_dist, 2) if actual_sl_dist > 0 else 0.0

        # 4. Cálculo Matemático Exacto de Lotaje sobre Capital Vivo min(Balance, Equity)
        from learning_engine import clean_symbol
        from prop_firm_eleven_agents import load_guide_config

        balance = float(account_info.get("balance", 10000.0)) or 10000.0
        equity = float(account_info.get("equity", balance)) or balance
        live_capital = min(balance, equity)
        risk_usd_target = live_capital * (risk_pct / 100.0)

        tick_value = float(specs["trade_tick_value"])
        tick_size = float(specs["trade_tick_size"]) if specs["trade_tick_size"] > 0 else point
        ticks_in_sl = actual_sl_dist / tick_size if tick_size > 0 else 1.0
        loss_per_one_lot = ticks_in_sl * tick_value

        if loss_per_one_lot > 0:
            raw_lots = risk_usd_target / loss_per_one_lot
        else:
            raw_lots = specs["volume_min"]

        calculated_lots = engine.normalize_volume(symbol, raw_lots)
        exact_risk_usd = round(calculated_lots * loss_per_one_lot, 2)
        potential_tp1_usd = round(exact_risk_usd * rr_tp1, 2)
        potential_tp2_usd = round(exact_risk_usd * rr_tp2, 2)

        # 5. Evaluar Filtros de Veto Institucional
        veto_reasons: List[str] = []

        # a) Filtro de Spread en Vivo (normalizado sin sufijo de bróker)
        spread_pts = int(specs["spread_points"])
        clean_sym = clean_symbol(symbol)
        max_spread = self.MAX_SPREAD_POINTS_BY_SYMBOL.get(clean_sym, 45)
        if spread_pts > max_spread:
            veto_reasons.append(
                f"Spread actual excesivo ({spread_pts} pts > máximo permitido {max_spread} pts para {clean_sym})."
            )

        # b) Filtro de Ratio Riesgo/Beneficio (adaptado a Range MR o ORB)
        if rr_tp1 < eff_min_rr - 0.01:
            veto_reasons.append(f"Ratio R:R insuficiente ({rr_tp1:.2f} < mínimo exigido 1:{eff_min_rr:.2f}).")

        # b2) Guardia ADX para motor lateral VWAP Mean Reversion
        if setup_u == "VWAP_RANGE_MR" and adx_hint is not None and float(adx_hint) >= 25.0:
            veto_reasons.append(
                f"ADX ({float(adx_hint):.1f} >= 25.0) indica tendencia activa; reversión lateral deshabilitada."
            )

        # b3) Filtro Anti-Trampa Bollinger + Mecha M15 (evita vender en rebote desde banda inferior o comprar en caída desde banda superior)
        if not is_range_mr and "M15" in mtf_data and len(mtf_data["M15"]) >= 25:
            df15_r = mtf_data["M15"]
            c15_r = df15_r["close"].astype(float)
            bb15_u, bb15_m, bb15_l, _ = compute_bollinger(c15_r, 20, 2.0)
            bar_c15 = df15_r.iloc[-2]
            bar_p15 = df15_r.iloc[-3]
            rng_p15 = max(float(bar_p15["high"] - bar_p15["low"]), 1e-9)
            rng_c15 = max(float(bar_c15["high"] - bar_c15["low"]), 1e-9)
            lw_p15 = max(0.0, min(float(bar_p15["open"]), float(bar_p15["close"])) - float(bar_p15["low"])) / rng_p15
            uw_p15 = max(0.0, float(bar_p15["high"]) - max(float(bar_p15["open"]), float(bar_p15["close"]))) / rng_p15
            lw_c15 = max(0.0, min(float(bar_c15["open"]), float(bar_c15["close"])) - float(bar_c15["low"])) / rng_c15
            uw_c15 = max(0.0, float(bar_c15["high"]) - max(float(bar_c15["open"]), float(bar_c15["close"]))) / rng_c15
            bull_c15 = float(bar_c15["close"]) > float(bar_c15["open"])
            bear_c15 = float(bar_c15["close"]) < float(bar_c15["open"])
            if (
                proposed_side == "SELL"
                and float(bar_p15["low"]) <= float(bb15_l.iloc[-3])
                and lw_p15 >= 0.30
                and bull_c15
                and uw_c15 < 0.25
                and float(bar_c15["close"]) < float(bb15_m.iloc[-2])
            ):
                veto_reasons.append(
                    "Trampa Bollinger M15: rebote alcista activo desde banda inferior sin mecha superior de rechazo."
                )
            elif (
                proposed_side == "BUY"
                and float(bar_p15["high"]) >= float(bb15_u.iloc[-3])
                and uw_p15 >= 0.30
                and bear_c15
                and lw_c15 < 0.25
                and float(bar_c15["close"]) > float(bb15_m.iloc[-2])
            ):
                veto_reasons.append(
                    "Trampa Bollinger M15: rechazo bajista activo desde banda superior sin mecha inferior de rechazo."
                )

        # c) Control de Drawdown Flotante / Diario
        floating_dd_pct = max(0.0, ((balance - equity) / balance) * 100.0) if balance > 0 else 0.0
        daily_dd_ok = floating_dd_pct < max_daily_dd_pct
        if not daily_dd_ok:
            veto_reasons.append(
                f"Drawdown flotante actual ({floating_dd_pct:.2f}%) supera el límite diario institucional ({max_daily_dd_pct:.1f}%)."
            )

        # d) Control de Exposición Correlacionada en USD / Misma Divisa (desbloqueo BE+ + filtro gemelos europeos)
        proposed_usd_dir = MT5ExecutionEngine.get_usd_currency_direction(symbol, proposed_side)
        active_book = list(open_positions or []) + list(pending_orders or [])
        unprotected_book = [
            item for item in active_book if not bool(item.get("is_at_break_even", False))
        ]
        euro_twins = {"EURUSD", "GBPUSD"}
        same_dir_items: List[Dict[str, Any]] = []
        if proposed_usd_dir != "NEUTRAL":
            for item in unprotected_book:
                item_dir = MT5ExecutionEngine.get_usd_currency_direction(
                    str(item.get("symbol", "")),
                    str(item.get("side", "")),
                )
                if item_dir == proposed_usd_dir:
                    same_dir_items.append(item)
        usd_same_dir_count = len(same_dir_items)
        euro_twin_conflict = (
            proposed_usd_dir != "NEUTRAL"
            and clean_sym in euro_twins
            and any(clean_symbol(str(item.get("symbol", ""))) in euro_twins for item in same_dir_items)
        )
        _cfg_mode = str(load_guide_config(balance, equity).get("account_mode", "PROP_FIRM")).upper()
        max_usd_same_dir = 1 if live_capital < 250.0 else (2 if _cfg_mode == "PROP_FIRM" else 2)
        if euro_twin_conflict:
            exposure_ok = False
            veto_reasons.append(
                f"Correlación europea en USD ({proposed_usd_dir}): gemelo EUR/GBP ({clean_sym}) ya activo sin Break-Even+."
            )
        else:
            exposure_ok = True if proposed_usd_dir == "NEUTRAL" else (usd_same_dir_count < max_usd_same_dir)
            if not exposure_ok:
                veto_reasons.append(
                    f"Sobreexposición correlacionada en USD ({proposed_usd_dir}): ya existen "
                    f"{usd_same_dir_count}/{max_usd_same_dir} exposiciones sin BE+ activas o pendientes."
                )

        # e) Bloqueo por calendario económico reportado por MacroSessionAgent
        for sig_out in prior_signals:
            if sig_out.agent_id == "agent_4_macro" and isinstance(sig_out.metrics, dict):
                if sig_out.metrics.get("economic_calendar_block"):
                    cal_msg = sig_out.metrics.get("economic_calendar_reason") or "Evento macroeconómico de alto impacto activo."
                    veto_reasons.append(cal_msg)
                break

        has_veto = len(veto_reasons) > 0
        approved = not has_veto
        final_signal: SignalType = (
            ("BULLISH" if proposed_side == "BUY" else "BEARISH") if approved else "NEUTRAL"
        )
        conf = 90.0 if approved else 35.0

        reasoning = (
            f"{'[APROBADO SIN VETO]' if approved else '[VETO EJERCIDO POR RISK MANAGER]'} | "
            f"Balance=${balance:,.2f}, Riesgo={risk_pct:.2f}% (${exact_risk_usd:,.2f}), "
            f"Lotaje Calculado={calculated_lots:.2f} lotes (TickVal=${tick_value:.4f}, TickSize={tick_size}). "
            f"SL={stop_loss} ({sl_pips} pips), TP1={take_profit_1} ({tp1_pips} pips, R:R 1:{rr_tp1}), "
            f"TP2={take_profit_2} ({tp2_pips} pips, R:R 1:{rr_tp2}). Spread en vivo={spread_pts}/{max_spread} pts."
        )
        if veto_reasons:
            reasoning += " Motivos de veto: " + " | ".join(veto_reasons)

        return RiskManagementOutput(
            symbol=symbol,
            signal=final_signal,
            confidence=conf,
            key_levels=debate_output.key_levels,
            approved=approved,
            veto=has_veto,
            veto_reasons=veto_reasons,
            proposed_side=proposed_side,
            entry_price=entry_price,
            stop_loss=stop_loss,
            take_profit_1=take_profit_1,
            take_profit_2=take_profit_2,
            sl_pips=sl_pips,
            tp1_pips=tp1_pips,
            tp2_pips=tp2_pips,
            rr_ratio_tp1=rr_tp1,
            rr_ratio_tp2=rr_tp2,
            calculated_lots=calculated_lots,
            risk_pct=risk_pct,
            risk_usd=exact_risk_usd,
            potential_profit_tp1_usd=potential_tp1_usd,
            potential_profit_tp2_usd=potential_tp2_usd,
            spread_points=spread_pts,
            max_allowed_spread_points=max_spread,
            currency_exposure_ok=exposure_ok,
            daily_drawdown_ok=daily_dd_ok,
            reasoning=reasoning,
        )


# =====================================================================
# AGENTE 7: DIRECTOR DE CARTERA Y EJECUCIÓN (PORTFOLIO MANAGER)
# =====================================================================

class PortfolioManagerAgent:
    """
    Agente 7 - Director de Cartera y Ejecución (Portfolio Manager):
    Pondera los votos de los 4 analistas, el debate dialéctico (Agente 5) y los parámetros
    del Gestor de Riesgo (Agente 6).
    Emite la decisión final ejecutable: BUY, SELL o WAIT, especificando Precio de Entrada,
    Stop Loss exacto, Take Profit 1, Take Profit 2 y Lotaje calculado.
    """

    name = "Agente 7 - Director de Cartera y Ejecución (Portfolio Manager)"
    agent_id = "agent_7_pm"

    def analyze(
        self,
        symbol: str,
        prior_signals: List[AgentSignalOutput],
        debate_output: DialecticalDebateOutput,
        risk_output: RiskManagementOutput,
        llm: LLMManager,
        setup_mode: str = "ORB",
    ) -> PortfolioManagerOutput:
        # Ponderación cuantitativa del comité (-100 a +100)
        weights = {
            "agent_1_smc": 0.28,
            "agent_2_mtf": 0.27,
            "agent_3_quant": 0.22,
            "agent_4_macro": 0.23,
        }
        weighted_sum = 0.0
        for sig in prior_signals:
            w = weights.get(sig.agent_id, 0.25)
            direction = 1.0 if sig.signal == "BULLISH" else (-1.0 if sig.signal == "BEARISH" else 0.0)
            weighted_sum += direction * sig.confidence * w

        debate_dir = 1.0 if debate_output.signal == "BULLISH" else (-1.0 if debate_output.signal == "BEARISH" else 0.0)
        consensus_score = round(weighted_sum * 0.75 + (debate_dir * debate_output.confidence) * 0.25, 2)
        setup_u = str(setup_mode).upper()
        is_range_mr = setup_u in ("VWAP_RANGE_MR", "BB_EMA_WICK")
        opposed_strongly = (
            (risk_output.proposed_side == "BUY" and consensus_score <= -45.0)
            or (risk_output.proposed_side == "SELL" and consensus_score >= 45.0)
        )

        # Detección determinista de conflicto extremo en ORB (persecución de pico contra Quant + Debate NEUTRAL)
        quant_sig = next((s for s in prior_signals if s.agent_id == "agent_3_quant"), None)
        quant_strong_against = False
        if quant_sig is not None and not is_range_mr:
            if risk_output.proposed_side == "BUY" and quant_sig.signal == "BEARISH" and float(quant_sig.confidence) >= 75.0:
                quant_strong_against = True
            elif risk_output.proposed_side == "SELL" and quant_sig.signal == "BULLISH" and float(quant_sig.confidence) >= 75.0:
                quant_strong_against = True
        orb_fakeout_conflict = (
            (not is_range_mr)
            and debate_output.signal == "NEUTRAL"
            and quant_strong_against
            and abs(consensus_score) < 35.0
        )
        orb_min_consensus = 25.0
        orb_consensus_ok = (
            (risk_output.proposed_side == "BUY" and consensus_score >= orb_min_consensus)
            or (risk_output.proposed_side == "SELL" and consensus_score <= -orb_min_consensus)
        )

        # Determinar decisión base antes del filtro de veto
        if risk_output.veto:
            base_decision: ActionType = "WAIT"
            base_signal: SignalType = "NEUTRAL"
            base_conf = 40.0
        elif is_range_mr:
            if opposed_strongly:
                base_decision = "WAIT"
                base_signal = "NEUTRAL"
                base_conf = 45.0
            else:
                base_decision = risk_output.proposed_side
                base_signal = "BULLISH" if base_decision == "BUY" else "BEARISH"
                base_conf = round(max(68.0, min(90.0, 82.0 - abs(consensus_score) * 0.18)), 1)
        elif orb_fakeout_conflict or not orb_consensus_ok:
            base_decision = "WAIT"
            base_signal = "NEUTRAL"
            base_conf = 50.0
        elif consensus_score >= orb_min_consensus:
            base_decision = "BUY"
            base_signal = "BULLISH"
            base_conf = min(95.0, 55.0 + abs(consensus_score) * 0.5)
        elif consensus_score <= -orb_min_consensus:
            base_decision = "SELL"
            base_signal = "BEARISH"
            base_conf = min(95.0, 55.0 + abs(consensus_score) * 0.5)
        else:
            base_decision = "WAIT"
            base_signal = "NEUTRAL"
            base_conf = 55.0

        summary_payload = {
            "symbol": symbol,
            "setup_mode": setup_u if is_range_mr else "ORB",
            "consensus_score": consensus_score,
            "analysts": [
                {"name": a.agent_name, "signal": a.signal, "confidence": a.confidence}
                for a in prior_signals
            ],
            "debate": {
                "signal": debate_output.signal,
                "confidence": debate_output.confidence,
                "bull_case": debate_output.bull_case,
                "bear_case": debate_output.bear_case,
            },
            "risk_manager": {
                "approved": risk_output.approved,
                "veto": risk_output.veto,
                "veto_reasons": risk_output.veto_reasons,
                "proposed_side": risk_output.proposed_side,
                "entry_price": risk_output.entry_price,
                "stop_loss": risk_output.stop_loss,
                "take_profit_1": risk_output.take_profit_1,
                "take_profit_2": risk_output.take_profit_2,
                "calculated_lots": risk_output.calculated_lots,
                "rr_ratio_tp1": risk_output.rr_ratio_tp1,
            },
        }

        range_rule = (
            " CONTEXTO RANGE MR (ADX<20): Las reversiones a Session VWAP operan en mercados laterales donde los indicadores tendenciales "
            "suelen estar neutros o levemente en contra; APRUEBA proposed_side si risk_manager.veto=false y no hay ruptura tendencial extrema (>|45|)."
            if is_range_mr
            else ""
        )
        system_prompt = (
            "Eres el Agente 7 - Director de Cartera y Ejecución (Portfolio Manager) de un AI Hedge Fund en MT5. "
            "Pondera los votos de los 4 analistas, el debate Bull vs. Bear y el dictamen del Gestor de Riesgo. "
            "REGLA ABSOLUTA: Si risk_manager.veto es true, tu decision DEBE ser 'WAIT'."
            + range_rule
            + " Responde en español en formato JSON."
        )
        user_prompt = (
            f"Expediente Completo del Comité para {symbol}:\n"
            f"{json.dumps(summary_payload, ensure_ascii=False, indent=2)}\n"
            "Emite decision (BUY, SELL o WAIT), signal (BULLISH, BEARISH o NEUTRAL), confidence y reasoning."
        )

        def _fallback(err: str) -> _LLMPortfolioResponse:
            if risk_output.veto:
                reason_txt = (
                    f"Operación bloqueada por veto del Risk Manager: {'; '.join(risk_output.veto_reasons)}. "
                    f"Se mantiene en WAIT hasta normalización."
                )
            elif base_decision in ("BUY", "SELL"):
                prefix = (
                    "Señal Bollinger + Mecha/Sweep Rechazo"
                    if setup_u == "BB_EMA_WICK"
                    else ("Señal Mean Reversion ADX<20" if is_range_mr else f"Consenso institucional {base_signal}")
                )
                reason_txt = (
                    f"{prefix} (Score {consensus_score:+.1f}). "
                    f"Ejecución autorizada {base_decision} {risk_output.calculated_lots:.2f} lotes en {symbol} @ {risk_output.entry_price} "
                    f"| SL={risk_output.stop_loss} | TP1={risk_output.take_profit_1} (1:{risk_output.rr_ratio_tp1}) "
                    f"| TP2={risk_output.take_profit_2} (1:{risk_output.rr_ratio_tp2})."
                )
            elif is_range_mr and opposed_strongly:
                reason_txt = (
                    f"Tendencia direccional extrema en contra (Score {consensus_score:+.1f}); se evita operar contra-tendencia en reversión."
                )
            else:
                reason_txt = (
                    f"Convicción neta insuficiente (Score {consensus_score:+.1f}) entre alcistas y bajistas. "
                    f"Se recomienda WAIT esperando ruptura de {debate_output.key_levels.resistance_1} o {debate_output.key_levels.support_1}."
                )
            return _LLMPortfolioResponse(
                decision=base_decision,
                signal=base_signal,
                confidence=round(base_conf, 1),
                reasoning=reason_txt,
            )

        res = llm.generate_structured(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            response_model=_LLMPortfolioResponse,
            fallback_factory=_fallback,
        )

        # Garantizar por código que el poder de veto del Agente 6 y el piso determinista de consenso ORB sean inquebrantables
        final_decision: ActionType = "WAIT" if risk_output.veto else res.decision
        final_signal: SignalType = "NEUTRAL" if risk_output.veto else res.signal
        final_reasoning: str = res.reasoning

        if not risk_output.veto and (not is_range_mr) and final_decision in ("BUY", "SELL"):
            if orb_fakeout_conflict:
                final_decision = "WAIT"
                final_signal = "NEUTRAL"
                final_reasoning = (
                    f"[CANDADO ANTI-FAKEOUT ORB] Debate NEUTRAL + Quant fuerte en contra ({quant_sig.confidence:.1f}%) "
                    f"con consenso insuficiente ({consensus_score:+.1f} < 35.0). Se bloquea persecución de extremo. "
                    + res.reasoning
                )
            elif not orb_consensus_ok:
                final_decision = "WAIT"
                final_signal = "NEUTRAL"
                final_reasoning = (
                    f"[CANDADO CONSENSO ORB] Score neto insuficiente ({consensus_score:+.1f}, mínimo exigido ±{orb_min_consensus:.0f} en {risk_output.proposed_side}). "
                    + res.reasoning
                )

        if not risk_output.veto and final_decision in ("BUY", "SELL"):
            # Asegurar coherencia entre la dirección de SL/TP calculada y la decisión final
            expected_decision: ActionType = risk_output.proposed_side
            if final_decision != expected_decision:
                final_decision = expected_decision
                final_signal = "BULLISH" if expected_decision == "BUY" else "BEARISH"

        return PortfolioManagerOutput(
            symbol=symbol,
            decision=final_decision,
            signal=final_signal,
            confidence=round(float(res.confidence), 1),
            key_levels=debate_output.key_levels,
            entry_price=risk_output.entry_price,
            stop_loss=risk_output.stop_loss,
            take_profit_1=risk_output.take_profit_1,
            take_profit_2=risk_output.take_profit_2,
            calculated_lots=risk_output.calculated_lots,
            rr_ratio=risk_output.rr_ratio_tp1,
            risk_usd=risk_output.risk_usd,
            vetoed_by_risk=risk_output.veto,
            consensus_score=consensus_score,
            reasoning=final_reasoning,
        )


# =====================================================================
# ORQUESTADOR DEL COMITÉ MULTI-AGENTE COMPLETO (7 AGENTES)
# =====================================================================

class MultiAgentCommitteeResult(BaseModel):
    symbol: str
    timestamp_utc: str
    agent_1_smc: AgentSignalOutput
    agent_2_mtf: AgentSignalOutput
    agent_3_quant: AgentSignalOutput
    agent_4_macro: AgentSignalOutput
    agent_5_debate: DialecticalDebateOutput
    agent_6_risk: RiskManagementOutput
    agent_7_portfolio: PortfolioManagerOutput
    llm_usage_totals: Dict[str, Any] = Field(default_factory=dict)


class MultiAgentTradingCommittee:
    """Orquesta secuencialmente los 7 agentes institucionales conectados a MetaTrader 5."""

    def __init__(
        self,
        engine: Optional[MT5ExecutionEngine] = None,
        llm: Optional[LLMManager] = None,
        risk_pct: float = 1.0,
        min_rr: float = 2.0,
    ) -> None:
        self.engine = engine or MT5ExecutionEngine()
        self.llm = llm or get_llm_manager()
        self.risk_pct = risk_pct
        self.min_rr = min_rr

        self.agent_1 = SMCInstitutionalAgent()
        self.agent_2 = MTFTechnicalAgent()
        self.agent_3 = QuantMedallionAgent()
        self.agent_4 = MacroSessionAgent()
        self.agent_5 = DialecticalDebateAgent()
        self.agent_6 = RiskManagementAgent()
        self.agent_7 = PortfolioManagerAgent()

    def run_cycle(
        self,
        symbol: str,
        on_agent_progress: Optional[Callable[[int, str, str, Any], None]] = None,
        setup_mode: str = "ORB",
        proposed_side_hint: Optional[str] = None,
        min_rr_override: Optional[float] = None,
        adx_hint: Optional[float] = None,
        target_sl_override: Optional[float] = None,
        target_tp_override: Optional[float] = None,
    ) -> MultiAgentCommitteeResult:
        """
        Ejecuta el ciclo completo de los 7 agentes sobre datos vivos de MT5.
        Permite notificar el progreso en vivo a la interfaz TUI mediante on_agent_progress.
        """
        resolved_sym = self.engine.resolve_symbol(symbol)
        specs = self.engine.get_symbol_specs(resolved_sym)
        mtf_data = self.engine.get_mtf_data(resolved_sym, count=220)
        dxy_info = self.engine.compute_synthetic_dxy()
        account_info = self.engine.get_account_summary()
        open_positions = self.engine.get_open_positions()
        pending_orders = self.engine.get_pending_orders() if hasattr(self.engine, "get_pending_orders") else []

        usage_totals: Dict[str, Any] = {
            "provider": str(getattr(self.llm, "provider", "") or ""),
            "model": str(getattr(self.llm, "resolved_model", "") or getattr(self.llm, "configured_model", "") or ""),
            "calls": 0,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "reasoning_tokens": 0,
            "total_tokens": 0,
            "cost_usd": 0.0,
            "has_cost": False,
            "latency_ms": 0.0,
        }

        def _reset_last_usage() -> None:
            if hasattr(self.llm, "last_usage"):
                self.llm.last_usage = {}

        def _accum_usage() -> None:
            u = getattr(self.llm, "last_usage", None)
            if not isinstance(u, dict) or not u:
                return
            pt = int(u.get("prompt_tokens") or 0)
            ct = int(u.get("completion_tokens") or 0)
            rt = int(u.get("reasoning_tokens") or 0)
            tt = int(u.get("total_tokens") or (pt + ct))
            lat = float(u.get("latency_ms") or 0.0)
            if tt <= 0 and pt <= 0 and ct <= 0 and u.get("cost_usd") is None:
                return
            usage_totals["calls"] += 1
            usage_totals["prompt_tokens"] += pt
            usage_totals["completion_tokens"] += ct
            usage_totals["reasoning_tokens"] += rt
            usage_totals["total_tokens"] += tt
            usage_totals["latency_ms"] = round(float(usage_totals["latency_ms"]) + lat, 1)
            if u.get("model"):
                usage_totals["model"] = str(u["model"])
            if u.get("provider"):
                usage_totals["provider"] = str(u["provider"])
            if u.get("cost_usd") is not None:
                try:
                    usage_totals["cost_usd"] = round(float(usage_totals["cost_usd"] or 0.0) + float(u["cost_usd"]), 8)
                    usage_totals["has_cost"] = True
                except Exception:
                    pass

        if on_agent_progress:
            on_agent_progress(1, self.agent_1.name, "working", None)
        _reset_last_usage()
        out_1 = self.agent_1.analyze(resolved_sym, mtf_data, specs, self.llm)
        _accum_usage()
        if on_agent_progress:
            on_agent_progress(1, self.agent_1.name, "done", out_1)

        if on_agent_progress:
            on_agent_progress(2, self.agent_2.name, "working", None)
        _reset_last_usage()
        out_2 = self.agent_2.analyze(resolved_sym, mtf_data, specs, self.llm)
        _accum_usage()
        if on_agent_progress:
            on_agent_progress(2, self.agent_2.name, "done", out_2)

        if on_agent_progress:
            on_agent_progress(3, self.agent_3.name, "working", None)
        _reset_last_usage()
        out_3 = self.agent_3.analyze(resolved_sym, mtf_data, specs, self.llm)
        _accum_usage()
        if on_agent_progress:
            on_agent_progress(3, self.agent_3.name, "done", out_3)

        if on_agent_progress:
            on_agent_progress(4, self.agent_4.name, "working", None)
        _reset_last_usage()
        out_4 = self.agent_4.analyze(resolved_sym, mtf_data, specs, dxy_info, self.llm)
        _accum_usage()
        if on_agent_progress:
            on_agent_progress(4, self.agent_4.name, "done", out_4)

        prior_signals = [out_1, out_2, out_3, out_4]

        if on_agent_progress:
            on_agent_progress(5, self.agent_5.name, "working", None)
        _reset_last_usage()
        out_5 = self.agent_5.analyze(resolved_sym, prior_signals, specs, self.llm)
        _accum_usage()
        if on_agent_progress:
            on_agent_progress(5, self.agent_5.name, "done", out_5)

        if on_agent_progress:
            on_agent_progress(6, self.agent_6.name, "working", None)
        out_6 = self.agent_6.analyze(
            symbol=resolved_sym,
            mtf_data=mtf_data,
            specs=specs,
            account_info=account_info,
            open_positions=open_positions,
            prior_signals=prior_signals,
            debate_output=out_5,
            engine=self.engine,
            risk_pct=self.risk_pct,
            min_rr=self.min_rr,
            pending_orders=pending_orders,
            setup_mode=setup_mode,
            proposed_side_hint=proposed_side_hint,
            min_rr_override=min_rr_override,
            adx_hint=adx_hint,
            target_sl_override=target_sl_override,
            target_tp_override=target_tp_override,
        )
        if on_agent_progress:
            on_agent_progress(6, self.agent_6.name, "done", out_6)

        if on_agent_progress:
            on_agent_progress(7, self.agent_7.name, "working", None)
        _reset_last_usage()
        out_7 = self.agent_7.analyze(
            symbol=resolved_sym,
            prior_signals=prior_signals,
            debate_output=out_5,
            risk_output=out_6,
            llm=self.llm,
            setup_mode=setup_mode,
        )
        _accum_usage()
        if on_agent_progress:
            on_agent_progress(7, self.agent_7.name, "done", out_7)

        if not usage_totals["has_cost"]:
            usage_totals["cost_usd"] = None

        return MultiAgentCommitteeResult(
            symbol=resolved_sym,
            timestamp_utc=datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            agent_1_smc=out_1,
            agent_2_mtf=out_2,
            agent_3_quant=out_3,
            agent_4_macro=out_4,
            agent_5_debate=out_5,
            agent_6_risk=out_6,
            agent_7_portfolio=out_7,
            llm_usage_totals=usage_totals,
        )
