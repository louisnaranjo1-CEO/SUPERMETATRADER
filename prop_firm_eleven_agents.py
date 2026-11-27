"""
SISTEMA INTEGRAL DE LA GUÍA "CÓMO EXPRIMIR A LAS CASAS DE FONDEO 2K AL MES" (RobotEdge Rocket Camp)
+ SUITE DE 11 AGENTES (`Jakeschincariol/day-trader-skill`) ADAPTADA NATIVAMENTE A METATRADER 5 (IC MARKETS).

Incluye:
1. Motor Matemático de Casas de Fondeo (`PropFirmExpectancyEngine`):
   - Fórmula de la Ruina del Jugador (Gambler's Ruin): P = B / (G + B)
   - Simulador Monte Carlo de 10,000 cuentas para Drawdown Estático, Trailing EOD e Intradía
   - Regla de Consistencia (50% máx por día con margen de seguridad del 3.3% -> tope diario 46.7%)
   - Daily Loss Limit (DLL), Días Mínimos Operados (3 días) y Las 3 Fases del Dinero (Evaluación -> Colchón $2,100 -> Retiros $2,000)
2. Indicadores de Contexto en M5 (Páginas 62-63 de la Guía):
   - Session VWAP ("El precio justo del día")
   - EMA 300 en M5 ("La marea de fondo")
3. Los 11 Agentes Oficiales encadenados mediante el directorio `trader/` y conectados a MT5 en vivo:
   - Agente 01 (`/trader-scanner`)     : Escáner M5 ORB (Opening Range Breakout 15m) + Setups D1 + VWAP + EMA 300
   - Agente 02 (`/trader-news`)        : Monitor de Noticias, Catalizadores y Eventos Macro en vivo
   - Agente 03 (`/trader-entry`)       : Detector de Gatillo vela a vela en M5 (ORB / Nivel / Ventana Horaria)
   - Agente 04 (`/trader-exit`)        : Planificador mecánico de Stop Loss, Target (R múltiplos) y cierre horario `flat_by` (15:55)
   - Agente 05 (`/trader-timemachine`) : Máquina del Tiempo con 10,000 simulaciones Monte Carlo (`seed=19`) sobre velas M5 reales de MT5
   - Agente 06 (`/trader-budget`)      : Calculadora exacta de lotaje en MT5 según los Dólares ($) que el usuario elija arriesgar por trade
   - Agente 07 (`/trader-risk`)        : Guardaespaldas de Drawdown, DLL y Consistencia con veredicto `PASS` o `BLOCK` y huella SHA-256
   - Agente 08 (`/trader-broker`)      : Constructor de Ticket MT5, pre-validación `mt5.order_check()` y envío `mt5.order_send()`
   - Agente 09 (`/trader-alerts`)      : Guardián de Posiciones Abiertas (Break-Even +1R, Tope de Consistencia Diario y Cierre `flat_by` 15:55)
   - Agente 10 (`/trader-analyst`)     : Auditor de Esperanza Matemática, progreso de las 3 Fases y síntesis ejecutiva con Gemini IA
   - Agente 11 (`/trader-pelosi`)      : Desactivado en loop autónomo (0 llamadas MT5/H1; no consumido por Agentes 01–10)
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import os
import threading
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, Final, List, Optional, Tuple
from zoneinfo import ZoneInfo

import MetaTrader5 as mt5
import numpy as np
import pandas as pd
from pydantic import BaseModel, Field

from llm_manager import LLMManager, get_llm_manager
from mt5_execution_engine import MT5ExecutionEngine, WATCHLIST_SYMBOLS, get_shared_mt5_engine
from learning_engine import (
    CONFIG_FILE_LOCK,
    MT5_GLOBAL_LOCK,
    PROP_FIRM_RISK_PCT_LOCK,
    clean_symbol as canonical_symbol,
    detect_prop_firm_tier,
    get_account_badge,
    get_learning_engine,
    is_real_trade_close_deal,
    update_json_atomic,
    write_json_atomic_durable,
)
from strategy_spec import (
    CASE_PROFILES,
    MIN_SCALED_EXIT_FINAL_RR,
    STRATEGY_VERSION,
    apply_optimized_tp_to_plan,
    compute_differentiated_sl_tp_plan,
    compute_full_mtf_indicators,
    estimate_commission_in_price,
)

try:
    from economic_calendar import (
        get_dst_session_open_hours_utc,
        get_dst_session_profile,
        get_economic_calendar,
        get_nyse_cash_open_window_utc,
        get_regime_detector,
        is_symbol_allowed_in_dst_window,
        is_us_index_symbol,
    )
except Exception:
    get_dst_session_open_hours_utc = None
    get_dst_session_profile = None
    get_economic_calendar = None
    get_nyse_cash_open_window_utc = None
    get_regime_detector = None
    is_symbol_allowed_in_dst_window = None
    is_us_index_symbol = None

try:
    from htf_context_memory import get_htf_cache
except Exception:
    get_htf_cache = None

try:
    from index_alpha_strategies import (
        detect_us100_ib30_retest_signal,
        detect_us_moc_last30_fade_signal,
        is_us100_symbol,
        is_us500_symbol,
    )
except Exception:
    detect_us100_ib30_retest_signal = None
    detect_us_moc_last30_fade_signal = None
    is_us100_symbol = None
    is_us500_symbol = None

# Directorio de estado compartido entre los 11 agentes
TRADER_DIR = Path(__file__).resolve().parent / "trader"
STATE_DIR = TRADER_DIR / "state"
TRADER_DIR.mkdir(parents=True, exist_ok=True)
STATE_DIR.mkdir(parents=True, exist_ok=True)

CONFIG_PATH = TRADER_DIR / "config.json"
WATCHLIST_PATH = TRADER_DIR / "watchlist.json"
ENTRY_PATH = TRADER_DIR / "entry.json"
PLAN_PATH = TRADER_DIR / "plan.json"
TIMEMACHINE_PATH = TRADER_DIR / "timemachine.json"
ORDERS_PATH = TRADER_DIR / "orders.json"
ALERTS_PATH = TRADER_DIR / "alerts.json"
METRICS_PATH = TRADER_DIR / "metrics.json"
RISK_STATE_PATH = STATE_DIR / "risk.json"
BROKER_STATE_PATH = STATE_DIR / "broker.json"
NEWS_STATE_PATH = STATE_DIR / "news.json"
PELOSI_STATE_PATH = STATE_DIR / "pelosi.json"
ALERTS_STATE_PATH = STATE_DIR / "alerts.json"
SERVER_DAY_STATE_PATH = STATE_DIR / "server_day_state.json"
OPEN_TICKETS_STATE_PATH = STATE_DIR / "open_tickets_state.json"


# =====================================================================
# UTILIDADES JSON Y RELOJ DE NUEVA YORK / VENEZUELA (UTC-4)
# =====================================================================

def write_json_atomic(path: Path, data: Any) -> None:
    write_json_atomic_durable(path, data)


def read_json_safe(path: Path, default: Any = None) -> Any:
    target = Path(path)
    if str(target.name).lower() == "config.json":
        with CONFIG_FILE_LOCK:
            if not target.exists():
                return default
            try:
                with open(target, "r", encoding="utf-8") as fh:
                    return json.load(fh)
            except Exception:
                return default
    if not target.exists():
        return default
    try:
        with open(target, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return default


def get_friday_cutoff_status(
    now_ven: dt.datetime,
    cfg: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Evalúa el corte de viernes sincronizado con `friday_cutoff_vnz` y horario DST real de NY:
    - Verano (EDT, UTC-4): mercado FX cierra 17:00 VNZ -> ventana cierre hasta 17:15 VNZ.
    - Invierno (EST, UTC-5): mercado FX cierra 18:00 VNZ -> ventana cierre hasta 18:15 VNZ.
    """
    c = cfg or {}
    raw_cut = str(c.get("friday_cutoff_vnz", "15:00") or "15:00").strip()
    cutoff_h = 15.0
    try:
        parts = raw_cut.split(":")
        cutoff_h = int(parts[0]) + (int(parts[1]) / 60.0 if len(parts) > 1 else 0.0)
        if not (10.0 <= cutoff_h <= 17.5):
            cutoff_h = 15.0
    except Exception:
        cutoff_h = 15.0

    is_us_dst = False
    try:
        now_utc = (now_ven + dt.timedelta(hours=4)).replace(tzinfo=dt.timezone.utc)
        if get_dst_session_profile is not None:
            prof = get_dst_session_profile(now_utc)
            is_us_dst = int(prof.get("ny_offset_h", -5)) == -4
    except Exception:
        is_us_dst = False

    market_close_vnz = 17.25 if is_us_dst else 18.25
    cur_h = now_ven.hour + now_ven.minute / 60.0
    is_friday = now_ven.weekday() == 4
    return {
        "is_friday": is_friday,
        "cutoff_hhmm": f"{int(cutoff_h):02d}:{int(round((cutoff_h % 1) * 60)):02d}",
        "cutoff_hour_vnz": cutoff_h,
        "close_end_vnz": market_close_vnz,
        "is_us_dst": is_us_dst,
        "is_entry_cutoff": is_friday and (cur_h >= cutoff_h),
        "is_close_window": is_friday and (cutoff_h <= cur_h < market_close_vnz),
    }


def get_daily_prerollover_status(
    now_ven: dt.datetime,
    cfg: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Evalúa la ventana de gestión selectiva pre-rollover (Lun–Jue) sincronizada con DST de NY:
    - Cuando `flat_by` es `"15:55"` (5 min antes del cierre cash de Wall Street 16:00 NY) y `use_dynamic_dst_sessions=True`:
      * Verano (EDT, UTC-4): `15:55–16:05` VNZ.
      * Invierno (EST, UTC-5): `16:55–17:05` VNZ (evita cerrar FX 1h antes de tiempo o interferir con US_MOC_LAST30_FADE 16:25–16:40 VNZ).
    - Si el usuario configura un `flat_by` distinto de `"15:55"` o desactiva `use_dynamic_dst_sessions`, usa la hora VNZ literal.
    """
    c = cfg or {}
    raw_flat = str(c.get("flat_by", "15:55") or "15:55").strip()
    base_m = 15 * 60 + 55
    try:
        parts = raw_flat.split(":")
        h_p = int(parts[0])
        m_p = int(parts[1]) if len(parts) > 1 else 0
        if 0 <= h_p <= 23 and 0 <= m_p <= 59:
            base_m = h_p * 60 + m_p
    except Exception:
        base_m = 15 * 60 + 55

    use_dst = bool(c.get("use_dynamic_dst_sessions", True))
    is_us_dst = True
    try:
        now_utc = (now_ven + dt.timedelta(hours=4)).replace(tzinfo=dt.timezone.utc)
        if get_dst_session_profile is not None:
            prof = get_dst_session_profile(now_utc)
            is_us_dst = int(prof.get("ny_offset_h", -5)) == -4
    except Exception:
        is_us_dst = True

    eff_m = base_m
    if use_dst and raw_flat == "15:55" and (not is_us_dst):
        eff_m = 16 * 60 + 55

    end_m = eff_m + 10
    eff_hhmm = f"{(eff_m // 60) % 24:02d}:{eff_m % 60:02d}"
    cur_m = now_ven.hour * 60 + now_ven.minute
    is_mon_thu = now_ven.weekday() < 4
    return {
        "effective_hhmm": eff_hhmm,
        "is_us_dst": is_us_dst,
        "is_daily_prerollover": is_mon_thu and (eff_m <= cur_m <= end_m),
    }


def get_venezuela_now() -> dt.datetime:
    """Hora actual en Venezuela (UTC-4), que coincide con el horario de mercado de Nueva York (EDT)."""
    return dt.datetime.now(dt.timezone.utc).replace(tzinfo=None) - dt.timedelta(hours=4)


def order_fingerprint(order: Dict[str, Any]) -> str:
    """Huella criptográfica SHA-256 idéntica a la arquitectura de trader-risk / trader-broker."""
    core_keys = ("symbol", "side", "volume", "type", "entry", "sl", "tp", "max_loss_usd")
    core = {k: order.get(k) for k in core_keys if k in order and order.get(k) is not None}
    blob = json.dumps(core, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


# =====================================================================
# CONFIGURACIÓN PERSISTENTE DEL SISTEMA (`trader/config.json`)
# =====================================================================

DEFAULT_GUIDE_CONFIG: Dict[str, Any] = {
    # Perfil For Traders Classic (2-Step) $15K -> $100K -> $300K y slot multi-instancia:
    "active_account_slot": "FOR_TRADERS",  # "FOR_TRADERS" (Prop Firm) | "DERIV" (Personal)
    "account_mode": "PROP_FIRM",           # "PROP_FIRM" | "PERSONAL"
    "account_profile": "FOR_TRADERS_CLASSIC_2STEP",
    "prop_firm_phase": 1,                  # 1 (+8.0%) | 2 (+5.0%)
    "starting_balance_usd": 15000.0,
    "profit_target_usd": 1200.0,           # 8.0% Fase 1 ($1,200 en $15K) | 5.0% Fase 2
    "max_drawdown_usd": 1200.0,            # 8.0% Pérdida máxima estática ($1,200 en $15K)
    "drawdown_type": "STATIC",
    "daily_loss_limit_usd": 300.0,         # Disyuntor interno -2.00% ($300 en $15K; límite oficial 4%)
    "daily_loss_limit_pct": 2.0,
    "max_daily_losses": 3,
    "use_fixed_usd_risk": False,           # False = 0.50% dinámico sobre capital vivo min(balance, equity)
    "risk_per_trade_pct": 0.50,            # Candado duro Prop Firm: 0.50%
    "risk_per_trade_usd": 75.0,
    "enable_learning": True,
    "max_single_trade_risk_pct": 7.5,
    "consistency_rule_pct": 50.0,
    "consistency_safety_margin_pct": 3.3,
    "min_trading_days": 3,
    "buffer_target_usd": 600.0,
    "payout_target_usd": 1000.0,
    # Reglas operativas de los 11 Agentes (v3.0 Diferenciado & Salidas Escalonadas):
    "strategy_version": STRATEGY_VERSION,
    "min_reward_risk": 1.25,
    "default_target_r": 2.0,
    "stop_rule": "differentiated-atr-m15",
    "min_structural_sl_pips": 0.0,         # Dinámico por 10x costes + alpha*ATR_M15 (sin piso fijo 12p)
    "max_trades_per_day": 6,               # Candado duro: máx. 6 trades/día
    "max_open_positions": 3,               # Máx. 3 simultáneas (hasta 2 FX descorrelacionados + 1 Bucket Índice US)
    "require_stop": True,
    "enable_daily_loss_limit": True,
    "enable_drawdown_limit": True,
    "enable_consistency_rule": False,      # For Traders Classic 2-Step no impone consistencia 50%
    "min_timemachine_p_target": 15.0,
    "min_timemachine_avg_r": 0.05,         # E[R] positivo estricto (prohibido entrar con esperanza negativa)
    "no_entries_before": "00:00",
    "no_entries_after": "23:30",
    "enforce_entry_cutoff": False,
    "flat_by": "15:55",                    # Manejo selectivo pre-rollover (no cierra ganadores >= +1.0R o parcial cobrado)
    "enable_flat_by": True,
    "allow_24_5_killzones": False,
    "session_open_hours_only": True,
    "strict_session_open_orb": True,
    "enable_range_strategy": True,
    "enable_bb_ema_wick": False,           # Desactivado por auditoría 60k M5 (PF 0.76-0.81 base; reversible por flag)
    "enable_us100_ib30_retest": True,      # Dalton IB30 Breakout + Retest en US100 (10:00-12:30 NY · veto shock 08:30)
    "enable_us_moc_last30_fade": True,     # US MOC Last-30m Reversal en US500/US100 (15:25-15:55 NY · cierre reloj 15:55 NY)
    "macro_fail_closed_prop_firm": True,   # Fail-closed Prop Firm: bloquea entradas si el calendario macro no está disponible
    "macro_post_shock_cooldown_minutes": 90,  # Cooldown post-shock Tier-1 USD (CPI/NFP/FOMC) en EURUSD/USDJPY/US100
    "use_dynamic_dst_sessions": True,
    "enable_scaled_exits": True,           # Salida escalonada 50% TP1 + BE puro + Runner TP2 + Trailing M15
    "break_even_trigger_r": 1.45,          # BE puro de respaldo si volumen no es divisible (sin recorte oculto 0.65x)
    "enable_trailing_stop": True,          # Trailing estructural del runner 50%
    "commission_per_lot_rt_usd": 3.0,
    "commission_charged_per_side": False,  # FTTrading-Server cobra 100% round-trip en ENTRY_IN ($0 en ENTRY_OUT)
    "paper": False,
    "broker": "mt5_for_traders",
    "order_execution_type": "MARKET",
    "cooldown_minutes_after_close": 45,
    "watchlist_symbols": list(WATCHLIST_SYMBOLS),
    "limit_order_expiration_hours": 2,
    "bot_paused": False,
}


def load_guide_config(
    account_balance: Optional[float] = None,
    account_equity: Optional[float] = None,
) -> Dict[str, Any]:
    with CONFIG_FILE_LOCK:
        cfg = dict(DEFAULT_GUIDE_CONFIG)
        saved = read_json_safe(CONFIG_PATH, {})
        if isinstance(saved, dict):
            cfg.update(saved)

        before_structural = json.dumps(
            {k: v for k, v in cfg.items() if k != "risk_per_trade_usd"},
            sort_keys=True,
        )
        account_mode = str(cfg.get("account_mode", "PROP_FIRM")).upper()
        ephemeral_risk_usd: Optional[float] = None

        if account_mode == "PROP_FIRM":
            # Candados duros de fondeo (Riesgo fijo 0.50% constante incluso tras rachas perdedoras)
            cfg["strategy_version"] = STRATEGY_VERSION
            cfg["use_fixed_usd_risk"] = False
            cfg["risk_per_trade_pct"] = PROP_FIRM_RISK_PCT_LOCK
            cfg["max_trades_per_day"] = 6
            cfg["daily_loss_limit_pct"] = 2.0
            cfg["max_daily_losses"] = 3
            cfg["enable_daily_loss_limit"] = True
            cfg["enable_drawdown_limit"] = True
            cfg["drawdown_type"] = "STATIC"
            cfg["enable_scaled_exits"] = bool(cfg.get("enable_scaled_exits", True))
            cfg["enable_trailing_stop"] = bool(cfg.get("enable_trailing_stop", True))
            if float(cfg.get("min_timemachine_avg_r", 0.05)) < 0.0:
                cfg["min_timemachine_avg_r"] = 0.05
            be_val = cfg.get("break_even_trigger_r")
            if be_val is not None:
                be_f = float(be_val)
                if be_f <= 0.0:
                    cfg["break_even_trigger_r"] = 0.0
                elif abs(be_f - 0.8) < 0.05:
                    cfg["break_even_trigger_r"] = 0.8
                elif abs(be_f - 1.0) < 0.05:
                    cfg["break_even_trigger_r"] = 1.0
                elif abs(be_f - 1.2) < 0.05:
                    cfg["break_even_trigger_r"] = 1.2
                elif abs(be_f - 1.45) < 0.04:
                    cfg["break_even_trigger_r"] = 1.45
                elif abs(be_f - 1.5) < 0.05:
                    cfg["break_even_trigger_r"] = 1.5
                else:
                    cfg["break_even_trigger_r"] = 1.45
            else:
                cfg["break_even_trigger_r"] = 1.45

            wl = cfg.get("watchlist_symbols")
            if isinstance(wl, list) and wl:
                cfg["watchlist_symbols"] = list(dict.fromkeys(canonical_symbol(s) for s in wl if str(s).strip()))
            else:
                cfg["watchlist_symbols"] = list(WATCHLIST_SYMBOLS)

            if account_balance and account_balance >= 2500.0:
                bal = round(float(account_balance), 2)
                eq = round(float(account_equity if (account_equity and account_equity > 0) else bal), 2)
                live_cap = min(bal, eq)
                detected_tier = detect_prop_firm_tier(bal)
                old_start = float(cfg.get("starting_balance_usd", 0.0))
                if old_start <= 0 or abs(detected_tier - old_start) > (old_start * 0.25):
                    cfg["starting_balance_usd"] = detected_tier
                start_bal = float(cfg.get("starting_balance_usd", detected_tier))
                phase_num = int(cfg.get("prop_firm_phase", 1) or 1)
                target_pct = 8.0 if phase_num == 1 else 5.0
                cfg["profit_target_usd"] = round(start_bal * (target_pct / 100.0), 2)
                cfg["max_drawdown_usd"] = round(start_bal * 0.08, 2)
                cfg["daily_loss_limit_usd"] = round(start_bal * 0.02, 2)
                # Calcular risk_per_trade_usd SOLO en memoria: NUNCA reescribir config.json por cambios de equity flotante (evita Lost Update de /stop)
                ephemeral_risk_usd = round(live_cap * (PROP_FIRM_RISK_PCT_LOCK / 100.0), 2)
        elif account_balance and account_balance > 0:
            bal = round(float(account_balance), 2)
            eq = round(float(account_equity if (account_equity and account_equity > 0) else bal), 2)
            live_cap = min(bal, eq)
            old_start = float(cfg.get("starting_balance_usd", 0.0))
            if old_start <= 0 or abs(bal - old_start) > (old_start * 0.40) or bal > old_start:
                cfg["starting_balance_usd"] = bal if (old_start <= 0 or abs(bal - old_start) > (old_start * 0.40)) else max(old_start, bal)
                ref_b = float(cfg["starting_balance_usd"])
                cfg["profit_target_usd"] = max(6.0, round(ref_b * 0.06, 2))
                cfg["max_drawdown_usd"] = max(4.0, round(ref_b * 0.04, 2))
                cfg["daily_loss_limit_usd"] = max(3.0, round(ref_b * 0.03, 2))
                if not cfg.get("use_fixed_usd_risk", False):
                    pct = float(cfg.get("risk_per_trade_pct", 2.0))
                    ephemeral_risk_usd = round(max(0.50, live_cap * (pct / 100.0)), 2)

        after_structural = json.dumps(
            {k: v for k, v in cfg.items() if k != "risk_per_trade_usd"},
            sort_keys=True,
        )
        if after_structural != before_structural:
            write_json_atomic(CONFIG_PATH, cfg)

        if ephemeral_risk_usd is not None:
            cfg["risk_per_trade_usd"] = ephemeral_risk_usd
        return cfg


def save_guide_config(cfg: Dict[str, Any]) -> None:
    with CONFIG_FILE_LOCK:
        write_json_atomic(CONFIG_PATH, cfg)


def update_guide_config(mutator: Callable[[Dict[str, Any]], Any]) -> Dict[str, Any]:
    """Actualiza trader/config.json de forma transaccional y atómica bajo CONFIG_FILE_LOCK."""
    return update_json_atomic(CONFIG_PATH, mutator, default=dict(DEFAULT_GUIDE_CONFIG))


# =====================================================================
# SECCIONES 2, 3 Y 5 DE LA GUÍA: MOTOR MATEMÁTICO DE CASAS DE FONDEO
# =====================================================================

class PropFirmExpectancyEngine:
    """
    Implementa todas las fórmulas matemáticas y simulaciones Monte Carlo de la guía:
    - Ruina del Jugador (Gambler's Ruin): P = B / (G + B)
    - Impacto de Drawdown Estático vs. Trailing EOD vs. Intraday Trailing
    - Regla de Consistencia (50% con margen de seguridad 3.3% -> 46.7% máx diario)
    - Las 3 Fases del Dinero (Evaluación -> Colchón + Primer Retiro -> Retiros Siguientes)
    """

    PRESETS: Dict[str, Dict[str, Any]] = {
        "LUCID_50K_GUIA": {
            "name": "LUCID 50K (Caso de Estudio Oficial de la Guía - Pág. 28)",
            "starting_balance_usd": 50000.0,
            "profit_target_usd": 3000.0,      # 6%
            "max_drawdown_usd": 2000.0,       # 4%
            "drawdown_type": "TRAILING_EOD",
            "daily_loss_limit_usd": 1200.0,
            "consistency_rule_pct": 50.0,
            "consistency_safety_margin_pct": 3.3,
            "min_trading_days": 3,
            "buffer_target_usd": 2100.0,
            "payout_target_usd": 2000.0,
            "eval_cost_usd": 100.0,
        },
        "FUNDEDNEXT_FTMO_MT5_50K": {
            "name": "FundedNext / FTMO 50K en MetaTrader 5 (Disponible en Venezuela)",
            "starting_balance_usd": 50000.0,
            "profit_target_usd": 3000.0,      # 6%
            "max_drawdown_usd": 2500.0,       # 5% Estático/Balance
            "drawdown_type": "STATIC",
            "daily_loss_limit_usd": 1250.0,   # 2.5% DLL
            "consistency_rule_pct": 50.0,
            "consistency_safety_margin_pct": 3.3,
            "min_trading_days": 3,
            "buffer_target_usd": 2100.0,
            "payout_target_usd": 2000.0,
            "eval_cost_usd": 150.0,
        },
    }

    @staticmethod
    def calculate_gamblers_ruin_static(target_g: float, drawdown_b: float) -> float:
        """
        Fórmula de la Ruina del Jugador (Pág. 16 de la guía):
            P(éxito) = B / (G + B)
        Donde B = distancia al drawdown (colchón de pérdida) y G = objetivo de ganancia.
        """
        if target_g <= 0 or drawdown_b <= 0:
            return 0.0
        return (drawdown_b / (target_g + drawdown_b)) * 100.0

    @staticmethod
    def calculate_intraday_trailing_approx(target_g: float, drawdown_d: float) -> float:
        """
        Fórmula de aproximación para Trailing Intradía (Pág. 20 de la guía):
            P(éxito) ≈ e^(-G / D)
        """
        if target_g <= 0 or drawdown_d <= 0:
            return 0.0
        return math.exp(-target_g / drawdown_d) * 100.0

    @classmethod
    def calculate_consistency_daily_cap(
        cls,
        profit_target_usd: float,
        consistency_pct: float = 50.0,
        safety_margin_pct: float = 3.3,
    ) -> Dict[str, float]:
        """
        Calcula el tope máximo de ganancia en un solo día según la Regla de Consistencia (Pág. 24 y 28).
        En la guía: Consistencia 50% menos margen de seguridad del 3.3% = 46.7% del objetivo por día.
        En LUCID 50K ($3,000 target): tope estricto = $1,500; tope con margen seguro = $1,400/día.
        """
        strict_cap = profit_target_usd * (consistency_pct / 100.0)
        safe_pct = max(10.0, consistency_pct - safety_margin_pct)
        safe_cap = profit_target_usd * (safe_pct / 100.0)
        return {
            "strict_daily_profit_cap_usd": round(strict_cap, 2),
            "safe_daily_profit_cap_usd": round(safe_cap, 2),
            "effective_daily_pct": round(safe_pct, 2),
        }

    @classmethod
    def run_prop_firm_monte_carlo(
        cls,
        profit_target_usd: float = 3000.0,
        max_drawdown_usd: float = 2000.0,
        daily_loss_limit_usd: float = 1200.0,
        risk_per_trade_usd: float = 250.0,
        reward_risk_ratio: float = 2.0,
        win_rate_pct: float = 40.0,
        consistency_pct: float = 50.0,
        safety_margin_pct: float = 3.3,
        n_simulations: int = 10000,
        seed: int = 19,
    ) -> Dict[str, Any]:
        """
        Simula 10,000 cuentas completas bajo los 3 tipos de Drawdown de la guía (Págs. 19-36):
        1. Drawdown Estático (la línea nunca sube)
        2. Drawdown Trailing EOD (sube solo al cierre del día si hay nuevo pico)
        3. Drawdown Trailing Intradía (sube tick a tick con cada ganancia flotante/cerrada)
        """
        rng = np.random.default_rng(seed)
        win_prob = max(0.01, min(0.99, win_rate_pct / 100.0))
        win_usd = risk_per_trade_usd * reward_risk_ratio
        loss_usd = risk_per_trade_usd
        cons = cls.calculate_consistency_daily_cap(profit_target_usd, consistency_pct, safety_margin_pct)
        daily_profit_cap = cons["safe_daily_profit_cap_usd"]

        def _simulate_mode(mode: str) -> Tuple[float, float]:
            passed = 0
            total_days_on_pass = 0
            max_days = 60
            trades_per_day = 3

            for _ in range(n_simulations):
                equity = 0.0
                peak_eod = 0.0
                peak_intraday = 0.0
                dd_floor = -max_drawdown_usd
                days_used = 0
                account_alive = True
                account_won = False

                for _day in range(max_days):
                    days_used += 1
                    daily_pnl = 0.0

                    for _t in range(trades_per_day):
                        is_win = rng.random() < win_prob
                        pnl = win_usd if is_win else -loss_usd

                        # Respetar tope diario de consistencia (46.7% del target)
                        if daily_pnl + pnl > daily_profit_cap:
                            pnl = max(0.0, daily_profit_cap - daily_pnl)

                        # Respetar Daily Loss Limit (DLL)
                        if daily_pnl + pnl <= -daily_loss_limit_usd:
                            pnl = -daily_loss_limit_usd - daily_pnl
                            daily_pnl += pnl
                            equity += pnl
                            break

                        daily_pnl += pnl
                        equity += pnl

                        if mode == "INTRADAY_TRAILING":
                            if equity > peak_intraday:
                                peak_intraday = equity
                                dd_floor = min(0.0, peak_intraday - max_drawdown_usd)

                        if equity <= dd_floor:
                            account_alive = False
                            break
                        if equity >= profit_target_usd and days_used >= 3:
                            account_won = True
                            break

                        # Si ya tocó el tope de consistencia del día, parar por hoy
                        if daily_pnl >= daily_profit_cap * 0.98:
                            break

                    if not account_alive or account_won:
                        break

                    if mode == "TRAILING_EOD":
                        if equity > peak_eod:
                            peak_eod = equity
                            dd_floor = min(0.0, peak_eod - max_drawdown_usd)
                        if equity <= dd_floor:
                            account_alive = False
                            break

                if account_won:
                    passed += 1
                    total_days_on_pass += days_used

            pass_rate = (passed / n_simulations) * 100.0
            avg_days = (total_days_on_pass / passed) if passed > 0 else 0.0
            return round(pass_rate, 2), round(avg_days, 1)

        p_static_theory = cls.calculate_gamblers_ruin_static(profit_target_usd, max_drawdown_usd)
        p_intraday_theory = cls.calculate_intraday_trailing_approx(profit_target_usd, max_drawdown_usd)

        static_rate, static_days = _simulate_mode("STATIC")
        eod_rate, eod_days = _simulate_mode("TRAILING_EOD")
        intra_rate, intra_days = _simulate_mode("INTRADAY_TRAILING")

        # Esperanza matemática por trade: E = (P_win * Gain) - (P_loss * Loss)
        ev_per_trade_usd = (win_prob * win_usd) - ((1.0 - win_prob) * loss_usd)
        ev_per_trade_r = (win_prob * reward_risk_ratio) - (1.0 - win_prob)

        return {
            "n_simulations": n_simulations,
            "gamblers_ruin_random_walk_static_pct": round(p_static_theory, 2),
            "intraday_trailing_random_walk_approx_pct": round(p_intraday_theory, 2),
            "simulated_pass_rate_static_pct": static_rate,
            "simulated_pass_rate_trailing_eod_pct": eod_rate,
            "simulated_pass_rate_intraday_pct": intra_rate,
            "avg_days_to_pass_eod": eod_days,
            "avg_days_to_pass_static": static_days,
            "avg_days_to_pass_intraday": intra_days,
            "ev_per_trade_usd": round(ev_per_trade_usd, 2),
            "ev_per_trade_r": round(ev_per_trade_r, 3),
            "daily_consistency_safe_cap_usd": daily_profit_cap,
            "three_phases_plan": {
                "phase_1_evaluation_target_usd": profit_target_usd,
                "phase_2_buffer_plus_first_payout_usd": round(max_drawdown_usd * 1.05 + profit_target_usd * 0.67, 2),
                "phase_3_recurring_payout_usd": round(profit_target_usd * 0.67, 2),
            },
        }


# =====================================================================
# PÁGINAS 62-63 DE LA GUÍA: INDICADORES DE CONTEXTO EN M5 (VWAP + EMA 300)
# =====================================================================

def compute_m5_vwap_and_ema300(
    df_m5: pd.DataFrame,
    df_m15: Optional[pd.DataFrame] = None,
) -> Dict[str, Any]:
    """
    Calcula los indicadores de contexto institucional en M5 y M15:
    1. Session VWAP ("El precio justo del día") y EMA 300 en M5 ("La marea de fondo").
    2. Ecosistema Bollinger (20, 2.0) + EMA 50 / EMA 200 (M15/M5) + RSI(14) + Análisis de Mechas de Rechazo.
    """
    if df_m5 is None or len(df_m5) < 10:
        return {
            "vwap": 0.0,
            "ema_300": 0.0,
            "ema_50_m5": 0.0,
            "ema_200_m5": 0.0,
            "ema_50_m15": 0.0,
            "ema_200_m15": 0.0,
            "ema_50_200_bias": "NEUTRAL",
            "bb_upper": 0.0,
            "bb_mid": 0.0,
            "bb_lower": 0.0,
            "bb_percent_b": 0.5,
            "bb_upper_m15": 0.0,
            "bb_mid_m15": 0.0,
            "bb_lower_m15": 0.0,
            "bb_percent_b_m15": 0.5,
            "max_bb_percent_b_m15": 0.5,
            "min_bb_percent_b_m15": 0.5,
            "rsi_14_m5": 50.0,
            "rsi_14_m15": 50.0,
            "upper_wick_ratio": 0.0,
            "lower_wick_ratio": 0.0,
            "has_upper_wick_rejection": False,
            "has_lower_wick_rejection": False,
            "bouncing_from_lower_bb": False,
            "dropping_from_upper_bb": False,
            "m15_hl_compression": False,
            "m15_lh_compression": False,
            "price_vs_vwap": "NEUTRAL",
            "price_vs_ema300": "NEUTRAL",
            "institutional_tide": "NEUTRAL",
        }

    df = df_m5.copy()
    close_m5 = df["close"].astype(float)
    last_close = float(close_m5.iloc[-1])

    # 1. EMA 300, EMA 50 y EMA 200 en M5
    ema_300_val = float(close_m5.ewm(span=300, adjust=False).mean().iloc[-1])
    ema_50_m5 = float(close_m5.ewm(span=50, adjust=False).mean().iloc[-1])
    ema_200_m5 = float(close_m5.ewm(span=200, adjust=False).mean().iloc[-1])

    # 2. Session VWAP ("El precio justo del día")
    df["date_only"] = df["time"].dt.date
    latest_date = df["date_only"].iloc[-1]
    session_df = df[df["date_only"] == latest_date].copy()
    if len(session_df) < 3:
        session_df = df.tail(48).copy()

    typical_price = (session_df["high"] + session_df["low"] + session_df["close"]) / 3.0
    vol = session_df["tick_volume"].replace(0, 1).astype(float)
    cum_pv = (typical_price * vol).cumsum()
    cum_vol = vol.cumsum()
    vwap_val = float((cum_pv / cum_vol).iloc[-1])

    # 3. Bandas de Bollinger (20, 2.0) + RSI(14) en M5
    bb_mid_s = close_m5.rolling(20, min_periods=5).mean()
    bb_std_s = close_m5.rolling(20, min_periods=5).std(ddof=0).fillna(0.0)
    bb_u_s = bb_mid_s + 2.0 * bb_std_s
    bb_l_s = bb_mid_s - 2.0 * bb_std_s
    bb_upper = float(bb_u_s.iloc[-1])
    bb_mid = float(bb_mid_s.iloc[-1])
    bb_lower = float(bb_l_s.iloc[-1])
    bb_pct_b = round((last_close - bb_lower) / max(bb_upper - bb_lower, 1e-9), 3)

    d_m5 = close_m5.diff()
    g_m5 = d_m5.clip(lower=0.0).ewm(alpha=1.0 / 14.0, adjust=False).mean()
    l_m5 = (-d_m5.clip(upper=0.0)).ewm(alpha=1.0 / 14.0, adjust=False).mean().replace(0.0, np.nan)
    rsi_14_m5 = float((100.0 - (100.0 / (1.0 + (g_m5 / l_m5)))).fillna(50.0).iloc[-1])

    # 4. Ecosistema M15: EMA 50, EMA 200, Bollinger (20, 2.0), RSI(14)
    df15 = df_m15.copy() if (df_m15 is not None and len(df_m15) >= 30) else None
    if df15 is None:
        try:
            tmp = df.copy()
            tmp["time"] = pd.to_datetime(tmp["time"])
            df15 = (
                tmp.set_index("time")
                .resample("15min")
                .agg({"open": "first", "high": "max", "low": "min", "close": "last", "tick_volume": "sum"})
                .dropna()
                .reset_index()
            )
        except Exception:
            df15 = df
    if df15 is None or len(df15) < 20:
        df15 = df

    close_15 = df15["close"].astype(float)
    last_15 = float(close_15.iloc[-1])
    ema_50_m15 = float(close_15.ewm(span=50, adjust=False).mean().iloc[-1])
    ema_200_m15 = float(close_15.ewm(span=200, adjust=False).mean().iloc[-1])
    ema_50_200_bias = "BULLISH" if ema_50_m15 > ema_200_m15 else ("BEARISH" if ema_50_m15 < ema_200_m15 else "NEUTRAL")

    bb15_mid_s = close_15.rolling(20, min_periods=5).mean()
    bb15_std_s = close_15.rolling(20, min_periods=5).std(ddof=0).fillna(0.0)
    bb15_u_s = bb15_mid_s + 2.0 * bb15_std_s
    bb15_l_s = bb15_mid_s - 2.0 * bb15_std_s
    bb_upper_m15 = float(bb15_u_s.iloc[-1])
    bb_mid_m15 = float(bb15_mid_s.iloc[-1])
    bb_lower_m15 = float(bb15_l_s.iloc[-1])
    bb_pct_b_m15 = round((last_15 - bb_lower_m15) / max(bb_upper_m15 - bb_lower_m15, 1e-9), 3)
    hi_15 = df15["high"].astype(float)
    lo_15 = df15["low"].astype(float)
    bw15_last = max(float(bb15_u_s.iloc[-1] - bb15_l_s.iloc[-1]), 1e-9)
    bw15_prev = max(float(bb15_u_s.iloc[-2] - bb15_l_s.iloc[-2]), 1e-9) if len(df15) >= 2 else bw15_last
    max_bb_pct_b_m15 = round(
        max(
            float((hi_15.iloc[-1] - bb15_l_s.iloc[-1]) / bw15_last),
            float((hi_15.iloc[-2] - bb15_l_s.iloc[-2]) / bw15_prev) if len(df15) >= 2 else 0.5,
        ),
        3,
    )
    min_bb_pct_b_m15 = round(
        min(
            float((lo_15.iloc[-1] - bb15_l_s.iloc[-1]) / bw15_last),
            float((lo_15.iloc[-2] - bb15_l_s.iloc[-2]) / bw15_prev) if len(df15) >= 2 else 0.5,
        ),
        3,
    )

    d_15 = close_15.diff()
    g_15 = d_15.clip(lower=0.0).ewm(alpha=1.0 / 14.0, adjust=False).mean()
    l_15 = (-d_15.clip(upper=0.0)).ewm(alpha=1.0 / 14.0, adjust=False).mean().replace(0.0, np.nan)
    rsi_14_m15 = float((100.0 - (100.0 / (1.0 + (g_15 / l_15)))).fillna(50.0).iloc[-1])

    # 5. Análisis de Mechas de Rechazo y Rebote desde Bandas de Bollinger (velas cerradas M5)
    def _wick_metrics(row: pd.Series) -> Tuple[float, float, bool, bool]:
        o_px = float(row["open"])
        c_px = float(row["close"])
        h_px = float(row["high"])
        l_px = float(row["low"])
        rng = max(h_px - l_px, 1e-9)
        u_w = max(0.0, h_px - max(o_px, c_px)) / rng
        l_w = max(0.0, min(o_px, c_px) - l_px) / rng
        return round(u_w, 3), round(l_w, 3), c_px > o_px, c_px < o_px

    u_wick_c, l_wick_c, is_bull_c, is_bear_c = _wick_metrics(df.iloc[-2])
    u_wick_p, l_wick_p, _, _ = _wick_metrics(df.iloc[-3])
    bb_mid_c = float(bb_mid_s.iloc[-2])
    high_c = float(df["high"].iloc[-2])
    low_c = float(df["low"].iloc[-2])
    high_p = float(df["high"].iloc[-3])
    low_p = float(df["low"].iloc[-3])
    close_c = float(close_m5.iloc[-2])
    close_p = float(close_m5.iloc[-3])

    recent_hi_16 = float(df["high"].iloc[-18:-2].max()) if len(df) >= 18 else high_c
    recent_lo_16 = float(df["low"].iloc[-18:-2].min()) if len(df) >= 18 else low_c
    rng_c = max(high_c - low_c, 1e-9)
    rng_p = max(high_p - low_p, 1e-9)
    open_c = float(df["open"].iloc[-2])
    open_p = float(df["open"].iloc[-3])

    m15_hl_compression = False
    m15_lh_compression = False
    if len(df15) >= 4:
        l1_15, l2_15, l3_15 = float(lo_15.iloc[-4]), float(lo_15.iloc[-3]), float(lo_15.iloc[-2])
        h1_15, h2_15, h3_15 = float(hi_15.iloc[-4]), float(hi_15.iloc[-3]), float(hi_15.iloc[-2])
        c2_15, c3_15 = float(close_15.iloc[-3]), float(close_15.iloc[-2])
        mid2_15 = float(bb15_mid_s.iloc[-3])
        mid3_15 = float(bb15_mid_s.iloc[-2])
        if pd.notna(mid2_15) and pd.notna(mid3_15):
            m15_hl_compression = bool((l1_15 < l2_15 < l3_15) and (c2_15 >= mid2_15) and (c3_15 >= mid3_15))
            m15_lh_compression = bool((h1_15 > h2_15 > h3_15) and (c2_15 <= mid2_15) and (c3_15 <= mid3_15))

    pinbar_top = (
        (high_c >= bb_mid_c)
        and (u_wick_c >= 0.45)
        and (close_c <= open_c)
        and ((close_c - low_c) / rng_c <= 0.45)
        and (not m15_hl_compression)
        and (last_close <= max(high_c, high_p))
    )
    micro_choch_top = (
        (high_c >= recent_hi_16 or high_p >= recent_hi_16)
        and is_bear_c
        and ((open_c - close_c) >= 0.35 * max(rng_c, rng_p))
        and (close_c <= (open_p + low_p) / 2.0)
        and (close_c <= low_p or not m15_hl_compression)
        and (last_close <= max(high_c, high_p))
    )
    pinbar_bot = (
        (low_c <= bb_mid_c)
        and (l_wick_c >= 0.45)
        and (close_c >= open_c)
        and ((high_c - close_c) / rng_c <= 0.45)
        and (not m15_lh_compression)
        and (last_close >= min(low_c, low_p))
    )
    micro_choch_bot = (
        (low_c <= recent_lo_16 or low_p <= recent_lo_16)
        and is_bull_c
        and ((close_c - open_c) >= 0.35 * max(rng_c, rng_p))
        and (close_c >= (open_p + high_p) / 2.0)
        and (close_c >= high_p or not m15_lh_compression)
        and (last_close >= min(low_c, low_p))
    )
    has_upper_wick_rejection = bool(pinbar_top or micro_choch_top)
    has_lower_wick_rejection = bool(pinbar_bot or micro_choch_bot)

    touched_lower_recently = False
    touched_upper_recently = False
    start_w = max(0, len(df) - 5)
    for idx in range(start_w, len(df) - 1):
        uw_i, lw_i, _, _ = _wick_metrics(df.iloc[idx])
        bw_i = max(float(bb_u_s.iloc[idx] - bb_l_s.iloc[idx]), 1e-9)
        if float(df["low"].iloc[idx]) <= float(bb_l_s.iloc[idx]) + 0.15 * bw_i and (
            lw_i >= 0.22 or float(df["low"].iloc[idx]) <= float(bb_l_s.iloc[idx])
        ):
            touched_lower_recently = True
        if float(df["high"].iloc[idx]) >= float(bb_u_s.iloc[idx]) - 0.15 * bw_i and (
            uw_i >= 0.22 or float(df["high"].iloc[idx]) >= float(bb_u_s.iloc[idx])
        ):
            touched_upper_recently = True

    bouncing_from_lower_bb = bool(
        touched_lower_recently and is_bull_c and (not has_upper_wick_rejection) and (bb_pct_b < 0.72)
    )
    dropping_from_upper_bb = bool(
        touched_upper_recently and is_bear_c and (not has_lower_wick_rejection) and (bb_pct_b > 0.28)
    )

    above_vwap = last_close >= vwap_val
    above_ema300 = last_close >= ema_300_val

    if above_vwap and above_ema300:
        tide = "BULLISH_CONFLUENCE (Precio > VWAP y > EMA300)"
    elif not above_vwap and not above_ema300:
        tide = "BEARISH_CONFLUENCE (Precio < VWAP y < EMA300)"
    elif above_vwap and not above_ema300:
        tide = "PULLBACK_ALCISTA (Precio > VWAP pero bajo EMA300)"
    else:
        tide = "PULLBACK_BAJISTA (Precio < VWAP pero sobre EMA300)"

    return {
        "vwap": round(vwap_val, 6),
        "ema_300": round(ema_300_val, 6),
        "ema_50_m5": round(ema_50_m5, 6),
        "ema_200_m5": round(ema_200_m5, 6),
        "ema_50_m15": round(ema_50_m15, 6),
        "ema_200_m15": round(ema_200_m15, 6),
        "ema_50_200_bias": ema_50_200_bias,
        "bb_upper": round(bb_upper, 6),
        "bb_mid": round(bb_mid, 6),
        "bb_lower": round(bb_lower, 6),
        "bb_percent_b": bb_pct_b,
        "bb_upper_m15": round(bb_upper_m15, 6),
        "bb_mid_m15": round(bb_mid_m15, 6),
        "bb_lower_m15": round(bb_lower_m15, 6),
        "bb_percent_b_m15": bb_pct_b_m15,
        "max_bb_percent_b_m15": max_bb_pct_b_m15,
        "min_bb_percent_b_m15": min_bb_pct_b_m15,
        "rsi_14_m5": round(rsi_14_m5, 1),
        "rsi_14_m15": round(rsi_14_m15, 1),
        "upper_wick_ratio": u_wick_c,
        "lower_wick_ratio": l_wick_c,
        "has_upper_wick_rejection": has_upper_wick_rejection,
        "has_lower_wick_rejection": has_lower_wick_rejection,
        "bouncing_from_lower_bb": bouncing_from_lower_bb,
        "dropping_from_upper_bb": dropping_from_upper_bb,
        "m15_hl_compression": m15_hl_compression,
        "m15_lh_compression": m15_lh_compression,
        "last_close": round(last_close, 6),
        "price_vs_vwap": "ABOVE" if above_vwap else "BELOW",
        "price_vs_ema300": "ABOVE" if above_ema300 else "BELOW",
        "institutional_tide": tide,
    }


# =====================================================================
# LOS 11 AGENTES OFICIALES (`Jakeschincariol/day-trader-skill` + MT5 LIVE)
# =====================================================================

class Agent01_TraderScanner:
    """
    Agente 01 (`/trader-scanner`):
    Escanea todos los símbolos de MT5 en milisegundos buscando:
    - ORB (Opening Range Breakout) de las primeras 3 velas de 5 minutos (15 min) de la sesión activa (Londres, NY o Tokio)
    - Setups diarios (`breakout_20d`, `bull_flag`, `reclaim_ma20`, `oversold_bounce`)
    - Contexto de Session VWAP + EMA 300 en M5 (Págs. 62-63 de la guía)
    Escribe `trader/watchlist.json`.
    """

    name = "Agente 01 (/trader-scanner · ORB 15m + VWAP + EMA300)"

    @staticmethod
    def _find_active_session_orb(
        df_m5: pd.DataFrame,
        strict_session_open: bool = True,
        anchor_hours_utc: Tuple[int, ...] = (13, 14, 7, 8, 0),
        pip_size: Optional[float] = None,
        atr_m15: Optional[float] = None,
        symbol: str = "",
        ref_utc: Optional[dt.datetime] = None,
        srv_now: Optional[dt.datetime] = None,
    ) -> Dict[str, Any]:
        """
        Determina el Opening Range (primeros 15 minutos = 3 velas M5) de la sesión institucional más reciente
        respetando la prioridad horaria ajustada dinámicamente por DST (NY -> Euro/Londres -> Tokio 00:00).
        Para índices US (US100/US500/US30) ancla estrictamente en la apertura cash de NYSE (09:30 AM NY).
        Guardia Fail-Closed: si la sesión activa tiene < 4 velas M5 (ORB en formación), devuelve
        `orb_ready=False` y JAMÁS retrocede a medianoche (`00:00`) ni a una sesión anterior.
        """
        df = df_m5.copy()
        df["date_only"] = df["time"].dt.date
        latest_date = df["date_only"].iloc[-1]
        day_bars = df[df["date_only"] == latest_date].reset_index(drop=True)

        if len(day_bars) < 4:
            # Si acaba de empezar el día en el servidor, tomar el bloque de sesión reciente (últimas 36 velas M5 = 3h)
            day_bars = df.tail(36).reset_index(drop=True)

        now_u_ref = (ref_utc or dt.datetime.now(dt.timezone.utc)).replace(tzinfo=None)
        srv_offset_h: Optional[int] = None
        if srv_now is not None:
            try:
                srv_ref_dt = pd.to_datetime(srv_now).to_pydatetime().replace(tzinfo=None)
                diff_srv_h = round((srv_ref_dt - now_u_ref).total_seconds() / 3600.0)
                if -5 <= diff_srv_h <= 5:
                    srv_offset_h = int(diff_srv_h)
            except Exception:
                srv_offset_h = None
        if srv_offset_h is None:
            try:
                last_bar_dt = pd.to_datetime(df["time"].iloc[-1]).to_pydatetime().replace(tzinfo=None)
                diff_sec = (last_bar_dt - now_u_ref).total_seconds()
                diff_h = round(diff_sec / 3600.0)
                if -5 <= diff_h <= 5:
                    srv_offset_h = int(diff_h)
                elif abs(diff_sec) <= 72 * 3600 and get_dst_session_profile is not None:
                    # Fin de semana / hueco de mercado en servidor NY-close (FTTrading: EET=+2 invierno / EEST=+3 verano)
                    ny_off_fb = int(get_dst_session_profile(ref_utc).get("ny_offset_h", -5))
                    srv_offset_h = ny_off_fb + 7
                else:
                    # Dataset histórico sin reloj de servidor: asumir UTC (offset 0)
                    srv_offset_h = 0
            except Exception:
                srv_offset_h = 0

        anchor_idx = 0
        orb_ready = False
        is_us_idx = bool(is_us_index_symbol is not None and is_us_index_symbol(symbol))
        if is_us_idx and get_nyse_cash_open_window_utc is not None:
            nyse_w = get_nyse_cash_open_window_utc(ref_utc)
            ny_open_h_utc = int(nyse_w["open_hour_utc"])
            ny_open_m_utc = int(nyse_w["open_minute_utc"])
            srv_ny_h = (ny_open_h_utc + srv_offset_h) % 24
            ny_open_srv_min = srv_ny_h * 60 + ny_open_m_utc
            bar_mins = day_bars["time"].dt.hour * 60 + day_bars["time"].dt.minute
            matches = day_bars.index[
                (bar_mins >= ny_open_srv_min) & (bar_mins <= ny_open_srv_min + 5)
            ].tolist()
            if matches:
                anchor_idx = matches[0]
                orb_ready = (len(day_bars) - anchor_idx) >= 4
            else:
                orb_ready = False
        else:
            matched_session = False
            for target_hour in anchor_hours_utc:
                srv_target_hour = (target_hour + srv_offset_h) % 24
                matches = day_bars.index[day_bars["time"].dt.hour == srv_target_hour].tolist()
                if matches:
                    matched_session = True
                    anchor_idx = matches[0]
                    # Si la sesión más reciente ya imprimió su primera vela pero tiene < 4 velas M5,
                    # NO retroceder a una sesión previa (Londres/medianoche): esperar formación del ORB 15m.
                    orb_ready = (len(day_bars) - anchor_idx) >= 4
                    break
            if not matched_session:
                orb_ready = (not strict_session_open) and (len(day_bars) >= 4)

        if orb_ready:
            orb_slice = day_bars.iloc[anchor_idx : anchor_idx + 3]
            after_slice = day_bars.iloc[anchor_idx + 3 :]
        else:
            orb_slice = day_bars.iloc[anchor_idx : min(anchor_idx + 3, len(day_bars))]
            if orb_slice.empty:
                orb_slice = day_bars.tail(3)
            after_slice = day_bars.iloc[0:0]

        or_high = float(orb_slice["high"].max())
        or_low = float(orb_slice["low"].min())
        or_mid = (or_high + or_low) / 2.0
        or_range = max(or_high - or_low, 1e-9)

        last_bar = day_bars.iloc[-1]
        last_close = float(last_bar["close"])
        last_time = str(last_bar["time"])

        # Solo anclar en t-60m cuando strict_session_open=False (modo legado; en walk-forward destruía PF a 0.71)
        if orb_ready and (not strict_session_open) and abs(last_close - or_mid) > (or_range * 3.5) and len(day_bars) >= 12:
            recent_anchor = len(day_bars) - 12
            orb_slice = day_bars.iloc[recent_anchor : recent_anchor + 3]
            after_slice = day_bars.iloc[recent_anchor + 3 :]
            or_high = float(orb_slice["high"].max())
            or_low = float(orb_slice["low"].min())
            or_mid = (or_high + or_low) / 2.0
            or_range = max(or_high - or_low, 1e-9)

        # Volumen relativo (RVOL) comparando contra la media de 20 velas M5
        vol_mean = float(df["tick_volume"].tail(40).mean()) or 1.0
        vol_recent = float(day_bars["tick_volume"].tail(3).mean()) or 1.0
        rvol = round(vol_recent / vol_mean, 2)

        # Detectar si rompió por arriba (LONG) o por abajo (SHORT) o si está cerca del nivel
        trigger_side = "NONE"
        setup_type = "orb_watch" if orb_ready else "orb_forming_waiting_15m"
        distance_to_break = 0.0

        if len(after_slice) >= 2:
            # CRÍTICO (arquitectura vela cerrada M5): excluir SIEMPRE la vela viva en formación (`iloc[-1]`)
            # al evaluar rupturas y retesteos confirmados. Durante los primeros 5 min post-ORB (`len == 1`)
            # aún no existe ninguna vela M5 cerrada posterior al rango -> prohibido disparar.
            closed_after = after_slice.iloc[:-1]
            prev_close = closed_after["close"].shift(1)
            above_mask = closed_after["close"] > or_high
            below_mask = closed_after["close"] < or_low
            closed_above = closed_after[above_mask]
            closed_below = closed_after[below_mask]

            cross_above = closed_after[above_mask & (prev_close.fillna(or_high) <= or_high)]
            cross_below = closed_after[below_mask & (prev_close.fillna(or_low) >= or_low)]

            # Medir antigüedad de la ruptura cerrada más reciente (`[-1]`, evita quedar congelado en el primer toque del día)
            total_closed = len(closed_after)
            last_above_idx = cross_above.index[-1] if len(cross_above) > 0 else (closed_above.index[0] if len(closed_above) > 0 else None)
            last_below_idx = cross_below.index[-1] if len(cross_below) > 0 else (closed_below.index[0] if len(closed_below) > 0 else None)
            bars_since_above = (total_closed - closed_after.index.get_loc(last_above_idx)) if last_above_idx is not None else 999
            bars_since_below = (total_closed - closed_after.index.get_loc(last_below_idx)) if last_below_idx is not None else 999

            closed_bar = closed_after.iloc[-1]
            closed_close = float(closed_bar["close"])
            closed_open = float(closed_bar["open"])
            closed_high = float(closed_bar["high"])
            closed_low = float(closed_bar["low"])
            closed_rng = max(closed_high - closed_low, 1e-9)
            closed_uw = max(0.0, closed_high - max(closed_open, closed_close)) / closed_rng
            closed_lw = max(0.0, min(closed_open, closed_close) - closed_low) / closed_rng
            closed_bull = closed_close > closed_open
            closed_bear = closed_close < closed_open

            prev_closed_bar = closed_after.iloc[-2] if len(closed_after) >= 2 else closed_bar
            prev_bull = (len(closed_after) >= 2) and (float(prev_closed_bar["close"]) > float(prev_closed_bar["open"]))
            prev_bear = (len(closed_after) >= 2) and (float(prev_closed_bar["close"]) < float(prev_closed_bar["open"]))

            # Distancia del precio actual al nivel roto
            dist_to_high = abs(last_close - or_high)
            dist_to_low = abs(last_close - or_low)

            # Sobre-extensión invariante a escala (Forex, JPY, Oro e Índices): > max(0.90×OR, 0.85×ATR_M15)
            pip_est = float(pip_size) if (pip_size and pip_size > 0) else (0.01 if float(or_high) > 20.0 else 0.0001)
            if atr_m15 and atr_m15 > 0:
                max_chase_dist = max(or_range * 0.90, float(atr_m15) * 0.85)
            else:
                max_chase_dist = max(or_range * 1.0, pip_est * 8.0)
            is_overextended_long = (last_close > or_high) and (dist_to_high > max_chase_dist)
            is_overextended_short = (last_close < or_low) and (dist_to_low > max_chase_dist)

            # Ruptura fresca confirmada al cierre M5, sin mecha de rechazo en contra y sin sobre-extensión
            is_fresh_long = (
                (1 <= bars_since_above <= 3)
                and (last_close > or_high)
                and (closed_close > or_high)
                and (closed_uw < 0.45)
                and (not is_overextended_long)
            )
            is_fresh_short = (
                (1 <= bars_since_below <= 3)
                and (last_close < or_low)
                and (closed_close < or_low)
                and (closed_lw < 0.45)
                and (not is_overextended_short)
            )

            # Retesteo saludable genuino: exige ruptura PREVIA ya cerrada (`bars_since >= 2`),
            # retroceso real de la vela cerrada hacia la zona del nivel roto y cierre constructivo sin rechazo en contra.
            retest_zone_pad = or_range * 0.40
            is_retest_long = (
                (len(closed_above) > 0)
                and (bars_since_above >= 2)
                and (not is_overextended_long)
                and (closed_low <= or_high + retest_zone_pad)
                and (closed_close >= or_mid)
                and (last_close >= or_mid)
                and (dist_to_high <= retest_zone_pad)
                and (closed_uw < 0.45)
                and (closed_bull or closed_lw >= 0.30)
                and (not (closed_bear and prev_bear))
            )
            is_retest_short = (
                (len(closed_below) > 0)
                and (bars_since_below >= 2)
                and (not is_overextended_short)
                and (closed_high >= or_low - retest_zone_pad)
                and (closed_close <= or_mid)
                and (last_close <= or_mid)
                and (dist_to_low <= retest_zone_pad)
                and (closed_lw < 0.45)
                and (closed_bear or closed_uw >= 0.30)
                and (not (closed_bull and prev_bull))
            )

            if is_fresh_long:
                trigger_side = "BUY"
                setup_type = "orb_breakout_long_fresh"
            elif is_fresh_short:
                trigger_side = "SELL"
                setup_type = "orb_breakout_short_fresh"
            elif is_retest_long:
                trigger_side = "BUY"
                setup_type = "orb_pullback_retest_long"
            elif is_retest_short:
                trigger_side = "SELL"
                setup_type = "orb_pullback_retest_short"
            elif is_overextended_long or is_overextended_short:
                trigger_side = "BUY" if is_overextended_long else "SELL"
                setup_type = "orb_overextended_waiting_pullback"
            else:
                # Si está dentro del ORB, ver hacia qué extremo está presionando
                if last_close >= or_mid:
                    trigger_side = "BUY"
                    setup_type = "orb_ready_long"
                    distance_to_break = or_high - last_close
                else:
                    trigger_side = "SELL"
                    setup_type = "orb_ready_short"
                    distance_to_break = last_close - or_low
        elif len(after_slice) == 1:
            # Primera vela M5 post-ORB todavía en formación (sin cierre confirmado aún)
            if last_close >= or_mid:
                trigger_side = "BUY"
                setup_type = "orb_ready_long"
                distance_to_break = or_high - last_close
            else:
                trigger_side = "SELL"
                setup_type = "orb_ready_short"
                distance_to_break = last_close - or_low

        broken_setups = {
            "orb_breakout_long",
            "orb_breakout_short",
            "orb_breakout_long_fresh",
            "orb_breakout_short_fresh",
            "orb_pullback_retest_long",
            "orb_pullback_retest_short",
            "orb_overextended_waiting_pullback",
        }
        return {
            "or_high": or_high,
            "or_low": or_low,
            "or_mid": or_mid,
            "or_range": or_range,
            "orb_ready": bool(orb_ready),
            "last_close": last_close,
            "last_bar_time": last_time,
            "rvol": rvol,
            "side": trigger_side if trigger_side != "NONE" else ("BUY" if last_close >= or_mid else "SELL"),
            "setup": setup_type,
            "is_broken": setup_type in broken_setups,
            "is_fresh_breakout": setup_type in ("orb_breakout_long_fresh", "orb_breakout_short_fresh"),
            "is_retest": setup_type in ("orb_pullback_retest_long", "orb_pullback_retest_short"),
            "is_overextended": setup_type == "orb_overextended_waiting_pullback",
            "distance_to_break": distance_to_break,
        }

    @staticmethod
    def _detect_vwap_range_mr_signal(
        df_m5: pd.DataFrame,
        vwap_val: float,
        atr_m5: float,
        regime_info: Dict[str, Any],
        in_open_win: bool,
        is_rollover: bool,
        is_pre_open_block: bool = False,
    ) -> Dict[str, Any]:
        """Detecta reversión confirmada al cierre M5 hacia Session VWAP en días laterales (ADX < 20)."""
        out: Dict[str, Any] = {
            "triggered": False,
            "side": "NONE",
            "setup": "",
            "sl_anchor": None,
            "bb_width_pct": None,
            "rsi_14": 50.0,
        }
        if len(df_m5) < 30 or atr_m5 <= 0:
            return out

        close_s = df_m5["close"]
        delta = close_s.diff()
        gain = delta.clip(lower=0.0).ewm(alpha=1.0 / 14.0, adjust=False).mean()
        loss = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / 14.0, adjust=False).mean().replace(0.0, np.nan)
        rsi_s = (100.0 - (100.0 / (1.0 + (gain / loss)))).fillna(50.0)

        sma20 = close_s.rolling(20, min_periods=20).mean()
        std20 = close_s.rolling(20, min_periods=20).std(ddof=0)
        bb_u_s = sma20 + 1.8 * std20
        bb_l_s = sma20 - 1.8 * std20
        bb_w_s = ((4.0 * std20) / sma20.replace(0.0, np.nan)) * 100.0

        bb_w_cur = float(bb_w_s.iloc[-2]) if not pd.isna(bb_w_s.iloc[-2]) else 999.0
        rsi_cur = float(rsi_s.iloc[-2]) if not pd.isna(rsi_s.iloc[-2]) else 50.0
        out["bb_width_pct"] = round(bb_w_cur, 3) if bb_w_cur < 900.0 else None
        out["rsi_14"] = round(rsi_cur, 1)

        reg_name = str(regime_info.get("regime", "UNKNOWN"))
        adx_val = float(regime_info.get("adx", 0.0) or 0.0)
        atr_ratio_val = float(regime_info.get("atr_ratio", 1.0) or 1.0)
        if in_open_win or is_rollover or is_pre_open_block or reg_name == "UNKNOWN" or not (0.0 < adx_val < 20.0):
            return out
        if bb_w_cur > 0.45 or atr_ratio_val >= 1.8:
            return out

        c_prev = float(close_s.iloc[-3])
        h_prev = float(df_m5["high"].iloc[-3])
        l_prev = float(df_m5["low"].iloc[-3])
        rsi_prev = float(rsi_s.iloc[-3])
        bbu_prev = float(bb_u_s.iloc[-3])
        bbl_prev = float(bb_l_s.iloc[-3])

        o_cur = float(df_m5["open"].iloc[-2])
        c_cur = float(close_s.iloc[-2])
        h_cur = float(df_m5["high"].iloc[-2])
        l_cur = float(df_m5["low"].iloc[-2])
        bbu_cur = float(bb_u_s.iloc[-2])
        bbl_cur = float(bb_l_s.iloc[-2])

        if any(pd.isna(v) for v in (rsi_prev, bbu_prev, bbl_prev, bbu_cur, bbl_cur)):
            return out

        long_sig = (
            (l_prev <= bbl_prev or c_prev <= bbl_prev)
            and (rsi_prev <= 38.0)
            and (c_cur > o_cur)
            and (c_cur > bbl_cur)
            and ((vwap_val - c_cur) >= (0.6 * atr_m5))
        )
        short_sig = (
            (h_prev >= bbu_prev or c_prev >= bbu_prev)
            and (rsi_prev >= 62.0)
            and (c_cur < o_cur)
            and (c_cur < bbu_cur)
            and ((c_cur - vwap_val) >= (0.6 * atr_m5))
        )
        if long_sig:
            out.update({
                "triggered": True,
                "side": "BUY",
                "setup": "vwap_range_mr_long",
                "sl_anchor": min(l_prev, l_cur) - 0.3 * atr_m5,
            })
        elif short_sig:
            out.update({
                "triggered": True,
                "side": "SELL",
                "setup": "vwap_range_mr_short",
                "sl_anchor": max(h_prev, h_cur) + 0.3 * atr_m5,
            })
        return out

    def run(
        self,
        engine: MT5ExecutionEngine,
        symbols: Optional[List[str]] = None,
        enable_learning: bool = True,
        strict_session_open: bool = True,
        enable_range_strategy: bool = True,
        enable_bb_ema_wick: bool = False,
        enable_us100_ib30_retest: bool = True,
        enable_us_moc_last30_fade: bool = True,
        use_dynamic_dst: bool = True,
        now_ven_override: Optional[dt.datetime] = None,
    ) -> Dict[str, Any]:
        watchlist = symbols or engine.get_watchlist()
        hits: List[Dict[str, Any]] = []
        regime_detector = get_regime_detector() if get_regime_detector is not None else None
        learning_eng = get_learning_engine()

        if use_dynamic_dst and get_dst_session_profile is not None:
            now_utc_dst = (
                (now_ven_override + dt.timedelta(hours=4)).replace(tzinfo=dt.timezone.utc)
                if now_ven_override is not None
                else None
            )
            dst_prof = get_dst_session_profile(now_utc_dst)
            in_open_win = bool(dst_prof["in_open_window"])
            is_pre_open_block = bool(dst_prof.get("in_pre_open_block", False))
            is_rollover = bool(dst_prof["is_rollover_utc"])
            anchor_hours_utc = tuple(dst_prof["anchor_hours_utc"])
        else:
            ref_ven = now_ven_override or get_venezuela_now()
            in_open_win = Agent07_TraderRisk._is_in_session_open_window(ref_ven)
            h_u = (ref_ven + dt.timedelta(hours=4)).hour if now_ven_override is not None else dt.datetime.now(dt.timezone.utc).hour
            is_pre_open_block = h_u in {0, 6, 12, 20}
            is_rollover = h_u in (21, 22, 23)
            anchor_hours_utc = (13, 14, 7, 8, 0)

        for sym in watchlist:
            try:
                # Optimización CPU/IPC: US500 solo opera US_MOC_LAST30_FADE (15:25-15:40 NY Lun-Jue).
                # En escaneos multi-activo fuera de 15:15-15:50 NY (o en feriados/viernes), omitir descargas M5/M15/H1/D1.
                if (
                    len(watchlist) > 1
                    and is_us500_symbol is not None
                    and is_us500_symbol(sym)
                    and get_nyse_cash_open_window_utc is not None
                ):
                    _dt_u_u500 = (
                        (now_ven_override + dt.timedelta(hours=4)).replace(tzinfo=dt.timezone.utc)
                        if now_ven_override is not None
                        else dt.datetime.now(dt.timezone.utc)
                    )
                    _ny_u500 = _dt_u_u500.astimezone(ZoneInfo("America/New_York")) if ZoneInfo is not None else _dt_u_u500
                    _ny_m_u500 = _ny_u500.hour * 60 + _ny_u500.minute
                    _win_u500 = get_nyse_cash_open_window_utc(_dt_u_u500)
                    _in_moc_scan = (
                        (not bool(_win_u500.get("is_nyse_holiday", False)))
                        and (not bool(_win_u500.get("is_nyse_early_close", False)))
                        and (_ny_u500.weekday() < 4)
                        and ((15 * 60 + 15) <= _ny_m_u500 <= (15 * 60 + 50))
                    )
                    if not _in_moc_scan:
                        _sp_u500 = engine.get_symbol_specs(sym)
                        _px_u500 = float(_sp_u500.get("bid") or _sp_u500.get("ask") or 1.0)
                        hits.append({
                            "symbol": _sp_u500.get("symbol", sym),
                            "description": "US500 (MOC Last-30m en espera fuera de 15:15-15:50 NY)",
                            "side": "BUY",
                            "setup": "us_moc_wait",
                            "strategy_engine": "INDEX_ALPHA",
                            "is_orb_broken": False,
                            "is_range_signal": False,
                            "is_bb_wick_signal": False,
                            "is_index_alpha_signal": False,
                            "is_fresh_breakout": False,
                            "is_retest": False,
                            "is_overextended": False,
                            "score": 0.0,
                            "rvol": 0.0,
                            "adx": 0.0,
                            "last_price": _px_u500,
                            "bid": float(_sp_u500.get("bid") or _px_u500),
                            "ask": float(_sp_u500.get("ask") or _px_u500),
                            "spread_points": int(_sp_u500.get("spread_points") or 4),
                            "or_high": _px_u500,
                            "or_low": _px_u500,
                            "or_mid": _px_u500,
                            "or_range_pips": 0.0,
                            "vwap": _px_u500,
                            "ema_300": _px_u500,
                            "price_vs_vwap": "NEUTRAL",
                            "price_vs_ema300": "NEUTRAL",
                            "regime": "UNKNOWN",
                            "regime_allow": False,
                            "regime_action": "US500 espera ventana MOC 15:25-15:40 NY",
                        })
                        continue

                specs = engine.get_symbol_specs(sym)
                digits = int(specs["digits"])
                pip_size = float(specs["pip_size"])

                # Descargar profundidad real de velas MT5 (EMA300 M5, EMA200 M15/H1 y ADR-14 D1 reales)
                df_m5 = engine.get_ohlcv(sym, "M5", count=650)
                try:
                    df_m15 = engine.get_ohlcv(sym, "M15", count=400)
                except Exception:
                    df_m15 = None
                try:
                    df_h1 = engine.get_ohlcv(sym, "H1", count=250)
                except Exception:
                    df_h1 = None
                try:
                    df_d1 = engine.get_ohlcv(sym, "D1", count=30)
                except Exception:
                    df_d1 = None
                df_h4 = (
                    get_htf_cache().get_h4_cached(engine, sym, count=250)
                    if get_htf_cache is not None
                    else None
                )

                ctx = compute_m5_vwap_and_ema300(df_m5, df_m15=df_m15)
                mtf_ind = compute_full_mtf_indicators(
                    df_m5=df_m5,
                    df_m15=df_m15,
                    df_h1=df_h1,
                    df_d1=df_d1,
                    pip_size=pip_size,
                    digits=digits,
                    df_h4=df_h4,
                )
                atr_m5 = float(mtf_ind.get("atr_m5") or (pip_size * 4.0))
                atr_m15 = float(mtf_ind.get("atr_m15") or (atr_m5 * 1.732))

                _dt_u_orb_ref = (
                    (now_ven_override + dt.timedelta(hours=4)).replace(tzinfo=dt.timezone.utc)
                    if now_ven_override is not None
                    else dt.datetime.now(dt.timezone.utc)
                )
                _srv_now_orb = (
                    engine.get_server_time()
                    if (now_ven_override is None and hasattr(engine, "get_server_time"))
                    else None
                )
                orb = self._find_active_session_orb(
                    df_m5,
                    strict_session_open=strict_session_open,
                    anchor_hours_utc=anchor_hours_utc,
                    pip_size=pip_size,
                    atr_m15=atr_m15,
                    symbol=specs["symbol"],
                    ref_utc=_dt_u_orb_ref,
                    srv_now=_srv_now_orb,
                )

                # Niveles institucionales (PDH/PDL, Asia High/Low) y percentil de rango H1
                h1_range_pct: Optional[float] = None
                pdh_level: Optional[float] = None
                pdl_level: Optional[float] = None
                asia_high_level: Optional[float] = None
                asia_low_level: Optional[float] = None
                if df_h1 is not None and len(df_h1) >= 24 and "time" in df_h1.columns:
                    try:
                        h1_tail = df_h1.tail(24)
                        h1_hi = float(h1_tail["high"].max())
                        h1_lo = float(h1_tail["low"].min())
                        if h1_hi > h1_lo:
                            h1_range_pct = round(((float(orb["last_close"]) - h1_lo) / (h1_hi - h1_lo)) * 100.0, 1)
                        h1_df = df_h1.copy()
                        h1_df["time"] = pd.to_datetime(h1_df["time"])
                        h1_df["_d"] = h1_df["time"].dt.date
                        h1_df["_h"] = h1_df["time"].dt.hour
                        cur_d = h1_df["_d"].iloc[-1]
                        prev_ds = sorted(d for d in h1_df["_d"].unique() if d < cur_d)
                        if prev_ds:
                            p_df = h1_df[h1_df["_d"] == prev_ds[-1]]
                            if not p_df.empty:
                                pdh_level = round(float(p_df["high"].max()), digits)
                                pdl_level = round(float(p_df["low"].min()), digits)
                        t_df = h1_df[h1_df["_d"] == cur_d]
                        a_df = t_df[(t_df["_h"] >= 0) & (t_df["_h"] <= 7)]
                        if a_df.empty and prev_ds:
                            p_df2 = h1_df[h1_df["_d"] == prev_ds[-1]]
                            a_df = p_df2[(p_df2["_h"] >= 0) & (p_df2["_h"] <= 7)]
                        if not a_df.empty:
                            asia_high_level = round(float(a_df["high"].max()), digits)
                            asia_low_level = round(float(a_df["low"].min()), digits)
                    except Exception:
                        pass

                # Alinear dirección ORB con VWAP + EMA 300 cuando el ORB aún no ha roto
                side = orb["side"]
                if not orb["is_broken"]:
                    if ctx["price_vs_vwap"] == "ABOVE" and ctx["price_vs_ema300"] == "ABOVE":
                        side = "BUY"
                    elif ctx["price_vs_vwap"] == "BELOW" and ctx["price_vs_ema300"] == "BELOW":
                        side = "SELL"

                # Régimen de mercado POR PAR (fail-closed: si falla el detector, bloquear nuevas entradas)
                regime_info: Dict[str, Any] = {
                    "regime": "UNKNOWN",
                    "regime_es": "Régimen no disponible (fail-closed)",
                    "adx": 0.0,
                    "atr_ratio": 1.0,
                    "size_multiplier": 0.0,
                    "allow_new_entries": False,
                    "recommended_action": "BLOCK — Detector de régimen no disponible.",
                }
                if regime_detector is not None:
                    try:
                        regime_info = regime_detector.detect(df_m5, symbol=specs["symbol"])
                    except Exception:
                        pass

                reg_name = str(regime_info.get("regime", "UNKNOWN"))
                adx_val_now = float(regime_info.get("adx", 0.0) or 0.0)
                adx_m15_now = float(mtf_ind.get("adx_m15", 0.0) or 0.0)
                # Evitar contradicción MTF: nunca etiquetar RANGING si M15 muestra tendencia estructural clara (ADX_M15 >= 25)
                if reg_name in ("RANGING_NORMAL", "RANGING_TIGHT") and adx_m15_now >= 25.0:
                    reg_name = "TRENDING_STRONG" if adx_m15_now >= 35.0 else "TRENDING_NORMAL"
                    regime_info = dict(regime_info)
                    regime_info["regime"] = reg_name
                    regime_info["regime_es"] = (
                        f"Tendencia Fuerte M15 (ADX_M15={adx_m15_now:.1f})"
                        if reg_name == "TRENDING_STRONG"
                        else f"Tendencia Moderada M15 (ADX_M15={adx_m15_now:.1f})"
                    )
                    regime_info["allow_new_entries"] = True
                canon_sym_scan = canonical_symbol(specs["symbol"])

                # Filtro de liquidez Tokio (21:00-23:00 VNZ) y ventana cash NYSE exclusiva para índices US (US100)
                _dt_u_scan = (
                    (now_ven_override + dt.timedelta(hours=4)).replace(tzinfo=dt.timezone.utc)
                    if now_ven_override is not None
                    else dt.datetime.now(dt.timezone.utc)
                )
                is_us_idx_scan = bool(is_us_index_symbol is not None and is_us_index_symbol(canon_sym_scan))
                tokyo_orb_blocked = False
                if (orb["is_fresh_breakout"] or orb["is_retest"]):
                    if is_symbol_allowed_in_dst_window is not None:
                        _sym_win_ok, _ = is_symbol_allowed_in_dst_window(canon_sym_scan, _dt_u_scan)
                        tokyo_orb_blocked = not _sym_win_ok
                    elif _dt_u_scan.hour in (1, 2) and "JPY" not in canon_sym_scan:
                        tokyo_orb_blocked = True
                if tokyo_orb_blocked:
                    orb["is_fresh_breakout"] = False
                    orb["is_retest"] = False
                    orb["setup"] = "orb_nyse_wait_open" if is_us_idx_scan else "orb_tokyo_non_jpy_blocked"

                # Bloquear falsos breakouts o falsos retesteos ORB cuando el precio choca sobre-extendido contra bandas Bollinger (ADX < 28)
                if (orb["is_fresh_breakout"] or orb["is_retest"]) and adx_val_now < 28.0:
                    bb_5_val = float(ctx.get("bb_percent_b", 0.5))
                    max_b15_val = float(ctx.get("max_bb_percent_b_m15", ctx.get("bb_percent_b_m15", 0.5)))
                    min_b15_val = float(ctx.get("min_bb_percent_b_m15", ctx.get("bb_percent_b_m15", 0.5)))
                    if (orb["side"] == "BUY" and (bb_5_val >= 0.85 or max_b15_val >= 0.90)) or (
                        orb["side"] == "SELL" and (bb_5_val <= 0.15 or min_b15_val <= 0.10)
                    ):
                        orb["is_fresh_breakout"] = False
                        orb["is_retest"] = False
                        orb["is_overextended"] = True
                        orb["setup"] = "orb_overextended_waiting_pullback"

                # Motor Complementario VWAP Range Mean Reversion fuera de aperturas cuando ADX < 20 (deshabilitado en Índices US)
                range_sig = (
                    self._detect_vwap_range_mr_signal(
                        df_m5=df_m5,
                        vwap_val=float(ctx["vwap"]),
                        atr_m5=atr_m5,
                        regime_info=regime_info,
                        in_open_win=in_open_win,
                        is_rollover=is_rollover,
                        is_pre_open_block=is_pre_open_block,
                    )
                    if (enable_range_strategy and not is_us_idx_scan)
                    else {"triggered": False, "side": "NONE", "setup": "", "sl_anchor": None, "bb_width_pct": None, "rsi_14": 50.0}
                )
                is_range_sig = bool(range_sig.get("triggered"))
                is_bb_wick_sig = False
                is_index_alpha_sig = False
                index_alpha_sig: Dict[str, Any] = {}
                alpha_sl_anchor: Optional[float] = None
                bb_wick_sl_anchor: Optional[float] = None
                if is_range_sig:
                    side = str(range_sig["side"])
                    active_setup = str(range_sig["setup"])
                elif is_us_idx_scan:
                    # Motores Cuantitativos Dedicados para Índices US (US100 Dalton IB30 Retest + US500/US100 MOC Last-30m Fade)
                    _is_u100 = bool(is_us100_symbol is not None and is_us100_symbol(specs["symbol"]))
                    _is_u500 = bool(is_us500_symbol is not None and is_us500_symbol(specs["symbol"]))
                    _moc_res = (
                        detect_us_moc_last30_fade_signal(
                            df_m5,
                            specs,
                            srv_now=_srv_now_orb,
                            ref_utc=_dt_u_orb_ref,
                            atr_m15_hint=atr_m15,
                            adr_14_hint=float(mtf_ind.get("adr_14_price") or 0.0) or None,
                        )
                        if (enable_us_moc_last30_fade and detect_us_moc_last30_fade_signal is not None and (_is_u500 or _is_u100))
                        else {"triggered": False}
                    )
                    if _moc_res.get("triggered"):
                        is_index_alpha_sig = True
                        index_alpha_sig = _moc_res
                        side = str(_moc_res["side"])
                        active_setup = str(_moc_res["setup"])
                        alpha_sl_anchor = float(_moc_res["alpha_sl_anchor"])
                    elif enable_us100_ib30_retest and _is_u100 and detect_us100_ib30_retest_signal is not None:
                        _ib30_res = detect_us100_ib30_retest_signal(
                            df_m5,
                            specs,
                            srv_now=_srv_now_orb,
                            ref_utc=_dt_u_orb_ref,
                            atr_m15_hint=atr_m15,
                        )
                        index_alpha_sig = _ib30_res
                        if _ib30_res.get("triggered"):
                            is_index_alpha_sig = True
                            side = str(_ib30_res["side"])
                            active_setup = str(_ib30_res["setup"])
                            alpha_sl_anchor = float(_ib30_res["alpha_sl_anchor"])
                            orb["or_high"] = float(_ib30_res.get("ib_high", orb["or_high"]))
                            orb["or_low"] = float(_ib30_res.get("ib_low", orb["or_low"]))
                            orb["or_mid"] = float(_ib30_res.get("ib_mid", orb["or_mid"]))
                            orb["or_range"] = float(_ib30_res.get("ib_range", orb["or_range"]))
                        else:
                            # Con IB30 activo en US100, NO degradar al DST_ORB 15m perdedor (PF 0.94)
                            active_setup = str(_ib30_res.get("setup") or "us100_ib30_wait")
                    elif _is_u500:
                        # US500 opera exclusivamente US_MOC_LAST30_FADE (no DST_ORB ni IB30)
                        active_setup = "us_moc_wait"
                    else:
                        active_setup = str(orb["setup"])
                elif orb["is_fresh_breakout"] or orb["is_retest"]:
                    # Nunca sobrescribir una señal ORB fresca/retesteo en Forex
                    active_setup = str(orb["setup"])
                else:
                    # Setup Sniper Bollinger M15+M5 + Mecha/Sweep/Engulfing de Rechazo en agotamiento
                    canon_s = canonical_symbol(specs["symbol"])
                    max_h_2 = float(df_m5["high"].iloc[-3:-1].max()) if len(df_m5) >= 3 else float(df_m5["high"].iloc[-1])
                    min_l_2 = float(df_m5["low"].iloc[-3:-1].min()) if len(df_m5) >= 3 else float(df_m5["low"].iloc[-1])
                    max_b15_now = float(ctx.get("max_bb_percent_b_m15", ctx.get("bb_percent_b_m15", 0.5)))
                    min_b15_now = float(ctx.get("min_bb_percent_b_m15", ctx.get("bb_percent_b_m15", 0.5)))
                    # FIX REAL: usar rsi_14_m5 real (antes buscaba 'rsi_14' inexistente y siempre devolvía 50.0)
                    rsi_m5_now = float(ctx.get("rsi_14_m5", 50.0))
                    rsi_m15_now = float(ctx.get("rsi_14_m15", 50.0))
                    h1_bias_now = str(mtf_ind.get("h1_bias", "MIXED")).upper()
                    ema_m15_bias_now = str(ctx.get("ema_50_200_bias", "NEUTRAL")).upper()

                    # Motor BB_EMA_WICK controlado independientemente por `enable_bb_ema_wick` (desactivado por defecto tras auditoría 60k M5)
                    bb_allowed_env = (
                        bool(enable_bb_ema_wick)
                        and (canon_s != "EURUSD")
                        and (not is_rollover)
                        and (not is_pre_open_block)
                    )
                    short_trend_ok = bb_allowed_env and (
                        (adx_val_now < 19.5)
                        or (in_open_win and adx_val_now < 25.0 and max_b15_now >= 0.94)
                        or (h1_bias_now == "BEARISH" and ema_m15_bias_now == "BEARISH" and adx_val_now < 32.0 and max_b15_now >= 0.90)
                    )
                    long_trend_ok = bb_allowed_env and (
                        (adx_val_now < 19.5)
                        or (in_open_win and adx_val_now < 25.0 and min_b15_now <= 0.06)
                        or (h1_bias_now == "BULLISH" and ema_m15_bias_now == "BULLISH" and adx_val_now < 32.0 and min_b15_now <= 0.10)
                    )

                    has_bear_rej = bool(ctx.get("has_upper_wick_rejection")) or float(mtf_ind.get("bear_rejection_score_m5", 0.0)) >= 0.65
                    has_bull_rej = bool(ctx.get("has_lower_wick_rejection")) or float(mtf_ind.get("bull_rejection_score_m5", 0.0)) >= 0.65

                    bb_short_ok = (
                        short_trend_ok
                        and (max_b15_now >= 0.88)
                        and (float(ctx.get("bb_percent_b", 0.5)) >= 0.68)
                        and (rsi_m5_now >= 58.0 or rsi_m15_now >= 58.0)
                        and has_bear_rej
                        and not bool(ctx.get("m15_hl_compression", False))
                        and not bool(ctx.get("bouncing_from_lower_bb"))
                    )
                    bb_long_ok = (
                        long_trend_ok
                        and (min_b15_now <= 0.12)
                        and (float(ctx.get("bb_percent_b", 0.5)) <= 0.32)
                        and (rsi_m5_now <= 42.0 or rsi_m15_now <= 42.0)
                        and has_bull_rej
                        and not bool(ctx.get("m15_lh_compression", False))
                        and not bool(ctx.get("dropping_from_upper_bb"))
                    )
                    if bb_short_ok:
                        is_bb_wick_sig = True
                        side = "SELL"
                        active_setup = "bb_ema_wick_short"
                        bb_wick_sl_anchor = max_h_2 + 0.35 * atr_m5
                    elif bb_long_ok:
                        is_bb_wick_sig = True
                        side = "BUY"
                        active_setup = "bb_ema_wick_long"
                        bb_wick_sl_anchor = min_l_2 - 0.35 * atr_m5
                    else:
                        active_setup = str(orb["setup"])

                # Motor de Autoaprendizaje Bayesiano por par / setup / régimen
                learn_eval = learning_eng.evaluate_candidate(
                    symbol=specs["symbol"],
                    setup=active_setup,
                    regime=reg_name,
                    enable_learning=enable_learning,
                )

                spread_pts = int(specs["spread_points"])
                if is_index_alpha_sig:
                    _alpha_strat = str(index_alpha_sig.get("strategy", ""))
                    if _alpha_strat == "US_MOC_LAST30_FADE":
                        # Priorizar US500 (spread 0.40, PF 1.60) sobre US100 en la ventana MOC 15:30 NY
                        score = 88.0 if (is_us500_symbol is not None and is_us500_symbol(specs["symbol"])) else 85.0
                    else:
                        score = 86.0
                elif is_range_sig:
                    adx_cur = float(regime_info.get("adx", 15.0) or 15.0)
                    score = 78.0 + max(0.0, min(8.0, (20.0 - adx_cur) * 0.8))
                    score -= min(4.0, spread_pts * 0.12)
                elif is_bb_wick_sig:
                    score = 80.0
                    if reg_name in ("TRENDING_STRONG", "TRENDING_NORMAL"):
                        score += 6.0
                    score -= min(4.0, spread_pts * 0.12)
                else:
                    score = 46.0
                    if orb["is_fresh_breakout"]:
                        score += 24.0
                    elif orb["is_retest"]:
                        score += 20.0
                    elif orb["is_overextended"] or active_setup == "orb_tokyo_non_jpy_blocked":
                        score -= 18.0 if active_setup == "orb_tokyo_non_jpy_blocked" else 10.0
                    else:
                        prox_bonus = max(0.0, 1.0 - (abs(orb["distance_to_break"]) / max(orb["or_range"], 1e-9))) * 9.0
                        score += prox_bonus

                    score += max(-5.0, min(15.0, (orb["rvol"] - 0.85) * 10.0))

                    if (side == "BUY" and ctx["price_vs_vwap"] == "ABOVE") or (
                        side == "SELL" and ctx["price_vs_vwap"] == "BELOW"
                    ):
                        score += 8.0
                    elif not orb["is_retest"]:
                        score -= 3.0

                    if (side == "BUY" and ctx["price_vs_ema300"] == "ABOVE") or (
                        side == "SELL" and ctx["price_vs_ema300"] == "BELOW"
                    ):
                        score += 8.0

                    # Confluencia EMA 50/200 + Bollinger + Mechas
                    ema_bias = ctx.get("ema_50_200_bias", "NEUTRAL")
                    if (side == "BUY" and ema_bias == "BULLISH") or (side == "SELL" and ema_bias == "BEARISH"):
                        score += 3.0
                        if (side == "BUY" and ctx.get("has_lower_wick_rejection")) or (
                            side == "SELL" and ctx.get("has_upper_wick_rejection")
                        ):
                            score += 5.0
                    if (side == "SELL" and ctx.get("bouncing_from_lower_bb")) or (
                        side == "BUY" and ctx.get("dropping_from_upper_bb")
                    ):
                        score -= 10.0

                    # Nombres reales emitidos por MarketRegimeDetector (economic_calendar.py)
                    if reg_name == "TRENDING_STRONG":
                        score += 6.0
                    elif reg_name == "TRENDING_NORMAL":
                        score += 3.0
                    elif reg_name in ("RANGING_TIGHT", "RANGING_NORMAL", "HIGH_VOLATILITY"):
                        score -= 8.0

                    score -= min(5.0, spread_pts * 0.12)

                score += float(learn_eval.get("score_adjustment", 0.0))
                score = round(min(99.0, max(10.0, score)), 1)

                hit = {
                    "symbol": specs["symbol"],
                    "description": specs["description"],
                    "side": side,
                    "setup": active_setup,
                    "strategy_engine": (
                        str(index_alpha_sig.get("strategy", "INDEX_ALPHA"))
                        if is_index_alpha_sig
                        else ("VWAP_RANGE_MR" if is_range_sig else ("BB_EMA_WICK" if is_bb_wick_sig else "DST_ORB"))
                    ),
                    "is_orb_broken": orb["is_broken"],
                    "is_range_signal": is_range_sig,
                    "is_bb_wick_signal": is_bb_wick_sig,
                    "is_index_alpha_signal": is_index_alpha_sig,
                    "alpha_sl_anchor": round(float(alpha_sl_anchor), digits) if is_index_alpha_sig and alpha_sl_anchor is not None else None,
                    "alpha_reason": str(index_alpha_sig.get("reason", "")) if index_alpha_sig else "",
                    "range_sl_anchor": round(float(range_sig["sl_anchor"]), digits) if is_range_sig and range_sig["sl_anchor"] else None,
                    "bb_wick_sl_anchor": round(float(bb_wick_sl_anchor), digits) if is_bb_wick_sig and bb_wick_sl_anchor is not None else None,
                    "bb_width_pct": range_sig.get("bb_width_pct"),
                    "rsi_14": range_sig.get("rsi_14") if is_range_sig else ctx.get("rsi_14_m15", 50.0),
                    "is_fresh_breakout": orb["is_fresh_breakout"],
                    "is_retest": orb["is_retest"],
                    "is_overextended": False if (is_range_sig or is_bb_wick_sig or is_index_alpha_sig) else orb["is_overextended"],
                    "score": score,
                    "last_price": round(orb["last_close"], digits),
                    "bid": specs["bid"],
                    "ask": specs["ask"],
                    "spread_points": spread_pts,
                    "or_high": round(orb["or_high"], digits),
                    "or_low": round(orb["or_low"], digits),
                    "or_mid": round(orb["or_mid"], digits),
                    "or_range_pips": round(orb["or_range"] / pip_size, 1) if pip_size > 0 else 0.0,
                    "atr_m5": round(atr_m5, digits + 1),
                    "atr_m5_pips": mtf_ind.get("atr_m5_pips", 0.0),
                    "atr_m15": round(atr_m15, digits + 1),
                    "atr_m15_pips": mtf_ind.get("atr_m15_pips", 0.0),
                    "zscore_20_m5": mtf_ind.get("zscore_20_m5", 0.0),
                    "zscore_50_m5": mtf_ind.get("zscore_50_m5", 0.0),
                    "macd_m5_hist": mtf_ind.get("macd_m5_hist", 0.0),
                    "macd_m15_hist": mtf_ind.get("macd_m15_hist", 0.0),
                    "adx_m15": mtf_ind.get("adx_m15", 20.0),
                    "rsi_14_m5": float(ctx.get("rsi_14_m5", 50.0)),
                    "rsi_14_m15": float(ctx.get("rsi_14_m15", 50.0)),
                    "h1_rsi_14": mtf_ind.get("h1_rsi_14", 50.0),
                    "h1_adx_14": mtf_ind.get("h1_adx_14", 20.0),
                    "h1_bias": mtf_ind.get("h1_bias", "MIXED"),
                    "h1_ema_20": mtf_ind.get("h1_ema_20", 0.0),
                    "h1_ema_50": mtf_ind.get("h1_ema_50", 0.0),
                    "h1_ema_200": mtf_ind.get("h1_ema_200", 0.0),
                    "h4_ema_50": mtf_ind.get("h4_ema_50", 0.0),
                    "h4_ema_200": mtf_ind.get("h4_ema_200", 0.0),
                    "h4_adx_14": mtf_ind.get("h4_adx_14", 20.0),
                    "h4_rsi_14": mtf_ind.get("h4_rsi_14", 50.0),
                    "h4_bb_pct_b": mtf_ind.get("h4_bb_pct_b", 0.5),
                    "h4_bb_width_pct": mtf_ind.get("h4_bb_width_pct", 0.0),
                    "h4_bias": mtf_ind.get("h4_bias", "MIXED"),
                    "h4_state": mtf_ind.get("h4_state", "NEUTRAL_OR_MODERATE"),
                    "h4_strong_trend_dir": mtf_ind.get("h4_strong_trend_dir", "NEUTRAL"),
                    "d1_bias": mtf_ind.get("d1_bias", "MIXED"),
                    "adr_14_price": mtf_ind.get("adr_14_price", 0.0),
                    "adr_14_pips": mtf_ind.get("adr_14_pips", 0.0),
                    "adr_5_pips": mtf_ind.get("adr_5_pips", 0.0),
                    "today_range_pips": mtf_ind.get("today_range_pips", 0.0),
                    "adr_consumed_pct": mtf_ind.get("adr_consumed_pct", 0.0),
                    "adr_remaining_price": mtf_ind.get("adr_remaining_price", 0.0),
                    "adr_remaining_pips": mtf_ind.get("adr_remaining_pips", 0.0),
                    "m5_swing_high_3": mtf_ind.get("m5_swing_high_3", 0.0),
                    "m5_swing_low_3": mtf_ind.get("m5_swing_low_3", 0.0),
                    "m15_swing_high_6": mtf_ind.get("m15_swing_high_6", 0.0),
                    "m15_swing_low_6": mtf_ind.get("m15_swing_low_6", 0.0),
                    "m5_patterns": mtf_ind.get("m5_patterns", []),
                    "m15_patterns": mtf_ind.get("m15_patterns", []),
                    "bull_rejection_score_m5": mtf_ind.get("bull_rejection_score_m5", 0.0),
                    "bear_rejection_score_m5": mtf_ind.get("bear_rejection_score_m5", 0.0),
                    "rvol": orb["rvol"],
                    "vwap": round(ctx["vwap"], digits),
                    "ema_300": round(ctx["ema_300"], digits),
                    "ema_50_m15": round(float(ctx.get("ema_50_m15", 0.0)), digits),
                    "ema_200_m15": round(float(ctx.get("ema_200_m15", 0.0)), digits),
                    "ema_50_200_bias": ctx.get("ema_50_200_bias", "NEUTRAL"),
                    "bb_upper": round(float(ctx.get("bb_upper", 0.0)), digits),
                    "bb_mid": round(float(ctx.get("bb_mid", 0.0)), digits),
                    "bb_lower": round(float(ctx.get("bb_lower", 0.0)), digits),
                    "bb_percent_b": float(ctx.get("bb_percent_b", 0.5)),
                    "bb_upper_m15": round(float(ctx.get("bb_upper_m15", 0.0)), digits),
                    "bb_mid_m15": round(float(ctx.get("bb_mid_m15", 0.0)), digits),
                    "bb_lower_m15": round(float(ctx.get("bb_lower_m15", 0.0)), digits),
                    "bb_percent_b_m15": float(ctx.get("bb_percent_b_m15", 0.5)),
                    "max_bb_percent_b_m15": float(ctx.get("max_bb_percent_b_m15", ctx.get("bb_percent_b_m15", 0.5))),
                    "min_bb_percent_b_m15": float(ctx.get("min_bb_percent_b_m15", ctx.get("bb_percent_b_m15", 0.5))),
                    "upper_wick_ratio": float(ctx.get("upper_wick_ratio", 0.0)),
                    "lower_wick_ratio": float(ctx.get("lower_wick_ratio", 0.0)),
                    "has_upper_wick_rejection": bool(ctx.get("has_upper_wick_rejection", False)),
                    "has_lower_wick_rejection": bool(ctx.get("has_lower_wick_rejection", False)),
                    "bouncing_from_lower_bb": bool(ctx.get("bouncing_from_lower_bb", False)),
                    "dropping_from_upper_bb": bool(ctx.get("dropping_from_upper_bb", False)),
                    "m15_hl_compression": bool(ctx.get("m15_hl_compression", False)),
                    "m15_lh_compression": bool(ctx.get("m15_lh_compression", False)),
                    "price_vs_vwap": ctx["price_vs_vwap"],
                    "price_vs_ema300": ctx["price_vs_ema300"],
                    "institutional_tide": ctx["institutional_tide"],
                    "regime": reg_name,
                    "regime_es": regime_info.get("regime_es", "Estándar"),
                    "regime_direction": str(regime_info.get("trend_direction", "NEUTRAL")).upper(),
                    "adx": float(regime_info.get("adx", 0.0)),
                    "atr_ratio": float(regime_info.get("atr_ratio", 1.0)),
                    "regime_size_mult": float(regime_info.get("size_multiplier", 1.0)),
                    "regime_allow": bool(regime_info.get("allow_new_entries", True)),
                    "regime_action": str(regime_info.get("recommended_action", "")),
                    "h1_range_pct": h1_range_pct,
                    "pdh": pdh_level,
                    "pdl": pdl_level,
                    "asia_high": asia_high_level,
                    "asia_low": asia_low_level,
                    "learning_eval": learn_eval,
                    "last_bar_time": orb["last_bar_time"],
                }
                hits.append(hit)
            except Exception:
                continue

        hits.sort(
            key=lambda h: (
                not h.get("is_overextended", False),
                bool(h["is_orb_broken"] or h.get("is_range_signal", False) or h.get("is_bb_wick_signal", False)),
                h["score"],
                h["rvol"],
            ),
            reverse=True,
        )
        doc = {
            "agent": self.name,
            "as_of_venezuela": get_venezuela_now().strftime("%Y-%m-%d %H:%M:%S"),
            "mode": "intraday_m5_dual_dst_orb_and_vwap_mr",
            "scanned": len(watchlist),
            "hits": hits,
        }
        write_json_atomic(WATCHLIST_PATH, doc)
        return doc


class Agent02_TraderNews:
    """
    Agente 02 (`/trader-news`):
    Monitorea titulares financieros y catalizadores macroeconómicos para los activos en observación.
    Funciona con fuentes RSS gratuitas (Yahoo Finance) + filtro de impacto macro sin requerir API de pago.
    Escribe `trader/state/news.json`.
    """

    name = "Agente 02 (/trader-news · Catalizadores y Filtro Macro)"

    SYMBOL_TO_YAHOO_QUERY = {
        "EURUSD": "EURUSD=X",
        "GBPUSD": "GBPUSD=X",
        "USDJPY": "JPY=X",
        "USDCAD": "USDCAD=X",
        "USDCHF": "USDCHF=X",
        "AUDUSD": "AUDUSD=X",
        "NZDUSD": "NZDUSD=X",
        "XAUUSD": "GC=F",
        "US500": "^GSPC",
        "US100": "^NDX",
        "USTEC": "^NDX",
        "NAS100": "^NDX",
        "US30": "^DJI",
        "BTCUSD": "BTC-USD",
    }

    HIGH_RISK_WORDS = ("fomc", "powell", "cpi", "nonfarm", "nfp", "rate decision")
    SHOCK_HALT_WORDS = ("emergency rate", "trading halt", "circuit breaker", "flash crash", "bank failure", "sovereign default")

    def run(
        self,
        symbols: List[str],
        fetch_live_rss: bool = True,
        prop_firm_fail_closed: bool = False,
        post_shock_cooldown_minutes: int = 90,
    ) -> Dict[str, Any]:
        now_ven = get_venezuela_now()
        headlines: List[Dict[str, Any]] = []
        high_impact_alert = False
        emergency_halt = False
        calendar_reason = ""
        cal_imminent_currencies: List[str] = []

        # 1. Fuente primaria dura: Calendario Económico oficial (ForexFactory / FMP)
        if get_economic_calendar is not None:
            try:
                cal_res = get_economic_calendar().check_now(
                    symbol=symbols[0] if len(symbols) == 1 else None,
                    fail_closed_if_unavailable=bool(prop_firm_fail_closed),
                    post_shock_cooldown_minutes=int(post_shock_cooldown_minutes or 90),
                )
                cal_imminent_currencies = sorted(
                    {
                        str(ev.get("currency") or "").upper()
                        for ev in (cal_res.get("imminent_events") or [])
                        if ev.get("currency")
                    }
                )
                if cal_res.get("block_new_entries"):
                    emergency_halt = True
                    high_impact_alert = True
                    calendar_reason = str(cal_res.get("block_reason", ""))
                elif cal_res.get("reduce_size_events"):
                    high_impact_alert = True
            except Exception as cal_exc:
                if prop_firm_fail_closed:
                    emergency_halt = True
                    high_impact_alert = True
                    calendar_reason = (
                        f"🚨 BLOQUEO FAIL-CLOSED PROP FIRM: Error consultando calendario económico ({cal_exc}). "
                        f"Entradas pausadas para evitar operar noticias fuertes."
                    )
        elif prop_firm_fail_closed:
            emergency_halt = True
            high_impact_alert = True
            calendar_reason = (
                "🚨 BLOQUEO FAIL-CLOSED PROP FIRM: Módulo de calendario económico no disponible. "
                "Entradas pausadas para evitar operar noticias fuertes."
            )

        if fetch_live_rss:
            # Consultar titulares de hasta 4 símbolos de la watchlist (timeout corto de 2.5s)
            sample_syms = list(
                dict.fromkeys(
                    canonical_symbol(s)
                    for s in symbols
                    if canonical_symbol(s) in self.SYMBOL_TO_YAHOO_QUERY
                )
            )[:4]
            for sym in sample_syms:
                q_sym = self.SYMBOL_TO_YAHOO_QUERY[sym]
                url = f"https://feeds.finance.yahoo.com/rss/2.0/headline?s={q_sym}&region=US&lang=en-US"
                try:
                    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0 (day-trader-skill/2.0)"})
                    with urllib.request.urlopen(req, timeout=2.5) as resp:
                        xml_bytes = resp.read()
                    root = ET.fromstring(xml_bytes)
                    for item in list(root.iter("item"))[:3]:
                        title_el = item.find("title")
                        pub_el = item.find("pubDate")
                        title_txt = (title_el.text or "").strip() if title_el is not None else ""
                        pub_txt = (pub_el.text or "").strip() if pub_el is not None else ""
                        if title_txt:
                            low_t = title_txt.lower()
                            is_shock = any(w in low_t for w in self.SHOCK_HALT_WORDS)
                            is_hot = is_shock or any(w in low_t for w in self.HIGH_RISK_WORDS)
                            if is_shock:
                                emergency_halt = True
                            if is_hot:
                                high_impact_alert = True
                            headlines.append(
                                {
                                    "symbol": sym,
                                    "title": title_txt,
                                    "published": pub_txt,
                                    "high_impact": is_hot,
                                    "emergency_shock": is_shock,
                                }
                            )
                except Exception:
                    continue

        if emergency_halt:
            summary_txt = calendar_reason or "🚨 PARADA DE EMERGENCIA MACRO detectada en calendario/titulares."
        elif high_impact_alert:
            summary_txt = "⚠️ Alerta de catalizador macro detectada en titulares/calendario: extremar control de spread."
        else:
            summary_txt = f"Flujo de noticias estable ({len(headlines)} titulares verificados sin bloqueos de emergencia)."

        doc = {
            "agent": self.name,
            "checked_at_venezuela": now_ven.strftime("%Y-%m-%d %H:%M:%S"),
            "emergency_halt": emergency_halt,
            "imminent_currencies": cal_imminent_currencies,
            "calendar_block_reason": calendar_reason,
            "high_impact_macro_warning": high_impact_alert,
            "headlines_count": len(headlines),
            "headlines": headlines,
            "summary": summary_txt,
        }
        write_json_atomic(NEWS_STATE_PATH, doc)
        return doc


class Agent03_TraderEntry:
    """
    Agente 03 (`/trader-entry`):
    Evalúa las velas de 5 minutos (`M5`) del activo seleccionado frente a su Opening Range (`orb`)
    o nivel clave (`level`) y ventana horaria (`no_entries_before` / `no_entries_after`).
    Emite estado: `TRIGGERED`, `WAITING` o `EXPIRED`.
    Escribe `trader/entry.json`.
    """

    name = "Agente 03 (/trader-entry · Gatillo M5 ORB & Ventana Horaria)"

    def run(
        self,
        scanner_hit: Dict[str, Any],
        cfg: Dict[str, Any],
    ) -> Dict[str, Any]:
        now_ven = get_venezuela_now()
        now_hhmm = now_ven.strftime("%H:%M")

        sym = scanner_hit["symbol"]
        side = scanner_hit["side"]
        or_high = float(scanner_hit["or_high"])
        or_low = float(scanner_hit["or_low"])
        or_mid = float(scanner_hit["or_mid"])
        last_price = float(scanner_hit["last_price"])
        entry_price = float(scanner_hit["ask"] if side == "BUY" else scanner_hit["bid"])

        setup_name = str(scanner_hit.get("setup", ""))
        is_range_mr = setup_name in ("vwap_range_mr_long", "vwap_range_mr_short")
        is_bb_wick = setup_name in ("bb_ema_wick_long", "bb_ema_wick_short")
        is_ib30_retest = setup_name in ("us100_ib30_retest_long", "us100_ib30_retest_short")
        is_moc_fade = setup_name in ("us_moc_last30_fade_long", "us_moc_last30_fade_short")
        is_fresh = setup_name in ("orb_breakout_long_fresh", "orb_breakout_short_fresh")
        is_retest = setup_name in ("orb_pullback_retest_long", "orb_pullback_retest_short")
        is_overextended = (not is_range_mr) and (not is_bb_wick) and (not is_ib30_retest) and (not is_moc_fade) and (setup_name == "orb_overextended_waiting_pullback")
        strict_orb = bool(cfg.get("strict_session_open_orb", True))
        aligned_vwap_ema = (
            (side == "BUY" and scanner_hit.get("price_vs_vwap") == "ABOVE" and scanner_hit.get("price_vs_ema300") == "ABOVE")
            or (side == "SELL" and scanner_hit.get("price_vs_vwap") == "BELOW" and scanner_hit.get("price_vs_ema300") == "BELOW")
        )

        orb_regime = str(scanner_hit.get("regime") or "").strip().upper()
        orb_trend_dir = str(scanner_hit.get("regime_direction", "NEUTRAL")).upper()
        raw_adx_val = scanner_hit.get("adx")
        try:
            orb_adx = float(raw_adx_val) if raw_adx_val is not None else 0.0
        except (TypeError, ValueError):
            orb_adx = 0.0
        regime_unavailable = (
            (orb_regime == "UNKNOWN")
            or (orb_adx <= 0.0)
            or (not bool(scanner_hit.get("regime_allow", True)))
        )
        orb_atr_ratio = float(scanner_hit.get("atr_ratio") or 1.0)
        ema_m15_bias = str(scanner_hit.get("ema_50_200_bias", "NEUTRAL")).upper()
        orb_blocked_tight = (orb_regime == "RANGING_TIGHT") or (orb_adx < 18.0)
        # Bloquear ORB contra tendencia solo si es tendencia FUERTE M5 opuesta (ADX>=35)
        # O si TANTO M5 (ADX>=20) como EMA 50/200 M15 apuntan en contra (evita matar retesteos alcistas legítimos)
        m5_dir_against = (side == "BUY" and orb_trend_dir == "BEARISH") or (side == "SELL" and orb_trend_dir == "BULLISH")
        m15_bias_against = (side == "BUY" and ema_m15_bias == "BEARISH") or (side == "SELL" and ema_m15_bias == "BULLISH")
        orb_counter_trend = (
            (orb_regime == "TRENDING_STRONG" and m5_dir_against)
            or (orb_regime == "TRENDING_NORMAL" and m5_dir_against and m15_bias_against)
        )
        # Veto estructural H4 causal (solo velas H4 cerradas, validado en Walk-Forward IS/Val/Holdout OOS:
        # OOS pasó de -12.0R a +3.0R y MaxDD bajó de 11.6% a 8.6%): no romper ORB contra tendencia fuerte H4 (ADX_H4 >= 25).
        h4_strong_dir = str(scanner_hit.get("h4_strong_trend_dir", "NEUTRAL")).upper()
        h4_adx_val = float(scanner_hit.get("h4_adx_14") or 20.0)
        orb_h4_counter_trend = (
            (side == "BUY" and h4_strong_dir == "BEARISH")
            or (side == "SELL" and h4_strong_dir == "BULLISH")
        )
        # Bloquear extremo H1 solo en rango muerto sin expansión (ADX < 20 y ATR < 1.1x) y en el 8% extremo del rango
        # (Un breakout ORB legítimo con ADX >= 20 o ATR >= 1.1x rompe naturalmente cerca del 80-90% de H1)
        h1_pct = scanner_hit.get("h1_range_pct")
        orb_h1_extreme = (
            h1_pct is not None
            and orb_regime in ("RANGING_NORMAL", "RANGING_TIGHT")
            and orb_atr_ratio < 1.1
            and (
                (side == "BUY" and float(h1_pct) >= 92.0)
                or (side == "SELL" and float(h1_pct) <= 8.0)
            )
        )

        # -1. Guardia Fail-Closed: bloquear entradas si el régimen es UNKNOWN, ADX<=0 o regime_allow=False
        # (Para MOC Last-30m Fade la extensión alta es precisamente la señal; solo exige datos válidos)
        if regime_unavailable and not is_moc_fade:
            status = "WAITING"
            rule_desc = (
                f"⏳ regime_unavailable: Régimen no disponible o bloqueado "
                f"(regime={orb_regime or 'N/A'}, ADX={orb_adx:.1f}, allow={bool(scanner_hit.get('regime_allow', True))})."
            )
        # 0a-idx. Motores Cuantitativos de Índices US (Dalton IB30 Retest y US MOC Last-30m Fade)
        elif is_ib30_retest:
            status = "TRIGGERED"
            rule_desc = str(scanner_hit.get("alpha_reason") or f"🏛️ Dalton IB30 Breakout + Retest {side} confirmado en {sym}.")
        elif is_moc_fade:
            status = "TRIGGERED"
            rule_desc = str(scanner_hit.get("alpha_reason") or f"🔔 US MOC Last-30m Reversal {side} (15:25 NY) en {sym} -> cierre 15:55 NY.")
        # 0. Motor Complementario Lateral: Reversión a Session VWAP (ADX < 20)
        elif is_range_mr:
            status = "TRIGGERED"
            rule_desc = (
                f"📐 Reversión a Session VWAP ({scanner_hit.get('vwap')}) confirmada al cierre M5 "
                f"(ADX={scanner_hit.get('adx', 0):.1f} · RSI={scanner_hit.get('rsi_14', 50.0)})"
            )
        # 0b. Gatillo Institucional Bollinger + Mecha de Rechazo + EMA 50/200
        elif is_bb_wick:
            status = "TRIGGERED"
            rule_desc = (
                f"🎯 Rechazo con Mecha en Bollinger + EMA 50/200 ({scanner_hit.get('ema_50_200_bias', 'N/A')}) "
                f"| %B={float(scanner_hit.get('bb_percent_b', 0.5)):.2f}"
            )
        # 1. Si el precio está sobre-extendido, BLOQUEAR entrada inmediata y esperar pullback (no comprar en techos)
        elif is_overextended:
            status = "WAITING"
            target_level = or_high if side == "BUY" else or_low
            rule_desc = (
                f"⏳ Precio sobre-extendido ({last_price}). Esperando retroceso/descuento hacia nivel institucional ({target_level})"
            )
        # 2. Ruptura fresca confirmada (con confluencia VWAP+EMA300 si modo estricto activo)
        elif is_fresh and (not strict_orb or aligned_vwap_ema):
            if orb_blocked_tight:
                status = "WAITING"
                rule_desc = (
                    f"⏳ Filtro Institucional: ORB bloqueado en Rango Comprimido (ADX={scanner_hit.get('adx')}). "
                    "Esperando expansión ADX>=20 o setup de reversión."
                )
            elif orb_counter_trend:
                status = "WAITING"
                rule_desc = (
                    f"⏳ Filtro Régimen Direccional: ORB {side} bloqueado contra tendencia M5 {orb_trend_dir} "
                    f"(ADX={orb_adx:.1f})."
                )
            elif orb_h4_counter_trend:
                status = "WAITING"
                rule_desc = (
                    f"⏳ Filtro Estructural H4: ORB {side} bloqueado contra tendencia fuerte H4 {h4_strong_dir} "
                    f"(ADX_H4={h4_adx_val:.1f})."
                )
            elif orb_h1_extreme:
                status = "WAITING"
                rule_desc = (
                    f"⏳ Filtro Extremo H1: ORB {side} bloqueado en percentil H1={float(h1_pct):.1f}% "
                    "sin tendencia fuerte (evita comprar techo / vender suelo de rango)."
                )
            else:
                status = "TRIGGERED"
                rule_desc = (
                    f"🚀 Ruptura FRESCA confirmada en velas recientes M5 con VWAP+EMA300 "
                    f"({'cierre > OR High ' + str(or_high) if side == 'BUY' else 'cierre < OR Low ' + str(or_low)})"
                )
        # 3. Retesteo saludable en zona de descuento (con filtro anti-rebote desde banda opuesta de Bollinger)
        elif is_retest and (not strict_orb or aligned_vwap_ema):
            if orb_blocked_tight:
                status = "WAITING"
                rule_desc = (
                    f"⏳ Filtro Institucional: ORB bloqueado en Rango Comprimido (ADX={scanner_hit.get('adx')}). "
                    "Esperando expansión ADX>=20 o setup de reversión."
                )
            elif orb_counter_trend:
                status = "WAITING"
                rule_desc = (
                    f"⏳ Filtro Régimen Direccional: ORB Retest {side} bloqueado contra tendencia M5 {orb_trend_dir} "
                    f"(ADX={orb_adx:.1f})."
                )
            elif orb_h4_counter_trend:
                status = "WAITING"
                rule_desc = (
                    f"⏳ Filtro Estructural H4: ORB Retest {side} bloqueado contra tendencia fuerte H4 {h4_strong_dir} "
                    f"(ADX_H4={h4_adx_val:.1f})."
                )
            elif orb_h1_extreme:
                status = "WAITING"
                rule_desc = (
                    f"⏳ Filtro Extremo H1: ORB Retest {side} bloqueado en percentil H1={float(h1_pct):.1f}% "
                    "sin tendencia fuerte (evita comprar techo / vender suelo de rango)."
                )
            elif side == "SELL" and scanner_hit.get("bouncing_from_lower_bb") and not scanner_hit.get("has_upper_wick_rejection"):
                status = "WAITING"
                rule_desc = (
                    "⏳ Filtro Bollinger+Mecha: rebote alcista activo desde banda inferior sin mecha superior de rechazo."
                )
            elif side == "BUY" and scanner_hit.get("dropping_from_upper_bb") and not scanner_hit.get("has_lower_wick_rejection"):
                status = "WAITING"
                rule_desc = (
                    "⏳ Filtro Bollinger+Mecha: caída activa desde banda superior sin mecha inferior de rechazo."
                )
            else:
                status = "TRIGGERED"
                rule_desc = (
                    f"🎯 Retesteo técnico en zona de descuento ({or_high if side == 'BUY' else or_low}) con confluencia VWAP ({scanner_hit.get('vwap')})"
                )
        # 4. Compresión cerca del punto medio: solo en modo legado no-estricto (evita entradas en rango sin ruptura)
        elif (not strict_orb) and (
            (side == "BUY" and last_price >= or_mid and scanner_hit.get("price_vs_vwap") == "ABOVE")
            or (side == "SELL" and last_price <= or_mid and scanner_hit.get("price_vs_vwap") == "BELOW")
        ):
            real_or_range = max(abs(or_high - or_low), 1e-9)
            if abs(last_price - or_mid) <= (real_or_range * 0.40):
                status = "TRIGGERED"
                rule_desc = (
                    f"Impulso intradía M5 en descuento cerca de punto medio ({or_mid}) y Session VWAP ({scanner_hit.get('vwap')})"
                )
            else:
                status = "WAITING"
                rule_desc = f"Esperando retroceso al punto medio ({or_mid}) o ruptura fresca de los extremos"
        else:
            status = "WAITING"
            rule_desc = (
                f"Esperando ruptura fresca de OR High ({or_high}) / OR Low ({or_low}) alineada con VWAP ({scanner_hit.get('vwap')}) y EMA300"
            )

        doc = {
            "agent": self.name,
            "symbol": sym,
            "date": now_ven.date().isoformat(),
            "now_venezuela": now_hhmm,
            "status": status,
            "side": side,
            "setup": scanner_hit.get("setup", "orb"),
            "entry": entry_price,
            "entry_bar_close": last_price,
            "entry_time": now_hhmm,
            "or_high": or_high,
            "or_low": or_low,
            "or_mid": or_mid,
            "vwap": scanner_hit.get("vwap"),
            "ema_300": scanner_hit.get("ema_300"),
            "rule_description": rule_desc,
        }
        write_json_atomic(ENTRY_PATH, doc)
        return doc


class Agent04_TraderExit:
    """
    Agente 04 (`/trader-exit` · Plan Matemático Diferenciado v3.0):
    Calcula SL, TP, escudo de liquidez, techo ADR y plan de salidas escalonadas
    de forma diferenciada según el caso exacto (`ORB_FRESH_EXPANSION`, `ORB_RETEST_MATURE`,
    `BB_WICK_TREND_ALIGNED`, `BB_WICK_COUNTER_TREND`, `VWAP_RANGE_MR`), operando en unidades
    reales de precio (Forex Majors, JPY, Oro e Índices).
    Escribe `trader/plan.json`.
    """

    name = "Agente 04 (/trader-exit · Plan Matemático SL / TP Escalonado v3.0)"

    def run(
        self,
        entry_doc: Dict[str, Any],
        scanner_hit: Dict[str, Any],
        specs: Dict[str, Any],
        cfg: Dict[str, Any],
        now_ven_override: Optional[dt.datetime] = None,
    ) -> Dict[str, Any]:
        slip_p90 = 0.2
        try:
            telem = get_learning_engine().get_execution_telemetry_summary()
            slip_p90 = max(0.1, abs(float(telem.get("p95_slippage_pips", 0.2) or 0.2)))
        except Exception:
            slip_p90 = 0.2

        plan_doc = compute_differentiated_sl_tp_plan(
            entry_doc=entry_doc,
            scanner_hit=scanner_hit,
            specs=specs,
            cfg=cfg,
            now_ven=now_ven_override or get_venezuela_now(),
            slippage_p90_pips=slip_p90,
        )
        plan_doc["agent"] = self.name
        write_json_atomic(PLAN_PATH, plan_doc)
        return plan_doc


class Agent05_TraderTimeMachine:
    """
    Agente 05 (`/trader-timemachine` - LA MÁQUINA DEL TIEMPO - Págs. 58-59 de la Guía):
    Toma las velas reales de 5 minutos (`M5`) del propio activo en MetaTrader 5 y reproduce
    el resto de la sesión **10,000 veces (`seed=19`)** mediante muestreo bootstrap de las velas M5
    históricas a esa misma hora del día (+/- 2 barras), además de evaluar sesiones pasadas reales.

    Calcula antes de arriesgar un solo dólar:
    - `p_target`: % de las 10,000 sesiones donde el Take Profit se toca primero
    - `p_stop`: % de las 10,000 sesiones donde el Stop Loss se toca primero
    - `p_neither`: % donde llega la hora `flat_by` (15:55) sin tocar ninguno
    - `p_green`: % de sesiones que terminan en ganancia neta
    - `avg_r`: Esperanza Matemática promedio en múltiplos R
    - `verdict`: Veredicto estadístico (`Strongly toward the target`, `Leans toward the target`, etc.)
    Escribe `trader/timemachine.json`.
    """

    name = "Agente 05 (/trader-timemachine · Máquina del Tiempo 10,000x)"

    HISTORY_M5_BARS: Final[int] = 5000
    MIN_CONDITIONED_SAMPLES: Final[int] = 40

    def __init__(self) -> None:
        # Caché en memoria por (id(engine), símbolo_canónico): solo se refresca al cerrar/cambiar vela M5
        self._m5_cache: Dict[Tuple[int, str], Tuple[str, pd.DataFrame]] = {}
        self._m5_cache_lock = threading.Lock()

    def _get_m5_history_cached(
        self,
        engine: MT5ExecutionEngine,
        sym: str,
        count: int = HISTORY_M5_BARS,
    ) -> Tuple[pd.DataFrame, bool]:
        """
        Obtiene hasta `count` velas M5 (~17 días hábiles) cacheando en memoria por símbolo
        y refrescando únicamente cuando cierra/abre una nueva vela M5 en MT5.
        """
        cache_key = (id(engine), canonical_symbol(sym))
        probe_ts: Optional[str] = None
        try:
            df_probe = engine.get_ohlcv(sym, "M5", count=2)
            if df_probe is not None and len(df_probe) >= 100:
                # Motor sintético / mock que ignora `count=2` y devuelve ya el historial completo
                return df_probe, False
            if df_probe is not None and len(df_probe) > 0 and "time" in df_probe.columns:
                probe_ts = str(df_probe["time"].iloc[-1])
        except Exception:
            probe_ts = None

        with self._m5_cache_lock:
            cached = self._m5_cache.get(cache_key)
        if probe_ts is not None and cached is not None and cached[0] == probe_ts and len(cached[1]) >= 100:
            return cached[1], True

        df_full = engine.get_ohlcv(sym, "M5", count=count)
        if df_full is not None and len(df_full) > 0 and "time" in df_full.columns:
            bar_ts = probe_ts or str(df_full["time"].iloc[-1])
            with self._m5_cache_lock:
                self._m5_cache[cache_key] = (bar_ts, df_full)
        return df_full, False

    @staticmethod
    def _verdict_from_avg_r(avg_r: float) -> Tuple[str, str]:
        if avg_r >= 0.25:
            return "Strongly toward the target", "FUERTEMENTE A FAVOR DEL TARGET (Esperanza Matemática Alta)"
        if avg_r >= 0.05:
            return "Leans toward the target", "INCLINADO A FAVOR DEL TARGET (Ventaja Estadística Positiva)"
        if avg_r > -0.05:
            return "Close to break-even", "CERCANO A BREAK-EVEN (Equilibrio Estadístico)"
        if avg_r > -0.25:
            return "Leans toward the stop", "INCLINADO HACIA EL STOP (Precaución Estadística)"
        return "Strongly toward the stop", "FUERTEMENTE HACIA EL STOP (Desfavorable)"

    def run(
        self,
        engine: MT5ExecutionEngine,
        plan_doc: Dict[str, Any],
        n_replays: int = 10000,
        seed: int = 19,
        be_trigger_r: Optional[float] = None,
        enable_trailing: bool = False,
        spread_points: Optional[float] = None,
        point: Optional[float] = None,
        slippage_pips: Optional[float] = None,
        cfg: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        sym = plan_doc["symbol"]
        canon_sym = canonical_symbol(sym)
        side = plan_doc["side"]
        entry = float(plan_doc["entry"])
        stop = float(plan_doc["stop"])
        target = float(plan_doc["target"])
        risk_dist = max(abs(entry - stop), 1e-9)
        is_long = side == "BUY"

        sp_info: Dict[str, Any] = {}
        try:
            sp_info = engine.get_symbol_specs(sym)
        except Exception:
            sp_info = {}
        if spread_points is None:
            spread_points = float(sp_info.get("spread_points", 12))
        if point is None:
            point = float(sp_info.get("point", 0.001 if "JPY" in sym else 0.00001))
        pip_size = float(sp_info.get("pip_size", (0.01 if "JPY" in sym else 0.0001)))
        digits = int(sp_info.get("digits", 3 if "JPY" in sym else 5))

        if slippage_pips is None:
            try:
                telem = get_learning_engine().get_execution_telemetry_summary()
                by_sym_map = telem.get("by_symbol") or {}
                sym_t = by_sym_map.get(canon_sym) or by_sym_map.get(sym) or {}
                if int(sym_t.get("fills", 0) or 0) >= 3:
                    slippage_pips = float(sym_t.get("avg_slippage_pips", 0.0) or 0.0)
                else:
                    slippage_pips = float(telem.get("recommended_backtest_slippage_pips", 0.0) or 0.0)
            except Exception:
                slippage_pips = 0.0

        slip_price = max(0.0, abs(float(slippage_pips or 0.0)) * pip_size)
        spread_price = max(0.0, float(spread_points) * float(point))
        comm_rt_usd = MT5ExecutionEngine.estimate_commission_roundtrip_usd(sym, 1.0, ticket=0, cfg=cfg)
        if comm_rt_usd <= 0.0:
            comm_px = 0.0
        elif sp_info:
            comm_px = estimate_commission_in_price(sp_info, comm_rt_usd)
        else:
            comm_px = pip_size * 0.35
        comm_r_penalty = comm_px / max(risk_dist, 1e-9)
        market_entry = float(plan_doc.get("market_entry") or entry)
        exec_mode = str(plan_doc.get("order_execution_type", "MARKET")).upper()
        needs_limit_fill = (exec_mode == "LIMIT") and (abs(market_entry - entry) > 1e-9)

        # Descargar hasta 5,000 velas M5 reales (~17 días hábiles) con caché por vela M5 cerrada
        df_m5, m5_cache_hit = self._get_m5_history_cached(engine, sym, count=self.HISTORY_M5_BARS)

        opens = df_m5["open"].to_numpy(dtype=np.float64)
        highs = df_m5["high"].to_numpy(dtype=np.float64)
        lows = df_m5["low"].to_numpy(dtype=np.float64)
        closes = df_m5["close"].to_numpy(dtype=np.float64)

        valid_mask = opens > 0
        tod_mask = valid_mask
        time_matched = False
        if "time" in df_m5.columns and len(df_m5) > 0:
            try:
                times = pd.to_datetime(df_m5["time"])
                mins = (times.dt.hour * 60 + times.dt.minute).to_numpy(dtype=np.int32)
                now_min = int(mins[-1])
                circ_diff = np.minimum(np.abs(mins - now_min), 1440 - np.abs(mins - now_min))
                candidate_mask = valid_mask & (circ_diff <= 60)
                if int(np.sum(candidate_mask)) >= 80:
                    tod_mask = candidate_mask
                    time_matched = True
            except Exception:
                pass

        # Moving Block Bootstrap (bloques contiguos de 6 velas M5 = 30 min para preservar autocorrelación y clustering de volatilidad)
        setup_tag = str(plan_doc.get("setup", "")).lower()
        is_moc_fade_setup = "us_moc_last30_fade" in setup_tag
        horizon_bars = 6 if is_moc_fade_setup else 36
        limit_fill_horizon = 24
        block_len = 6
        n_blocks = max(1, horizon_bars // block_len)

        safe_opens = np.maximum(opens, 1e-9)
        dh_all = (highs - opens) / safe_opens
        dl_all = (lows - opens) / safe_opens
        dc_all = (closes - opens) / safe_opens
        n_available = int(np.sum(tod_mask))

        # Condicionar el inicio de los bloques contiguos (Block Bootstrap) al estado estructural real del setup en df_m5:
        # - Mean Reversion / BB Wick Sniper / US MOC Fade: bloques históricos tras extensión sobre/bajo SMA(20)
        # - ORB Fresco / Retest / Dalton IB30 Retest: ruptura direccional real (cuerpo >= 0.50*ATR_M5 + cierre rompiendo 3 velas previas)
        #   con umbral mínimo anti-overfitting (>= 40 velas condicionadas); si no alcanza, fallback al pool completo de sesión.
        # - WAITING / Sobre-extendido: distribución antitética neutra sin ventaja (E[R] < 0 por costes)
        is_mr_setup = ("vwap_range_mr" in setup_tag) or ("bb_ema_wick" in setup_tag) or is_moc_fade_setup
        is_orb_confirmed = ("fresh" in setup_tag) or ("retest" in setup_tag)

        sma20 = pd.Series(closes).rolling(20, min_periods=5).mean().to_numpy(dtype=np.float64)
        std20 = pd.Series(closes).rolling(20, min_periods=5).std(ddof=0).fillna(1e-9).to_numpy(dtype=np.float64)
        z20 = (closes - sma20) / np.maximum(std20, 1e-9)

        prev_c = np.roll(closes, 1)
        prev_c[0] = closes[0]
        tr_m5 = np.maximum(highs - lows, np.maximum(np.abs(highs - prev_c), np.abs(lows - prev_c)))
        atr_m5_arr = pd.Series(tr_m5).ewm(alpha=1.0 / 14.0, min_periods=1, adjust=False).mean().to_numpy(dtype=np.float64)
        prev3_high = pd.Series(highs).shift(1).rolling(3, min_periods=3).max().to_numpy(dtype=np.float64)
        prev3_low = pd.Series(lows).shift(1).rolling(3, min_periods=3).min().to_numpy(dtype=np.float64)
        body_arr = closes - opens

        max_start = max(2, len(opens) - block_len - 2)
        uncond_starts = np.flatnonzero(tod_mask[:max_start])
        if len(uncond_starts) < 25:
            uncond_starts = np.flatnonzero(valid_mask[:max_start])
        if len(uncond_starts) < 15:
            uncond_starts = np.arange(max_start, dtype=np.int32)

        cond_pool_source = "UNCONDITIONAL_ANTITHETIC"
        cond_fallback_used = False
        raw_cond_count = len(uncond_starts)

        # Bootstrap SIN SESGO DE LOOK-AHEAD:
        # Solo el Bloque 0 (primeros 30 min) se condiciona a barras ESTRICTAMENTE POSTERIORES (k+1) al patrón histórico;
        # los Bloques 1..5 se muestrean sin sesgo direccional en la misma ventana horaria (preserva volatilidad real sin inventar drift).
        if is_mr_setup:
            reversing_bar = (dc_all[:max_start] > 0.0) if is_long else (dc_all[:max_start] < 0.0)
            mr_cond = ((z20[:max_start] <= -0.60) if is_long else (z20[:max_start] >= 0.60)) & reversing_bar
            raw_cond = np.flatnonzero(tod_mask[:max_start] & mr_cond) + 1
            raw_cond = raw_cond[raw_cond <= max_start]
            raw_cond_count = int(len(raw_cond))
            if raw_cond_count >= self.MIN_CONDITIONED_SAMPLES:
                cond_starts = raw_cond
                cond_pool_source = "MR_EXTREME_REVERSAL_STRICT"
            else:
                cond_starts = uncond_starts
                cond_pool_source = "SESSION_FULL_POOL_FALLBACK"
                cond_fallback_used = True
                print(
                    f"[Agent05] {sym} ({side}): muestra MR condicionada insuficiente "
                    f"({raw_cond_count}/{self.MIN_CONDITIONED_SAMPLES} velas) -> "
                    f"fallback limpio al pool completo de sesión ({len(uncond_starts)} velas)."
                )
        elif is_orb_confirmed:
            if is_long:
                orb_cond = (body_arr[:max_start] >= 0.50 * atr_m5_arr[:max_start]) & (closes[:max_start] > prev3_high[:max_start])
            else:
                orb_cond = ((-body_arr[:max_start]) >= 0.50 * atr_m5_arr[:max_start]) & (closes[:max_start] < prev3_low[:max_start])
            raw_cond = np.flatnonzero(tod_mask[:max_start] & orb_cond) + 1
            raw_cond = raw_cond[raw_cond <= max_start]
            raw_cond_count = int(len(raw_cond))
            if raw_cond_count >= self.MIN_CONDITIONED_SAMPLES:
                cond_starts = raw_cond
                cond_pool_source = "SESSION_ORB_BREAKOUT_STRICT"
            else:
                # Candado anti-overfitting (< 40 velas condicionadas): fallback limpio al pool completo de esa sesión
                cond_starts = uncond_starts
                cond_pool_source = "SESSION_FULL_POOL_FALLBACK"
                cond_fallback_used = True
                print(
                    f"[Agent05] {sym} ({side}): muestra ORB condicionada insuficiente "
                    f"({raw_cond_count}/{self.MIN_CONDITIONED_SAMPLES} velas en sesión) -> "
                    f"fallback limpio al pool completo de sesión ({len(uncond_starts)} velas)."
                )
        else:
            cond_starts = uncond_starts

        cond_starts = cond_starts[cond_starts <= max_start]
        if len(cond_starts) < 15:
            cond_starts = uncond_starts

        rng = np.random.default_rng(seed)
        chosen_starts = np.empty((n_replays, n_blocks), dtype=np.int32)
        chosen_starts[:, 0] = cond_starts[rng.integers(0, len(cond_starts), size=n_replays)]
        if n_blocks > 1:
            chosen_starts[:, 1:] = uncond_starts[rng.integers(0, len(uncond_starts), size=(n_replays, n_blocks - 1))]
        idx_matrix = (chosen_starts[:, :, None] + np.arange(block_len, dtype=np.int32)[None, None, :]).reshape(n_replays, horizon_bars)

        raw_s_dh = dh_all[idx_matrix]
        raw_s_dl = dl_all[idx_matrix]
        raw_s_dc = dc_all[idx_matrix]
        # Simetría antitética par/impar (`1::2`) para eliminar drift direccional de 17 días y balancear 50/50 cada mitad IS/OOS:
        # - En setups condicionados (ORB/MR): el Bloque 0 (0:block_len, primeros 30 min) retiene el impulso/reversión real del patrón,
        #   y los Bloques 1..5 (30..180 min) se simetrizan antitéticamente (varianza real de sesión, drift nulo).
        # - En setups no condicionados: todos los bloques se simetrizan antitéticamente en filas impares (`1::2`).
        sampled_dh = raw_s_dh.copy()
        sampled_dl = raw_s_dl.copy()
        sampled_dc = raw_s_dc.copy()
        if is_mr_setup or is_orb_confirmed:
            if horizon_bars > block_len:
                sampled_dh[1::2, block_len:] = -raw_s_dl[1::2, block_len:]
                sampled_dl[1::2, block_len:] = -raw_s_dh[1::2, block_len:]
                sampled_dc[1::2, block_len:] = -raw_s_dc[1::2, block_len:]
        else:
            sampled_dh[1::2, :] = -raw_s_dl[1::2, :]
            sampled_dl[1::2, :] = -raw_s_dh[1::2, :]
            sampled_dc[1::2, :] = -raw_s_dc[1::2, :]

        # Evaluar la curva completa de TPs candidatos con paridad EXACTA de Salidas Escalonadas (solo si TP2 >= 2.0R)
        sep = dict(plan_doc.get("scaled_exit_plan") or {})
        case_id = str(plan_doc.get("case_id") or sep.get("case_id") or "")
        prof = CASE_PROFILES.get(case_id)
        base_r = round(abs(target - entry) / risk_dist, 2)
        cand_rs = [round(float(x), 2) for x in (plan_doc.get("candidate_r_values") or []) if float(x) > 0.2]
        if not cand_rs:
            cand_rs = [base_r]
        elif base_r not in cand_rs and not plan_doc.get("plan_veto", False):
            cand_rs = sorted(set(cand_rs + [base_r]))

        # Coordenadas Bid exactas y simétricas (MT5 OHLC = Bid):
        # - LONG entra en Ask (= Bid + spread) y sale en Bid -> Bid_0 = entry - spread - slip
        # - SHORT entra en Bid (= entry) y sale en Ask (= Bid + spread) -> Bid_0 = entry + slip
        init_price = (
            market_entry
            if needs_limit_fill
            else ((entry - spread_price - slip_price) if is_long else (entry + slip_price))
        )

        def _simulate_for_r(cand_r: float) -> Dict[str, Any]:
            cand_target = (entry + risk_dist * cand_r) if is_long else (entry - risk_dist * cand_r)
            cfg_scaled_sim = bool((cfg or {}).get("enable_scaled_exits", True))
            be_off_sim = (be_trigger_r is not None) and (float(be_trigger_r) <= 0.0)
            p_pct = (float(prof["partial_close_pct"]) if prof else float(sep.get("partial_close_pct", 0.0))) if cfg_scaled_sim else 0.0
            tp1_r_v = (float(prof["tp1_r"]) if prof else float(sep.get("tp1_r", 0.0))) if cfg_scaled_sim else 0.0
            if p_pct > 0.0 and cand_r < (MIN_SCALED_EXIT_FINAL_RR - 1e-6):
                p_pct = 0.0
                tp1_r_v = 0.0
            be_lock_px = float(prof["be_lock_pips"] if prof else sep.get("be_lock_pips", 0.6)) * pip_size + comm_px
            fb_be_r = 99.0 if be_off_sim else float(prof["fallback_be_r"] if prof else (be_trigger_r if be_trigger_r is not None else 1.45))
            trail_start_v = 99.0 if (not enable_trailing or be_off_sim) else float(prof["runner_trail_start_r"] if prof else sep.get("runner_trail_start_r", 1.80))
            trail_keep_v = float(prof["runner_trail_keep_frac"] if prof else sep.get("runner_trail_keep_frac", 0.50))
            tp1_px = ((entry + risk_dist * tp1_r_v) if is_long else (entry - risk_dist * tp1_r_v)) if (p_pct > 0 and tp1_r_v > 0) else 0.0

            cur_prices = np.full(n_replays, init_price, dtype=np.float64)
            sl_arr = np.full(n_replays, stop, dtype=np.float64)
            be_applied = np.zeros(n_replays, dtype=bool)
            partial_hit = np.zeros(n_replays, dtype=bool)
            filled = np.zeros(n_replays, dtype=bool) if needs_limit_fill else np.ones(n_replays, dtype=bool)
            outcome = np.zeros(n_replays, dtype=np.int8)  # 0=abierto, 1=TP2, -1=SL, 2=unfilled, 3=BE/Trail
            exit_prices = np.full(n_replays, entry, dtype=np.float64)
            bars_to_hit = np.full(n_replays, horizon_bars, dtype=np.int32)

            for step in range(horizon_bars):
                active = outcome == 0
                if not np.any(active):
                    break
                was_filled = filled.copy()

                if needs_limit_fill:
                    waiting = active & (~was_filled)
                    if np.any(waiting):
                        w_idx = np.flatnonzero(waiting)
                        if step >= limit_fill_horizon:
                            outcome[w_idx] = 2
                        else:
                            p_w = cur_prices[w_idx]
                            w_high = p_w * (1.0 + sampled_dh[w_idx, step])
                            w_low = p_w * (1.0 + sampled_dl[w_idx, step])
                            w_close = p_w * (1.0 + sampled_dc[w_idx, step])
                            if is_long:
                                touched = (w_low + spread_price) <= entry
                                escaped = (~touched) & (w_high >= cand_target)
                            else:
                                touched = w_high >= entry
                                escaped = (~touched) & ((w_low + spread_price) <= cand_target)
                            outcome[w_idx[escaped]] = 2
                            fill_idx = w_idx[touched]
                            if len(fill_idx) > 0:
                                filled[fill_idx] = True
                                f_high = w_high[touched]
                                f_low = w_low[touched]
                                f_close = w_close[touched]
                                same_bar_sl = (f_low <= sl_arr[fill_idx]) if is_long else ((f_high + spread_price) >= sl_arr[fill_idx])
                                sl_f = fill_idx[same_bar_sl]
                                if len(sl_f) > 0:
                                    outcome[sl_f] = -1
                                    exit_prices[sl_f] = sl_arr[sl_f]
                                    bars_to_hit[sl_f] = step + 1
                                surv = fill_idx[~same_bar_sl]
                                if len(surv) > 0:
                                    cur_prices[surv] = f_close[~same_bar_sl]
                                    if step == horizon_bars - 1:
                                        exit_prices[surv] = f_close[~same_bar_sl]
                            pend_mask = (~touched) & (~escaped)
                            pend_idx = w_idx[pend_mask]
                            if len(pend_idx) > 0:
                                if step + 1 >= limit_fill_horizon:
                                    outcome[pend_idx] = 2
                                else:
                                    cur_prices[pend_idx] = w_close[pend_mask]

                filled_active = active & was_filled
                if not np.any(filled_active):
                    continue

                active_indices = np.flatnonzero(filled_active)
                p_open = cur_prices[active_indices]
                bar_high = p_open * (1.0 + sampled_dh[active_indices, step])
                bar_low = p_open * (1.0 + sampled_dl[active_indices, step])
                bar_close = p_open * (1.0 + sampled_dc[active_indices, step])

                cur_sl_sub = sl_arr[active_indices]
                if is_long:
                    hit_stop = bar_low <= cur_sl_sub
                    hit_target = bar_high >= cand_target
                else:
                    hit_stop = (bar_high + spread_price) >= cur_sl_sub
                    hit_target = (bar_low + spread_price) <= cand_target

                stop_idx = active_indices[hit_stop]
                if len(stop_idx) > 0:
                    was_be = be_applied[stop_idx]
                    outcome[stop_idx] = np.where(was_be, 3, -1)
                    exit_prices[stop_idx] = sl_arr[stop_idx]
                    bars_to_hit[stop_idx] = step + 1

                target_only_mask = hit_target & (~hit_stop)
                target_idx = active_indices[target_only_mask]
                if len(target_idx) > 0:
                    if p_pct > 0.0:
                        partial_hit[target_idx] = True
                    outcome[target_idx] = 1
                    exit_prices[target_idx] = cand_target
                    bars_to_hit[target_idx] = step + 1

                still_open_mask = (~hit_stop) & (~hit_target)
                still_idx = active_indices[still_open_mask]
                if len(still_idx) > 0:
                    if is_long:
                        fav_px = bar_high[still_open_mask]
                        fav_r = (fav_px - entry) / risk_dist
                        if p_pct > 0.0 and tp1_r_v > 0.0:
                            hit_p1 = (~partial_hit[still_idx]) & (fav_px >= tp1_px)
                            if np.any(hit_p1):
                                p1_idx = still_idx[hit_p1]
                                partial_hit[p1_idx] = True
                                be_applied[p1_idx] = True
                                sl_arr[p1_idx] = np.maximum(sl_arr[p1_idx], entry + be_lock_px)
                        elif fb_be_r < 90.0:
                            move_be = (~be_applied[still_idx]) & (fav_r >= fb_be_r)
                            if np.any(move_be):
                                b_idx = still_idx[move_be]
                                sl_arr[b_idx] = np.maximum(sl_arr[b_idx], entry + be_lock_px)
                                be_applied[b_idx] = True
                        if (enable_trailing or p_pct > 0.0) and trail_start_v < 90.0:
                            trail_m = be_applied[still_idx] & (fav_r >= trail_start_v)
                            if np.any(trail_m):
                                t_idx = still_idx[trail_m]
                                new_t = entry + (fav_px[trail_m] - entry) * trail_keep_v
                                sl_arr[t_idx] = np.maximum(sl_arr[t_idx], new_t)
                    else:
                        ask_low_still = bar_low[still_open_mask] + spread_price
                        fav_r = (entry - ask_low_still) / risk_dist
                        if p_pct > 0.0 and tp1_r_v > 0.0:
                            hit_p1 = (~partial_hit[still_idx]) & (ask_low_still <= tp1_px)
                            if np.any(hit_p1):
                                p1_idx = still_idx[hit_p1]
                                partial_hit[p1_idx] = True
                                be_applied[p1_idx] = True
                                sl_arr[p1_idx] = np.minimum(sl_arr[p1_idx], entry - be_lock_px)
                        elif fb_be_r < 90.0:
                            move_be = (~be_applied[still_idx]) & (fav_r >= fb_be_r)
                            if np.any(move_be):
                                b_idx = still_idx[move_be]
                                sl_arr[b_idx] = np.minimum(sl_arr[b_idx], entry - be_lock_px)
                                be_applied[b_idx] = True
                        if (enable_trailing or p_pct > 0.0) and trail_start_v < 90.0:
                            trail_m = be_applied[still_idx] & (fav_r >= trail_start_v)
                            if np.any(trail_m):
                                t_idx = still_idx[trail_m]
                                new_t = entry - (entry - ask_low_still[trail_m]) * trail_keep_v
                                sl_arr[t_idx] = np.minimum(sl_arr[t_idx], new_t)

                    cur_prices[still_idx] = bar_close[still_open_mask]
                    if step == horizon_bars - 1:
                        exit_prices[still_idx] = bar_close[still_open_mask] if is_long else (bar_close[still_open_mask] + spread_price)

            r_multiples = np.zeros(n_replays, dtype=np.float64)
            if np.any(filled):
                runner_r = ((exit_prices[filled] - entry) / risk_dist) if is_long else ((entry - exit_prices[filled]) / risk_dist)
                if p_pct > 0.0 and tp1_r_v > 0.0:
                    p_hit_f = partial_hit[filled]
                    combined_r = np.where(p_hit_f, p_pct * tp1_r_v + (1.0 - p_pct) * runner_r, runner_r)
                    r_multiples[filled] = combined_r - comm_r_penalty
                else:
                    r_multiples[filled] = runner_r - comm_r_penalty

            # Split-Half Cross-Validation (elimina Winner's Curse / sobreajuste in-sample al elegir θ*):
            # - Mitad In-Sample [0 : split_idx] (5,000 caminos): elige el candidato `best_r` (θ*).
            # - Mitad Out-of-Sample [split_idx : n_replays] (5,000 caminos independientes): reporta E[R] y probabilidades a Agent07.
            use_oos_split = (n_replays >= 200) and (len(cand_rs) > 1)
            split_idx = (n_replays // 2) if use_oos_split else 0
            sel_r_slice = r_multiples[:split_idx] if use_oos_split else r_multiples
            sel_f_slice = filled[:split_idx] if use_oos_split else filled
            sel_out_slice = outcome[:split_idx] if use_oos_split else outcome
            sel_phit_slice = partial_hit[:split_idx] if use_oos_split else partial_hit
            if np.any(sel_f_slice):
                sel_p_green = float(np.mean(sel_r_slice[sel_f_slice] > 0) * 100.0)
                sel_p_tp2 = float(np.mean(sel_out_slice[sel_f_slice] == 1) * 100.0)
                sel_p_tp1 = float(np.mean(sel_phit_slice[sel_f_slice]) * 100.0) if (p_pct > 0.0 and tp1_r_v > 0.0) else sel_p_tp2
            else:
                sel_p_green = sel_p_tp2 = sel_p_tp1 = 0.0
            sel_avg_r = float(np.mean(sel_r_slice))

            eval_r = r_multiples[split_idx:]
            eval_f = filled[split_idx:]
            eval_out = outcome[split_idx:]
            eval_phit = partial_hit[split_idx:]
            eval_tbars = bars_to_hit[split_idx:]

            fill_rate_v = float(np.mean(eval_f) * 100.0)
            if np.any(eval_f):
                p_tp2_v = float(np.mean(eval_out[eval_f] == 1) * 100.0)
                p_tp1_v = float(np.mean(eval_phit[eval_f]) * 100.0) if (p_pct > 0.0 and tp1_r_v > 0.0) else p_tp2_v
                p_stop_v = float(np.mean(eval_out[eval_f] == -1) * 100.0)
                p_be_v = float(np.mean(eval_out[eval_f] == 3) * 100.0)
                p_neither_v = float(np.mean(eval_out[eval_f] == 0) * 100.0)
                p_green_v = float(np.mean(eval_r[eval_f] > 0) * 100.0)
                cond_avg_r_v = float(np.mean(eval_r[eval_f]))
            else:
                p_tp2_v = p_tp1_v = p_stop_v = p_be_v = p_neither_v = p_green_v = cond_avg_r_v = 0.0

            t_bars = eval_tbars[(eval_out == 1) & eval_f]
            med_min = int(np.median(t_bars) * 5) if len(t_bars) > 0 else 0
            return {
                "r": cand_r,
                "target_price": round(cand_target, digits),
                "scaled_enabled": p_pct > 0.0 and tp1_r_v > 0.0,
                "tp1_r": tp1_r_v,
                "fill_rate_pct": round(fill_rate_v, 1),
                "p_target_pct": round(p_tp2_v, 1),
                "p_tp1_pct": round(p_tp1_v, 1),
                "p_stop_pct": round(p_stop_v, 1),
                "p_be_pct": round(p_be_v, 1),
                "p_neither_pct": round(p_neither_v, 1),
                "p_green_pct": round(p_green_v, 1),
                "selection_avg_r": round(sel_avg_r, 3),
                "selection_p_green_pct": round(sel_p_green, 1),
                "selection_p_target_pct": round(sel_p_tp2, 1),
                "selection_p_tp1_pct": round(sel_p_tp1, 1),
                "avg_r": round(float(np.mean(eval_r)), 3),
                "cond_avg_r": round(cond_avg_r_v, 3),
                "median_r": round(float(np.median(eval_r)), 3),
                "p10_r": round(float(np.percentile(eval_r, 10)), 2),
                "p90_r": round(float(np.percentile(eval_r, 90)), 2),
                "median_minutes_to_target": med_min,
            }

        tp_curve_full = [_simulate_for_r(r_cand) for r_cand in cand_rs]
        # Seleccionar θ* estrictamente sobre la mitad In-Sample (incluyendo piso realista >= 12% sobre IS)
        # y exigir margen >= +0.03R sobre base_r; el `avg_r` reportado a Agent07 proviene 100% de la mitad OOS.
        realistic = [row for row in tp_curve_full if max(row["selection_p_tp1_pct"], row["selection_p_target_pct"]) >= 12.0]
        pool = realistic if realistic else tp_curve_full
        best_row = max(pool, key=lambda x: (x["selection_avg_r"], x["selection_p_green_pct"]))
        base_row = next((row for row in pool if abs(float(row["r"]) - base_r) < 1e-6), None)
        if base_row is not None and best_row is not base_row:
            if (float(best_row["selection_avg_r"]) - float(base_row["selection_avg_r"])) < 0.03:
                best_row = base_row

        avg_r = float(best_row["avg_r"])
        verdict_en, verdict_es = self._verdict_from_avg_r(avg_r)

        tm_doc = {
            "agent": self.name,
            "symbol": sym,
            "side": side,
            "case_id": case_id,
            "entry": entry,
            "stop": stop,
            "target": best_row["target_price"],
            "reward_risk": best_row["r"],
            "optimized_r": best_row["r"],
            "scaled_exit_modeled": best_row["scaled_enabled"],
            "tp1_r_modeled": best_row["tp1_r"],
            "replays": n_replays,
            "seed": seed,
            "m5_bars_analyzed": int(n_available),
            "m5_total_bars_loaded": int(len(df_m5)),
            "m5_cache_hit": bool(m5_cache_hit),
            "conditioned_sample_count": int(raw_cond_count),
            "conditioned_pool_source": cond_pool_source,
            "conditioned_fallback_used": bool(cond_fallback_used),
            "time_of_day_matched": time_matched,
            "order_execution_type": exec_mode,
            "spread_points_modeled": round(float(spread_points or 0.0), 1),
            "commission_price_modeled": round(float(comm_px), digits + 2),
            "slippage_pips_modeled": round(float(slippage_pips or 0.0), 2),
            "be_trigger_r": be_trigger_r,
            "enable_trailing": enable_trailing,
            "fill_rate_pct": best_row["fill_rate_pct"],
            "conditional_filled_avg_r": best_row["cond_avg_r"],
            "horizon_minutes": horizon_bars * 5,
            "p_target_pct": best_row["p_target_pct"],
            "p_tp1_pct": best_row["p_tp1_pct"],
            "p_stop_pct": best_row["p_stop_pct"],
            "p_be_pct": best_row["p_be_pct"],
            "p_neither_pct": best_row["p_neither_pct"],
            "p_green_pct": best_row["p_green_pct"],
            "avg_r": best_row["avg_r"],
            "median_r": best_row["median_r"],
            "p10_r": best_row["p10_r"],
            "p90_r": best_row["p90_r"],
            "median_minutes_to_target": best_row["median_minutes_to_target"],
            "tp_curve": [
                {
                    "r": x["r"],
                    "tp": x["target_price"],
                    "avg_r": x["avg_r"],
                    "p_tp1": x["p_tp1_pct"],
                    "p_tp2": x["p_target_pct"],
                    "p_stop": x["p_stop_pct"],
                    "p_green": x["p_green_pct"],
                }
                for x in tp_curve_full
            ],
            "verdict": verdict_en,
            "verdict_es": verdict_es,
        }
        write_json_atomic(TIMEMACHINE_PATH, tm_doc)
        return tm_doc


class Agent06_TraderBudget:
    """
    Agente 06 (`/trader-budget`):
    Calcula el tamaño exacto de la posición en Lotes de MetaTrader 5 sobre Capital Vivo (`min(balance, equity)`)
    incorporando el 0.50% inmutable en fondeo y la comisión estimada round-trip.
    Escribe `trader/orders.json`.
    """

    name = "Agente 06 (/trader-budget · Lotaje Exacto sobre Capital Vivo)"

    def run(
        self,
        engine: MT5ExecutionEngine,
        plan_doc: Dict[str, Any],
        specs: Dict[str, Any],
        account_info: Dict[str, Any],
        cfg: Dict[str, Any],
        regime: str = "UNKNOWN",
    ) -> Dict[str, Any]:
        balance = float(account_info.get("balance") or cfg.get("starting_balance_usd") or 15000.0)
        equity = float(account_info.get("equity") or balance)
        live_capital = max(1.0, min(balance, equity))
        sym = plan_doc["symbol"]
        setup_name = str(plan_doc.get("setup", "orb"))

        risk_plan = get_learning_engine().compute_dynamic_risk_plan(
            balance=balance,
            equity=equity,
            cfg=cfg,
            symbol=sym,
            setup=setup_name,
            regime=regime,
        )
        desired_risk_usd = float(risk_plan["recommended_risk_usd"])

        side = plan_doc["side"]
        entry = float(plan_doc["entry"])
        stop = float(plan_doc["stop"])
        target = float(plan_doc["target"])
        sl_dist = abs(entry - stop)
        tp_dist = abs(target - entry)

        tick_size = float(specs.get("trade_tick_size") or 0.0)
        tick_value = float(specs.get("trade_tick_value") or 0.0)
        vol_min = float(specs.get("volume_min") or 0.01)
        vol_max = float(specs.get("volume_max") or 100.0)
        vol_step = float(specs.get("volume_step") or 0.01)
        if vol_step <= 0.0:
            vol_step = 0.01

        sizing_veto_reasons: List[str] = []
        if tick_size <= 0.0 or tick_value <= 0.0:
            sizing_veto_reasons.append(
                f"sizing_specs_invalid: trade_tick_size={tick_size} o trade_tick_value={tick_value} inválidos para {sym}."
            )
        if sl_dist <= 0.0:
            sizing_veto_reasons.append(
                f"sizing_sl_invalid: Distancia al SL nula (entry={entry}, stop={stop}) para {sym}."
            )

        comm_per_lot_rt = MT5ExecutionEngine.estimate_commission_roundtrip_usd(sym, 1.0, ticket=0, cfg=cfg)
        min_lot_note = ""
        if sizing_veto_reasons:
            # Fail-closed: jamás inventar pérdida por lote (antes usaba fallback arbitrario 100.0)
            sized_lots = 0.0
            estimated_comm_usd = 0.0
            actual_max_loss_usd = 0.0
            expected_gain_tp_usd = 0.0
        else:
            sl_loss_per_one_lot = (sl_dist / tick_size) * tick_value
            total_loss_per_one_lot = sl_loss_per_one_lot + comm_per_lot_rt
            gain_per_one_lot = (tp_dist / tick_size) * tick_value

            raw_lots = desired_risk_usd / total_loss_per_one_lot if total_loss_per_one_lot > 0 else 0.0
            step_str = f"{vol_step:.8f}".rstrip("0").rstrip(".")
            vol_decimals = len(step_str.split(".")[1]) if "." in step_str else 0
            vol_decimals = max(2, min(vol_decimals, 6))
            steps = math.floor((raw_lots + 1e-9) / vol_step)
            sized_lots = round(steps * vol_step, vol_decimals)

            if sized_lots < vol_min:
                sized_lots = vol_min
                min_lot_note = f"Ajustado al lote mínimo permitido ({vol_min} lotes)"
            elif sized_lots > vol_max:
                sized_lots = vol_max

            estimated_comm_usd = round(sized_lots * comm_per_lot_rt, 2)
            actual_max_loss_usd = round(sized_lots * sl_loss_per_one_lot + estimated_comm_usd, 2)
            expected_gain_tp_usd = round(max(0.0, sized_lots * gain_per_one_lot - estimated_comm_usd), 2)

        est_margin_usd = 0.0
        try:
            if sized_lots > 0.0 and engine is not None and hasattr(engine, "calc_order_margin"):
                est_margin_usd = float(engine.calc_order_margin(sym, side, sized_lots, entry))
        except Exception:
            est_margin_usd = 0.0

        is_range_mr = setup_name in ("vwap_range_mr_long", "vwap_range_mr_short")
        order_exec_mode = (
            str(plan_doc.get("order_execution_type", "MARKET")).upper()
            if is_range_mr
            else str(cfg.get("order_execution_type", plan_doc.get("order_execution_type", "MARKET"))).upper()
        )
        eff_plan_veto = bool(plan_doc.get("plan_veto", False)) or bool(sizing_veto_reasons)
        eff_plan_veto_reasons = list(plan_doc.get("plan_veto_reasons") or []) + sizing_veto_reasons

        order_proposal = {
            "symbol": sym,
            "side": side,
            "setup": setup_name,
            "case_id": plan_doc.get("case_id", ""),
            "case_name_es": plan_doc.get("case_name_es", ""),
            "min_rr_required": float(plan_doc.get("min_rr_required", 1.25)),
            "plan_veto": eff_plan_veto,
            "plan_veto_reasons": eff_plan_veto_reasons,
            "tp_limiting_factor": plan_doc.get("tp_limiting_factor", ""),
            "nearest_liquidity_wall": plan_doc.get("nearest_liquidity_wall", "NONE"),
            "scaled_exit_plan": dict(plan_doc.get("scaled_exit_plan") or {}),
            "volume": sized_lots,
            "type": "limit" if order_exec_mode == "LIMIT" else "market",
            "entry": entry,
            "limit_price": float(plan_doc.get("limit_price", entry)),
            "sl": stop,
            "tp": target,
            "sl_pips": plan_doc["sl_pips"],
            "tp_pips": plan_doc["tp_pips"],
            "reward_risk": plan_doc["reward_risk"],
            "live_capital_usd": round(live_capital, 2),
            "risk_pct_applied": risk_plan["effective_pct"],
            "desired_risk_usd": round(desired_risk_usd, 2),
            "estimated_commission_usd": estimated_comm_usd,
            "estimated_margin_usd": round(est_margin_usd, 2),
            "max_loss_usd": actual_max_loss_usd,
            "potential_profit_usd": expected_gain_tp_usd,
            "flat_by": plan_doc.get("flat_by", "15:55"),
            "min_lot_note": min_lot_note,
            "risk_mode_label": risk_plan["mode_label"],
            "capital_phase": risk_plan["capital_phase"],
            "dd_throttle": risk_plan["dd_throttle"],
            "learning_multiplier": risk_plan["learning_multiplier"],
            "why": (
                f"{setup_name} en {sym}: {sized_lots:.2f} lotes "
                f"(Riesgo={risk_plan['effective_pct']:.2f}%=${actual_max_loss_usd:.2f} incl. com ${estimated_comm_usd:.2f} "
                f"| TP=+${expected_gain_tp_usd:.2f}, R:R 1:{plan_doc['reward_risk']})"
            ),
        }
        order_proposal["fingerprint"] = order_fingerprint(order_proposal)

        orders_doc = {
            "agent": self.name,
            "created_at_venezuela": get_venezuela_now().strftime("%Y-%m-%d %H:%M:%S"),
            "status": "proposed",
            "account_balance_usd": balance,
            "account_equity_usd": equity,
            "live_capital_usd": round(live_capital, 2),
            "configured_risk_per_trade_usd": round(desired_risk_usd, 2),
            "risk_plan": risk_plan,
            "orders": [order_proposal],
        }
        write_json_atomic(ORDERS_PATH, orders_doc)
        return orders_doc


class Agent07_TraderRisk:
    """
    Agente 07 (`/trader-risk` - BLINDAJE INMUTABLE FOR TRADERS & GUÍA DE FONDEO):
    Candados duros inmutables (`Final`):
    - Riesgo fijo: 0.50% sobre capital vivo min(balance, equity)
    - Máximo 6 trades/día
    - Disyuntor diario -2.00% DLL o 3 Stop Loss en el día (reseteo 00:00 Server Time con equidad flotante)
    - Drawdown máximo estático -8.0%
    - Tope de margen proyectado <= 35.0% (límite oficial prop firm 40%)
    - Filtro de spread máximo saludable, primer minuto de sesión y correlación en el mismo minuto
    - Escudo Post-Meta (Target Lock +8.0% Fase 1 / +5.0% Fase 2)
    - Re-entrada inteligente tras cierre en BE+ (máx 1/día tras cooldown 30m)
    """

    name = "Agente 07 (/trader-risk · Blindaje Inmutable For Traders)"

    HARD_LOCK_RISK_PCT: Final[float] = 0.50
    HARD_LOCK_MAX_ADAPTIVE_RISK_PCT: Final[float] = 0.50
    HARD_LOCK_MAX_DAILY_TRADES: Final[int] = 6
    HARD_LOCK_DAILY_LOSS_PCT: Final[float] = 2.00
    HARD_LOCK_MAX_DAILY_SL_COUNT: Final[int] = 3
    HARD_LOCK_STATIC_MAX_DD_PCT: Final[float] = 8.0
    HARD_LOCK_MAX_MARGIN_USED_PCT: Final[float] = 35.0
    HARD_LOCK_PHASE1_TARGET_PCT: Final[float] = 8.0
    HARD_LOCK_PHASE2_TARGET_PCT: Final[float] = 5.0
    HARD_LOCK_BE_REENTRY_COOLDOWN_MIN: Final[int] = 30
    HARD_LOCK_MAX_REENTRIES_PER_SYM_DAY: Final[int] = 1
    MAX_HEALTHY_SPREAD_PIPS: Final[Dict[str, float]] = {
        "EURUSD": 0.8,
        "USDJPY": 1.0,
        "GBPUSD": 1.2,
        "USDCAD": 1.2,
        "XAUUSD": 2.5,
        "US100": 3.5,
        "USTEC": 3.5,
        "NAS100": 3.5,
        "US500": 1.5,
        "SPX500": 1.5,
        "US30": 4.5,
        "GER30": 2.0,
        "GER40": 2.0,
        "DE40": 2.0,
    }

    @staticmethod
    def _is_in_killzone(now_ven: dt.datetime) -> Tuple[bool, bool]:
        """Retorna `(is_weekend, in_killzone)` en Hora Venezuela (UTC-4), sincronizado con DST de NY."""
        wd = now_ven.weekday()
        cur_hour = now_ven.hour + now_ven.minute / 60.0
        is_us_dst = False
        try:
            now_utc = (now_ven + dt.timedelta(hours=4)).replace(tzinfo=dt.timezone.utc)
            if get_dst_session_profile is not None:
                prof = get_dst_session_profile(now_utc)
                is_us_dst = int(prof.get("ny_offset_h", -5)) == -4
        except Exception:
            is_us_dst = False
        market_boundary_vnz = 17.0 if is_us_dst else 18.0
        is_weekend = (
            (wd == 5)
            or (wd == 4 and cur_hour >= market_boundary_vnz)
            or (wd == 6 and cur_hour < market_boundary_vnz)
        )
        in_kz = (
            (3.0 <= cur_hour < 6.5)
            or (8.0 <= cur_hour < 11.5)
            or (13.5 <= cur_hour < 16.0)
            or (20.0 <= cur_hour < 23.5)
        )
        return is_weekend, in_kz

    @staticmethod
    def _is_in_session_open_window(now_ven: dt.datetime, use_dynamic_dst: bool = True) -> bool:
        """Ventanas post-apertura institucional ajustadas por DST."""
        if use_dynamic_dst and get_dst_session_open_hours_utc is not None:
            dt_utc = (now_ven + dt.timedelta(hours=4)).replace(tzinfo=dt.timezone.utc)
            return dt_utc.hour in get_dst_session_open_hours_utc(dt_utc)

        cur_hour = now_ven.hour + now_ven.minute / 60.0
        return (
            (3.0 <= cur_hour < 5.0)
            or (9.0 <= cur_hour < 11.0)
            or (21.0 <= cur_hour < 23.0)
        )

    @staticmethod
    def _fallback_pending_orders() -> List[Dict[str, Any]]:
        try:
            raw_orders = mt5.orders_get()
            if not raw_orders:
                return []
            buy_types = {
                getattr(mt5, "ORDER_TYPE_BUY", 0),
                getattr(mt5, "ORDER_TYPE_BUY_LIMIT", 2),
                getattr(mt5, "ORDER_TYPE_BUY_STOP", 4),
                getattr(mt5, "ORDER_TYPE_BUY_STOP_LIMIT", 6),
            }
            return [
                {
                    "ticket": int(getattr(o, "ticket", 0)),
                    "symbol": str(getattr(o, "symbol", "")),
                    "side": "BUY" if int(getattr(o, "type", -1)) in buy_types else "SELL",
                    "volume": float(getattr(o, "volume_current", 0.0) or 0.0),
                }
                for o in raw_orders
            ]
        except Exception:
            return []

    @staticmethod
    def _sync_server_day_state(
        srv_now: dt.datetime,
        balance: float,
        equity: float,
        persist: bool = True,
        realized_today_pnl: float = 0.0,
    ) -> Dict[str, Any]:
        """Sincroniza el corte diario exacto a las 00:00 Server Time (reconstruyendo apertura si se reinicia a mitad de día)."""
        srv_date = srv_now.date().isoformat()
        state = read_json_safe(SERVER_DAY_STATE_PATH, {}) if persist else {}
        if not isinstance(state, dict):
            state = {}
        if state.get("server_date") != srv_date:
            day_open_bal = round(float(balance) - float(realized_today_pnl or 0.0), 2)
            state = {
                "server_date": srv_date,
                "day_open_balance": day_open_bal,
                "day_open_equity": round(max(day_open_bal, float(equity)), 2),
                "day_reference_capital": round(max(day_open_bal, float(balance), float(equity)), 2),
                "last_entry_server_ts": 0,
            }
            if persist:
                write_json_atomic(SERVER_DAY_STATE_PATH, state)
        return state

    @staticmethod
    def record_last_entry_server_time(srv_now: dt.datetime) -> None:
        srv_ts = int(srv_now.replace(tzinfo=dt.timezone.utc).timestamp())
        state = read_json_safe(SERVER_DAY_STATE_PATH, {}) or {}
        if not isinstance(state, dict):
            state = {}
        state["last_entry_server_ts"] = srv_ts
        write_json_atomic(SERVER_DAY_STATE_PATH, state)

    @staticmethod
    def _inspect_server_day_history(
        srv_now: dt.datetime,
        canon_sym: str,
        proposed_risk_usd: float,
        open_pids: Optional[set] = None,
    ) -> Dict[str, Any]:
        """
        Agrupa los cierres reales desde las 00:00 Server Time (P&L, SLs, salidas en BE+ y cooldown).
        Si `open_pids` contiene un ticket aún abierto tras toma parcial 50%, suma su P&L realizado
        al cálculo diario de DLL pero NO lo cuenta doblemente en `closed_trades_count`.
        """
        srv_midnight = dt.datetime(srv_now.year, srv_now.month, srv_now.day)
        srv_midnight_ts = int(srv_midnight.replace(tzinfo=dt.timezone.utc).timestamp())
        srv_now_ts = int(srv_now.replace(tzinfo=dt.timezone.utc).timestamp())
        open_set = set(open_pids) if open_pids else set()

        closed_positions: Dict[int, Dict[str, Any]] = {}
        partial_open_realized_pnl = 0.0
        recent_sym_exits: List[Tuple[int, float, bool]] = []
        history_unavailable = False
        history_error = ""
        try:
            with MT5_GLOBAL_LOCK:
                deals = mt5.history_deals_get(srv_midnight_ts - 7200, srv_now_ts + 86400)
                if deals is None:
                    err_info = None
                    try:
                        err_info = mt5.last_error()
                    except Exception:
                        err_info = None
                    history_unavailable = True
                    history_error = f"mt5.history_deals_get() devolvió None (last_error={err_info})"
            if deals:
                by_pos: Dict[int, List[Any]] = {}
                for d in deals:
                    pid = int(getattr(d, "position_id", 0) or getattr(d, "ticket", 0) or 0)
                    if pid <= 0:
                        continue
                    if int(getattr(d, "type", -1)) in (0, 1):
                        by_pos.setdefault(pid, []).append(d)

                for pid, p_deals in by_pos.items():
                    closes = [d for d in p_deals if is_real_trade_close_deal(d)]
                    if not closes:
                        continue
                    last_c = max(closes, key=lambda x: int(getattr(x, "time", 0)))
                    close_ts = int(getattr(last_c, "time", 0))
                    net_pnl = sum(
                        float(getattr(d, "profit", 0.0)) + float(getattr(d, "commission", 0.0)) + float(getattr(d, "swap", 0.0))
                        for d in p_deals
                    )
                    if pid in open_set:
                        if close_ts >= srv_midnight_ts:
                            partial_open_realized_pnl += net_pnl
                        continue

                    sym_c = canonical_symbol(str(getattr(last_c, "symbol", "")))
                    reason_code = int(getattr(last_c, "reason", 0) or 0)
                    sl_reason_const = getattr(mt5, "DEAL_REASON_SL", 4)
                    is_be_plus = (net_pnl >= 0.0) and (
                        reason_code == sl_reason_const or net_pnl <= max(2.0, proposed_risk_usd * 0.45)
                    )

                    if sym_c == canon_sym:
                        recent_sym_exits.append((close_ts, round(net_pnl, 2), bool(is_be_plus)))

                    if close_ts >= srv_midnight_ts:
                        sl_loss_floor = max(2.0, float(proposed_risk_usd or 0.0) * 0.15)
                        closed_positions[pid] = {
                            "symbol": sym_c,
                            "close_ts": close_ts,
                            "net_pnl": round(net_pnl, 2),
                            "is_sl_loss": net_pnl < -sl_loss_floor,
                            "is_be_plus": bool(is_be_plus),
                        }
        except Exception as exc:
            history_unavailable = True
            history_error = str(exc)

        realized_today_pnl = round(sum(v["net_pnl"] for v in closed_positions.values()) + partial_open_realized_pnl, 2)
        daily_sl_count = sum(1 for v in closed_positions.values() if v["is_sl_loss"])
        sym_today = sorted([v for v in closed_positions.values() if v["symbol"] == canon_sym], key=lambda x: x["close_ts"])
        be_exits_today = [v for v in sym_today[:-1] if v["is_be_plus"]] if len(sym_today) > 1 else []

        recent_sym_exits.sort(key=lambda x: x[0])
        last_exit = recent_sym_exits[-1] if recent_sym_exits else None

        return {
            "srv_now_ts": srv_now_ts,
            "closed_trades_count": len(closed_positions),
            "realized_today_pnl": realized_today_pnl,
            "daily_sl_count": daily_sl_count,
            "sym_reentries_used_today": len(be_exits_today),
            "last_sym_exit": last_exit,
            "history_unavailable": history_unavailable,
            "history_error": history_error,
        }

    def run(
        self,
        orders_doc: Dict[str, Any],
        timemachine_doc: Dict[str, Any],
        specs: Dict[str, Any],
        account_info: Dict[str, Any],
        open_positions: List[Dict[str, Any]],
        cfg: Dict[str, Any],
        pending_orders: Optional[List[Dict[str, Any]]] = None,
        news_doc: Optional[Dict[str, Any]] = None,
        regime_info: Optional[Dict[str, Any]] = None,
        learning_eval: Optional[Dict[str, Any]] = None,
        engine: Optional[MT5ExecutionEngine] = None,
        server_now: Optional[dt.datetime] = None,
        now_ven_override: Optional[dt.datetime] = None,
    ) -> Dict[str, Any]:
        now_ven = now_ven_override or get_venezuela_now()
        srv_now = server_now or (
            engine.get_server_time()
            if engine is not None and hasattr(engine, "get_server_time")
            else dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)
        )
        today_str = srv_now.date().isoformat()
        orders = orders_doc.get("orders", [])
        if not orders:
            return {"verdict": "BLOCK", "reasons": ["No hay órdenes propuestas en trader/orders.json"]}

        o = orders[0]
        sym = o["symbol"]
        canon_sym = canonical_symbol(sym)
        side = o["side"]
        setup_up = str(o.get("setup", "")).lower()
        is_range_trade = setup_up.startswith("vwap_range_mr")
        is_bb_wick_trade = setup_up.startswith("bb_ema_wick")
        is_ib30_trade = setup_up.startswith("us100_ib30_retest")
        is_moc_fade_trade = setup_up.startswith("us_moc_last30_fade")
        account_mode = str(cfg.get("account_mode", "PROP_FIRM")).upper()
        is_prop_firm = account_mode == "PROP_FIRM"

        reasons: List[str] = []
        warnings: List[str] = []
        info: List[str] = []

        balance = float(account_info.get("balance") or cfg.get("starting_balance_usd") or 15000.0)
        equity = float(account_info.get("equity") or balance)
        live_capital = max(1.0, min(balance, equity))
        floating_pnl = equity - balance
        pending_list = pending_orders if pending_orders is not None else self._fallback_pending_orders()
        account_badge = get_account_badge(cfg, balance)

        persist_state = not bool(cfg.get("_is_synthetic_test", False))
        day_state = self._sync_server_day_state(srv_now, balance, equity, persist=persist_state)
        day_reference_capital = float(day_state.get("day_reference_capital") or max(balance, equity))

        # 0. Verificar Fin de Semana, Corte de Viernes (sincronizado con friday_cutoff_vnz + DST) y Ventana de Apertura
        is_weekend, in_kz = self._is_in_killzone(now_ven)
        fri_status = get_friday_cutoff_status(now_ven, cfg)
        is_friday_cutoff = bool(fri_status["is_entry_cutoff"])
        allow_24_5 = bool(cfg.get("allow_24_5_killzones", False))
        session_open_only = bool(cfg.get("session_open_hours_only", True))
        use_dst = bool(cfg.get("use_dynamic_dst_sessions", True))
        enable_range_strategy = bool(cfg.get("enable_range_strategy", True))

        if use_dst and get_dst_session_profile is not None:
            now_utc_dst = (
                (now_ven_override + dt.timedelta(hours=4)).replace(tzinfo=dt.timezone.utc)
                if now_ven_override is not None
                else None
            )
            dst_prof = get_dst_session_profile(now_utc_dst)
            in_open_win = bool(dst_prof["in_open_window"])
            is_pre_open_block = bool(dst_prof.get("in_pre_open_block", False))
            is_rollover = bool(dst_prof["is_rollover_utc"])
            season_lbl = str(dst_prof["season_label"])
        else:
            in_open_win = self._is_in_session_open_window(now_ven, use_dynamic_dst=False)
            h_u = srv_now.hour
            is_pre_open_block = h_u in {0, 6, 12, 20}
            is_rollover = h_u in (21, 22, 23)
            season_lbl = "Estático"

        _dt_u_risk = (
            (now_ven_override + dt.timedelta(hours=4)).replace(tzinfo=dt.timezone.utc)
            if now_ven_override is not None
            else dt.datetime.now(dt.timezone.utc)
        )
        is_us_idx_risk = bool(is_us_index_symbol is not None and is_us_index_symbol(canon_sym))
        nyse_win_risk = get_nyse_cash_open_window_utc(_dt_u_risk) if (is_us_idx_risk and get_nyse_cash_open_window_utc is not None) else None

        if is_weekend:
            reasons.append(
                f"weekend_closed: Mercado Forex cerrado en fin de semana ({now_ven.strftime('%A %I:%M %p')} VNZ)."
            )
        elif is_friday_cutoff:
            reasons.append(
                f"friday_cutoff: Viernes desde las {fri_status['cutoff_hhmm']} VNZ ({now_ven.strftime('%I:%M %p')} VNZ) bloqueado para evitar gaps de fin de semana."
            )
        elif is_us_idx_risk and (is_range_trade or is_bb_wick_trade):
            reasons.append(
                f"index_strategy_filter: {canon_sym} solo opera motores dedicados de índices US (VWAP Range MR y BB+EMA Wick deshabilitados en índices)."
            )
        elif is_ib30_trade and (not bool(cfg.get("enable_us100_ib30_retest", True))):
            reasons.append("us100_ib30_disabled: Motor US100_IB30_RETEST desactivado en configuración.")
        elif is_moc_fade_trade and (not bool(cfg.get("enable_us_moc_last30_fade", True))):
            reasons.append("us_moc_fade_disabled: Motor US_MOC_LAST30_FADE desactivado en configuración.")
        elif is_us_idx_risk and (not allow_24_5):
            if nyse_win_risk is not None:
                if is_ib30_trade and not nyse_win_risk.get("in_ib30_window", False):
                    reasons.append(
                        f"nyse_ib30_window: {canon_sym} IB30 Retest solo opera de 10:00-12:40 {nyse_win_risk['ny_tz_label']} (actual {nyse_win_risk['ny_local_str']} NY)."
                    )
                elif is_moc_fade_trade and not nyse_win_risk.get("in_moc_window", False):
                    reasons.append(
                        f"nyse_moc_window: {canon_sym} MOC Last-30m Fade solo opera de 15:25-15:40 {nyse_win_risk['ny_tz_label']} Lun-Jue (actual {nyse_win_risk['ny_local_str']} NY)."
                    )
                elif (not is_ib30_trade) and (not is_moc_fade_trade) and not nyse_win_risk["in_nyse_window"]:
                    reasons.append(
                        f"nyse_index_window: {canon_sym} solo opera en apertura cash NYSE (09:30-11:30 {nyse_win_risk['ny_tz_label']}; actual {nyse_win_risk['ny_local_str']} NY)."
                    )
        elif is_range_trade:
            if not enable_range_strategy:
                reasons.append("range_disabled: Motor lateral VWAP Mean Reversion desactivado en configuración.")
            elif is_rollover:
                reasons.append(
                    f"rollover_filter: Ventana de rollover (21:00-23:59 UTC · {now_ven.strftime('%I:%M %p')} VNZ) bloqueada."
                )
            elif is_pre_open_block:
                reasons.append(
                    f"pre_open_filter: Ventana 1h previa a apertura DST ({season_lbl} · {now_ven.strftime('%I:%M %p')} VNZ) bloqueada."
                )
            elif in_open_win:
                reasons.append(
                    f"session_filter: VWAP Range MR ({season_lbl}) opera solo FUERA de aperturas ORB institucionales."
                )
        elif is_bb_wick_trade:
            if not bool(cfg.get("enable_bb_ema_wick", False)):
                reasons.append("bb_ema_wick_disabled: Motor BB_EMA_WICK desactivado por auditoría cuantitativa (enable_bb_ema_wick=false).")
            elif canon_sym == "EURUSD":
                reasons.append("symbol_filter: EURUSD deshabilitado en motor BB+EMA Wick por esperanza histórica negativa.")
            elif is_rollover:
                reasons.append(
                    f"rollover_filter: Ventana de rollover (21:00-23:59 UTC · {now_ven.strftime('%I:%M %p')} VNZ) bloqueada."
                )
            elif is_pre_open_block:
                reasons.append(
                    f"pre_open_filter: Ventana 1h previa a apertura DST ({season_lbl} · {now_ven.strftime('%I:%M %p')} VNZ) bloqueada."
                )
        elif not allow_24_5:
            if session_open_only and not in_open_win:
                reasons.append(
                    f"session_filter: Fuera de Ventana Post-Apertura DST ({season_lbl} · {now_ven.strftime('%I:%M %p')} VNZ)."
                )
            elif (not session_open_only) and (not in_kz):
                reasons.append(
                    f"session_filter: Fuera de Horario Institucional ({now_ven.strftime('%I:%M %p')} VNZ)."
                )
            else:
                _dt_u_risk = (
                    (now_ven_override + dt.timedelta(hours=4)).replace(tzinfo=dt.timezone.utc)
                    if now_ven_override is not None
                    else dt.datetime.now(dt.timezone.utc)
                )
                if is_symbol_allowed_in_dst_window is not None:
                    _sym_ok_r, _sym_msg_r = is_symbol_allowed_in_dst_window(canon_sym, _dt_u_risk)
                    if not _sym_ok_r:
                        reasons.append(_sym_msg_r)
                elif _dt_u_risk.hour in (1, 2) and "JPY" not in canon_sym:
                    reasons.append(
                        f"tokyo_symbol_filter: En Tokio Post-Apertura (21:00-23:00 VNZ) el motor ORB opera solo USDJPY; {sym} espera Londres/NY."
                    )

        if cfg.get("enforce_entry_cutoff", False):
            now_hhmm = now_ven.strftime("%H:%M")
            no_before = str(cfg.get("no_entries_before", "00:00"))
            no_after = str(cfg.get("no_entries_after", "23:30"))
            if not (no_before <= now_hhmm <= no_after):
                reasons.append(
                    f"cutoff_filter: Hora actual {now_hhmm} VNZ fuera de rango permitido ({no_before}-{no_after})."
                )

        # 0b. Verificar Bloqueos Macro / Régimen / Autoaprendizaje
        if news_doc and news_doc.get("emergency_halt"):
            reasons.append(
                f"news_emergency: {news_doc.get('calendar_block_reason') or news_doc.get('summary')}"
            )
        if regime_info and (not regime_info.get("allow_new_entries", True)) and (not is_moc_fade_trade):
            reasons.append(
                f"regime_filter: {regime_info.get('recommended_action') or regime_info.get('regime_es', 'Régimen desfavorable')}"
            )
        if learning_eval and learning_eval.get("should_block"):
            reasons.append(str(learning_eval.get("block_reason") or "learning_guard: Edge histórico negativo."))

        # 1. Stop Loss obligatorio, Volumen válido, Veto Geométrico (Muros PDH/PDL, ADR, SL max) y Ratio R:R mínimo por caso
        if cfg.get("require_stop", True) and (not o.get("sl") or float(o["sl"]) <= 0):
            reasons.append("stop: Toda operación requiere Stop Loss mecánico obligatorio")

        if float(o.get("volume", 0.0) or 0.0) <= 0.0:
            reasons.append(f"volume_invalid: Volumen calculado inválido ({o.get('volume')}) para {sym}.")

        if bool(o.get("plan_veto", False)):
            for vr in (o.get("plan_veto_reasons") or ["plan_veto: Geometría SL/TP inviable ante liquidez o ADR."]):
                reasons.append(str(vr))

        min_rr = float(
            o.get("min_rr_required")
            or (0.95 if is_range_trade else (1.05 if is_bb_wick_trade else float(cfg.get("min_reward_risk", 1.25))))
        )
        if float(o.get("reward_risk", 0)) < min_rr - 0.01:
            reasons.append(f"reward:risk: R:R {o.get('reward_risk')} es menor al mínimo exigido para {o.get('case_id') or o.get('setup')} (1:{min_rr:.2f})")

        proposed_loss = float(o.get("max_loss_usd", 0.0))
        current_open_risk = sum(abs(min(0.0, float(p.get("profit", 0.0)))) for p in open_positions)
        start_bal = float(cfg.get("starting_balance_usd") or detect_prop_firm_tier(balance) or balance)

        # 2. Escudo Post-Meta (Target Lock: +8.0% Fase 1 / +5.0% Fase 2)
        phase_num = int(cfg.get("prop_firm_phase", 1) or 1)
        phase_target_pct = self.HARD_LOCK_PHASE1_TARGET_PCT if phase_num == 1 else self.HARD_LOCK_PHASE2_TARGET_PCT
        target_balance = round(start_bal * (1.0 + phase_target_pct / 100.0), 2)
        net_gain_pct = round(((balance - start_bal) / max(start_bal, 1.0)) * 100.0, 2)
        phase_progress_pct = round(max(0.0, min(100.0, (net_gain_pct / phase_target_pct) * 100.0)), 1) if is_prop_firm else 0.0
        target_locked = False
        if is_prop_firm and balance >= target_balance:
            target_locked = True
            reasons.append(
                f"target_lock: ¡Meta Fase {phase_num} (+{phase_target_pct:.1f}%) alcanzada! Balance=${balance:,.2f} >= ${target_balance:,.2f}."
            )

        # 3. Candado Inmutable de Riesgo Fijo 0.50% sobre Capital Vivo min(balance, equity) (constante incluso tras rachas perdedoras)
        actual_risk_pct = round((proposed_loss / live_capital) * 100.0, 3) if live_capital > 0 else 0.0
        if is_prop_firm:
            allowed_risk_pct = self.HARD_LOCK_RISK_PCT
            max_allowed_risk_usd = live_capital * (allowed_risk_pct / 100.0)
            if proposed_loss > max_allowed_risk_usd * 1.08:
                reasons.append(
                    f"immutable_risk_lock: Riesgo propuesto (${proposed_loss:.2f} = {actual_risk_pct:.2f}%) supera el riesgo fijo del "
                    f"{allowed_risk_pct:.2f}% sobre capital vivo (${live_capital:,.2f} -> máx ${max_allowed_risk_usd:.2f})."
                )
        else:
            allowed_risk_pct = actual_risk_pct
            max_single_pct = float(cfg.get("max_single_trade_risk_pct", 7.5))
            if live_capital < 500.0 and actual_risk_pct > max_single_pct:
                reasons.append(
                    f"single_trade_risk: El SL con {o.get('volume')} lotes arriesga ${proposed_loss:.2f} ({actual_risk_pct:.1f}% > {max_single_pct:.1f}%)."
                )

        # 4. Historial del Día en Hora del Servidor (00:00 Server Time, excluyendo parciales de posiciones aún abiertas)
        open_ticket_ids = {int(p.get("ticket", 0)) for p in open_positions if int(p.get("ticket", 0)) > 0}
        hist_info = self._inspect_server_day_history(srv_now, canon_sym, proposed_loss, open_pids=open_ticket_ids)
        if hist_info.get("history_unavailable"):
            reasons.append(
                f"history_sync_error: Fallo leyendo historial diario MT5 ({hist_info.get('history_error') or 'sin datos'}); "
                "bloqueo fail-closed para proteger DLL y conteo de SLs."
            )
        srv_now_ts = int(hist_info["srv_now_ts"])
        realized_today_pnl = float(hist_info["realized_today_pnl"])
        closed_today_count = int(hist_info["closed_trades_count"])
        daily_sl_count = int(hist_info["daily_sl_count"])

        # 5. Disyuntor Diario (DLL -2.00% y máx 3 SL en el día) — incluye riesgo real al SL de abiertas sin BE+ y pendientes
        def _calc_item_sl_risk_usd(item: Dict[str, Any], is_pending: bool = False) -> Tuple[float, float]:
            """Retorna (riesgo_total_desde_entrada_usd, riesgo_restante_desde_equity_actual_usd)."""
            if (not is_pending) and bool(item.get("is_at_break_even", False)):
                return 0.0, 0.0
            i_sym = str(item.get("symbol") or "")
            i_side = str(item.get("side") or "BUY").upper()
            i_entry = float(item.get("price_open") or item.get("entry") or 0.0)
            i_sl = float(item.get("sl") or 0.0)
            i_vol = float(item.get("volume") or 0.0)
            i_profit = 0.0 if is_pending else float(item.get("profit") or 0.0)
            i_comm = MT5ExecutionEngine.estimate_commission_roundtrip_usd(i_sym, i_vol, ticket=int(item.get("ticket") or 0), cfg=cfg) if i_vol > 0 else 0.0

            sl_risk_total = float(item.get("max_loss_usd") or 0.0)
            if sl_risk_total <= 0.0 and i_entry > 0.0 and i_sl > 0.0 and i_vol > 0.0:
                is_protective_sl = (i_side == "BUY" and i_sl < i_entry) or (i_side == "SELL" and i_sl > i_entry)
                if not is_protective_sl:
                    return 0.0, 0.0
                sl_dist_i = abs(i_entry - i_sl)
                if engine is not None and hasattr(engine, "get_symbol_specs"):
                    try:
                        sp_i = engine.get_symbol_specs(i_sym)
                        ts_i = float(sp_i.get("trade_tick_size") or 0.0)
                        tv_i = float(sp_i.get("trade_tick_value") or 0.0)
                        if ts_i > 0.0 and tv_i > 0.0:
                            sl_risk_total = (sl_dist_i / ts_i) * tv_i * i_vol + i_comm
                    except Exception:
                        sl_risk_total = 0.0
                if sl_risk_total <= 0.0:
                    canon_i = canonical_symbol(i_sym)
                    is_idx_i = bool(is_us_index_symbol is not None and is_us_index_symbol(canon_i))
                    fallback_pct_i = allowed_risk_pct if allowed_risk_pct > 0 else self.HARD_LOCK_RISK_PCT
                    if is_idx_i:
                        # CFDs de índices US (piso conservador $1/pto/lote y mínimo 0.50% capital vivo)
                        est_idx_risk = sl_dist_i * 1.0 * i_vol + i_comm
                        sl_risk_total = max(est_idx_risk, live_capital * (fallback_pct_i / 100.0))
                    elif "JPY" in canon_i:
                        pip_i = 0.01
                        val_per_pip_lot = (1000.0 / i_entry) if i_entry > 0.0 else 6.5
                        sl_risk_total = (sl_dist_i / pip_i) * val_per_pip_lot * i_vol + i_comm
                    elif "XAU" in canon_i or "GOLD" in canon_i:
                        sl_risk_total = sl_dist_i * 100.0 * i_vol + i_comm
                    elif i_entry <= 20.0:
                        pip_i = 0.0001
                        val_per_pip_lot = 10.0
                        sl_risk_total = (sl_dist_i / pip_i) * val_per_pip_lot * i_vol + i_comm
                    else:
                        sl_risk_total = live_capital * (fallback_pct_i / 100.0) + i_comm
            if sl_risk_total <= 0.0:
                fallback_pct = allowed_risk_pct if allowed_risk_pct > 0 else self.HARD_LOCK_RISK_PCT
                sl_risk_total = max(abs(min(0.0, i_profit)), live_capital * (fallback_pct / 100.0))

            if is_pending:
                return round(sl_risk_total, 2), round(sl_risk_total, 2)
            # Riesgo adicional que todavía podría perder la equidad actual si salta el SL
            # (si va +$20, de equidad a SL caería $20 + sl_risk_total; si va -$30, caería sl_risk_total - $30)
            rem_from_equity = max(0.0, sl_risk_total + i_profit)
            return round(sl_risk_total, 2), round(rem_from_equity, 2)

        unprotected_book_sl_risk_usd = 0.0
        unprotected_remaining_from_equity_usd = 0.0
        for _p in open_positions:
            _tot, _rem = _calc_item_sl_risk_usd(_p, is_pending=False)
            unprotected_book_sl_risk_usd += _tot
            unprotected_remaining_from_equity_usd += _rem
        for _pend in pending_list:
            _tot, _rem = _calc_item_sl_risk_usd(_pend, is_pending=True)
            unprotected_book_sl_risk_usd += _tot
            unprotected_remaining_from_equity_usd += _rem
        unprotected_book_sl_risk_usd = round(unprotected_book_sl_risk_usd, 2)
        unprotected_remaining_from_equity_usd = round(unprotected_remaining_from_equity_usd, 2)

        dll_usd = (
            round(start_bal * (self.HARD_LOCK_DAILY_LOSS_PCT / 100.0), 2)
            if is_prop_firm
            else float(cfg.get("daily_loss_limit_usd", max(3.0, live_capital * 0.03)))
        )
        equity_drop_from_00 = max(0.0, day_reference_capital - equity)
        realized_loss_today = max(0.0, -realized_today_pnl)
        daily_dd_used_usd = round(max(equity_drop_from_00, realized_loss_today + current_open_risk), 2)
        worst_case_daily_dd_usd = round(
            max(
                daily_dd_used_usd,
                realized_loss_today + unprotected_book_sl_risk_usd,
                equity_drop_from_00 + unprotected_remaining_from_equity_usd,
            ),
            2,
        )
        daily_dd_used_pct = round((daily_dd_used_usd / max(start_bal, 1.0)) * 100.0, 2)
        dll_pct_cap = (
            self.HARD_LOCK_DAILY_LOSS_PCT
            if is_prop_firm
            else round((dll_usd / max(start_bal, 1.0)) * 100.0, 2)
        )

        if is_prop_firm or cfg.get("enable_daily_loss_limit", True):
            if is_prop_firm and daily_sl_count >= self.HARD_LOCK_MAX_DAILY_SL_COUNT:
                reasons.append(
                    f"daily_loss_limit: Disyuntor activado por {daily_sl_count}/{self.HARD_LOCK_MAX_DAILY_SL_COUNT} Stop Loss hoy (bloqueo hasta 00:00 Server Time)."
                )
            elif (worst_case_daily_dd_usd + proposed_loss) > dll_usd:
                reasons.append(
                    f"daily_loss_limit: Pérdida diaria + riesgo vivo al SL de abiertas/pendientes (${worst_case_daily_dd_usd:.2f}) + nuevo riesgo (${proposed_loss:.2f}) supera DLL -{dll_pct_cap:.2f}% (${dll_usd:.2f})."
                )

        # 6. Drawdown Máximo Estático (-8.0% en For Traders) — incluye riesgo vivo al SL del libro abierto/pendiente
        max_dd_usd = round(start_bal * (self.HARD_LOCK_STATIC_MAX_DD_PCT / 100.0), 2) if is_prop_firm else float(cfg.get("max_drawdown_usd", start_bal * 0.04))
        dd_floor = round(start_bal - max_dd_usd, 2)
        static_dd_cushion_usd = round(max(0.0, equity - dd_floor), 2)
        static_dd_cushion_pct = round((static_dd_cushion_usd / max(start_bal, 1.0)) * 100.0, 2)
        if is_prop_firm or cfg.get("enable_drawdown_limit", False):
            projected_eq_worst = equity - unprotected_remaining_from_equity_usd - proposed_loss
            if projected_eq_worst <= dd_floor:
                reasons.append(
                    f"drawdown_guard: Equidad proyectada si saltan todos los SL (${projected_eq_worst:,.2f}) tocaría el suelo estático -8.0% (${dd_floor:,.2f})."
                )

        # 7. Regla de Consistencia (solo si está activada explícitamente)
        safe_daily_cap = 0.0
        if cfg.get("enable_consistency_rule", False):
            target_usd = float(cfg.get("profit_target_usd", start_bal * 0.08))
            cons = PropFirmExpectancyEngine.calculate_consistency_daily_cap(
                target_usd,
                float(cfg.get("consistency_rule_pct", 50.0)),
                float(cfg.get("consistency_safety_margin_pct", 3.3)),
            )
            safe_daily_cap = cons["safe_daily_profit_cap_usd"]
            if (realized_today_pnl + floating_pnl) >= safe_daily_cap:
                reasons.append(
                    f"consistency_guard: Tope diario seguro (${safe_daily_cap:.2f}) alcanzado."
                )

        # 8. Tope de Margen del 35% (Prop Firm prohíbe > 40%)
        current_margin = float(account_info.get("margin", 0.0) or 0.0)
        margin_free = float(account_info.get("margin_free", equity) or equity)
        order_margin = float(o.get("estimated_margin_usd", 0.0) or 0.0)
        if order_margin <= 0.0 and engine is not None and hasattr(engine, "calc_order_margin"):
            try:
                order_margin = float(engine.calc_order_margin(sym, side, float(o["volume"]), float(o["entry"])))
            except Exception:
                order_margin = 0.0
        projected_margin_pct = round(((current_margin + order_margin) / max(equity, 1.0)) * 100.0, 2)
        if is_prop_firm and (projected_margin_pct > self.HARD_LOCK_MAX_MARGIN_USED_PCT or (order_margin > 0 and margin_free < order_margin)):
            reasons.append(
                f"margin_guard_35pct: Margen proyectado ({projected_margin_pct:.1f}%) excede tope seguro {self.HARD_LOCK_MAX_MARGIN_USED_PCT:.0f}% (límite prop firm 40%)."
            )

        # 9. Máquina del Tiempo (10,000 simulaciones con paridad de Salida Escalonada y E[R] positivo estricto)
        p_target = float(timemachine_doc.get("p_target_pct", 0.0))
        p_tp1 = float(timemachine_doc.get("p_tp1_pct", p_target))
        p_neither = float(timemachine_doc.get("p_neither_pct", 0.0))
        avg_r = float(timemachine_doc.get("avg_r", 0.0))
        min_avg_r = max(0.0, float(cfg.get("min_timemachine_avg_r", 0.05)))
        min_p_target = float(cfg.get("min_timemachine_p_target", 15.0))
        # Motores dedicados INDEX_ALPHA (US_MOC_LAST30_FADE y US100_IB30_RETEST) validados en backtest 50k-60k M5:
        # En US100_IB30_RETEST el bootstrap de 17d actuaba como anti-filtro (TM BLOCK: N=44, PF 1.73, +14.77R vs TM PASS: N=41, PF 1.15, +3.32R).
        if (not is_moc_fade_trade) and (not is_ib30_trade):
            if avg_r < min_avg_r:
                reasons.append(
                    f"timemachine: Esperanza matemática insuficiente ({avg_r:+.3f}R < {min_avg_r:+.3f}R)"
                )
            elif p_neither >= 80.0 and max(p_target, p_tp1) < min_p_target:
                reasons.append(
                    f"timemachine_dead_vol: Mercado sin volatilidad suficiente (P(TP1/TP2)={max(p_target, p_tp1):.1f}% < {min_p_target:.0f}%, Sin tocar={p_neither:.1f}%)."
                )

        # 10. Filtro de Spread Máximo Saludable + Primer Minuto de Sesión
        spread_pts = int(specs.get("spread_points", 0) or 0)
        point = float(specs.get("point", 0.00001) or 0.00001)
        pip_size = float(specs.get("pip_size", point * 10.0) or (point * 10.0))
        spread_pips = float(specs.get("spread_pips") if specs.get("spread_pips") is not None else (round(spread_pts * point / pip_size, 2) if pip_size > 0 else 0.0))
        max_healthy_pips = self.MAX_HEALTHY_SPREAD_PIPS.get(canon_sym, 2.2)
        sl_pips = float(o.get("sl_pips") or 12.0)

        if is_prop_firm and (
            (is_us_idx_risk and nyse_win_risk is not None and nyse_win_risk["in_first_3m_open"])
            or ((not is_us_idx_risk) and in_open_win and srv_now.minute < 3)
        ):
            reasons.append("first_minute_guard: Primeros 3 minutos de apertura/cambio de hora bloqueados para evitar picos de spread.")
        elif spread_pips > max_healthy_pips or (sl_pips > 0 and spread_pips > sl_pips * 0.10):
            reasons.append(
                f"spread: Spread actual ({spread_pips:.2f} pips) supera límite saludable ECN ({max_healthy_pips:.1f}p / 10% del SL {sl_pips:.0f}p)."
            )

        # 11. Duplicados, Máximo Simultáneas, Correlación USD, Bucket Índices y Bloqueo en el Mismo Minuto
        active_book = list(open_positions) + list(pending_list)
        max_pos = int(cfg.get("max_open_positions", 3))
        if len(active_book) >= max_pos:
            reasons.append(
                f"max_positions: Capacidad llena ({len(open_positions)} abiertas + {len(pending_list)} pendientes = {len(active_book)}/{max_pos})."
            )
        if any(canonical_symbol(x.get("symbol", "")) == canon_sym for x in active_book):
            reasons.append(f"duplicate: Ya existe posición u orden pendiente en {sym}.")

        prop_usd_dir = MT5ExecutionEngine.get_usd_currency_direction(sym, side)
        prop_idx_cluster = MT5ExecutionEngine.get_index_cluster(sym)
        unprotected_book = [
            item for item in active_book if not bool(item.get("is_at_break_even", False))
        ]
        if is_prop_firm and allowed_risk_pct >= 0.99 and len(unprotected_book) >= 1:
            reasons.append(
                "portfolio_risk_cap_1pct: Escalón 1.00% activo; 2.º trade simultáneo requiere que el 1.º esté en Break-Even+."
            )
        if prop_idx_cluster:
            same_cluster_items = [
                item
                for item in unprotected_book
                if MT5ExecutionEngine.get_index_cluster(str(item.get("symbol", ""))) == prop_idx_cluster
            ]
            if same_cluster_items:
                other_syms = ", ".join(sorted({canonical_symbol(str(x.get("symbol", ""))) for x in same_cluster_items}))
                reasons.append(
                    f"index_correlation: Bucket {prop_idx_cluster} ya tiene exposición activa sin BE+ ({other_syms}); máximo 1 índice simultáneo hasta proteger en BE+."
                )
        if prop_usd_dir != "NEUTRAL":
            same_dir_items = [
                item
                for item in unprotected_book
                if MT5ExecutionEngine.get_usd_currency_direction(
                    str(item.get("symbol", "")),
                    str(item.get("side", "")),
                ) == prop_usd_dir
            ]
            euro_twins = ("EURUSD", "GBPUSD")
            if canon_sym in euro_twins and any(
                canonical_symbol(str(item.get("symbol", ""))) in euro_twins
                for item in same_dir_items
            ):
                reasons.append(
                    f"usd_correlation: Gemelo europeo ({canon_sym}) ya tiene exposición activa sin BE+ en {prop_usd_dir}."
                )
            else:
                max_usd_corr = (
                    1
                    if (live_capital < 250.0 or is_prop_firm)
                    else int(cfg.get("max_correlated_usd_trades", 1))
                )
                if len(same_dir_items) >= max_usd_corr:
                    reasons.append(
                        f"usd_correlation: Ya existe {len(same_dir_items)}/{max_usd_corr} exposición sin BE+ en {prop_usd_dir} (prohibido duplicar riesgo USD hasta proteger la 1.ª en BE+)."
                    )

        last_entry_ts = int(day_state.get("last_entry_server_ts", 0) or 0)
        if is_prop_firm and last_entry_ts > 0 and 0 <= (srv_now_ts - last_entry_ts) < 60:
            reasons.append("same_minute_correlation: Ya se ejecutó otra entrada hace <60s; esperando cierre de minuto.")

        # 12. Smart Re-Entry (BE+) & Cooldown Institucional
        last_exit = hist_info.get("last_sym_exit")
        reentries_used_today = int(hist_info.get("sym_reentries_used_today", 0))
        if last_exit is not None:
            exit_ts, _, was_be_plus = last_exit
            elapsed_min = max(0.0, (srv_now_ts - exit_ts) / 60.0)
            if was_be_plus:
                if reentries_used_today >= self.HARD_LOCK_MAX_REENTRIES_PER_SYM_DAY:
                    reasons.append(f"smart_reentry_limit: Ya se agotó la re-entrada máxima (1/1) tras BE+ hoy en {sym}.")
                elif elapsed_min < self.HARD_LOCK_BE_REENTRY_COOLDOWN_MIN:
                    reasons.append(
                        f"cooldown_guard: {sym} salió en BE+ hace {elapsed_min:.0f}m (esperando {self.HARD_LOCK_BE_REENTRY_COOLDOWN_MIN}m / 2 velas M15 para re-entrada)."
                    )
            else:
                cooldown_min = int(cfg.get("cooldown_minutes_after_close", 45))
                if cooldown_min > 0 and elapsed_min < cooldown_min:
                    reasons.append(
                        f"cooldown_guard: {sym} cerró hace {elapsed_min:.0f}m (cooldown {cooldown_min}m activo)."
                    )

        # 13. Candado Inmutable de 4 Trades por Día
        max_daily_trades = self.HARD_LOCK_MAX_DAILY_TRADES if is_prop_firm else int(cfg.get("max_trades_per_day", 4))
        total_trades_today = closed_today_count + len(active_book)
        if max_daily_trades > 0 and total_trades_today >= max_daily_trades:
            reasons.append(
                f"max_daily_trades: Límite diario alcanzado ({total_trades_today}/{max_daily_trades} trades hoy desde 00:00 Server)."
            )

        verdict = "BLOCK" if reasons else "PASS"
        est_comm = float(o.get("estimated_commission_usd", 0.0) or 0.0)
        info.append(
            f"[{account_badge}] Riesgo={allowed_risk_pct if is_prop_firm else actual_risk_pct:.2f}% (${proposed_loss:.2f}, Com=${est_comm:.2f}) | "
            f"DD Diario={daily_dd_used_pct:.2f}%/{dll_pct_cap:.2f}% (${daily_dd_used_usd:.2f}/${dll_usd:.2f}) | "
            f"Colchón -8%=${static_dd_cushion_usd:,.2f} ({static_dd_cushion_pct:.2f}%) | Margen={projected_margin_pct:.1f}%/35%"
        )
        if o.get("min_lot_note"):
            warnings.append(o["min_lot_note"])

        risk_doc = {
            "agent": self.name,
            "date": today_str,
            "server_time": srv_now.strftime("%Y-%m-%d %H:%M:%S"),
            "checked_at_venezuela": now_ven.strftime("%Y-%m-%d %H:%M:%S"),
            "account_badge": account_badge,
            "verdict": verdict,
            "pass": 1 if verdict == "PASS" else 0,
            "block": 1 if verdict == "BLOCK" else 0,
            "target_locked": target_locked,
            "fingerprint": o["fingerprint"],
            "symbol": sym,
            "side": side,
            "volume": o["volume"],
            "live_capital_usd": round(live_capital, 2),
            "risk_pct_applied": allowed_risk_pct if is_prop_firm else round(actual_risk_pct, 2),
            "max_loss_usd": proposed_loss,
            "estimated_commission_usd": est_comm,
            "spread_pips": round(spread_pips, 2),
            "daily_loss_limit_usd": dll_usd,
            "daily_loss_limit_pct": dll_pct_cap,
            "daily_dd_used_usd": daily_dd_used_usd,
            "worst_case_daily_dd_usd": worst_case_daily_dd_usd,
            "daily_dd_used_pct": daily_dd_used_pct,
            "daily_sl_count": daily_sl_count,
            "closed_today_count": closed_today_count,
            "trades_today_count": total_trades_today,
            "max_trades_per_day": max_daily_trades,
            "static_dd_floor_usd": dd_floor,
            "static_dd_cushion_usd": static_dd_cushion_usd,
            "static_dd_cushion_pct": static_dd_cushion_pct,
            "margin_used_pct": projected_margin_pct,
            "phase_num": phase_num,
            "phase_target_pct": phase_target_pct,
            "phase_progress_pct": phase_progress_pct,
            "consistency_safe_daily_cap_usd": safe_daily_cap,
            "reasons": reasons,
            "warnings": warnings,
            "info": info,
        }
        write_json_atomic(RISK_STATE_PATH, risk_doc)
        return risk_doc


class Agent08_TraderBroker:
    """
    Agente 08 (`/trader-broker`):
    Verifica `PASS` y huella SHA-256, ejecuta `mt5.order_check()` y envía `mt5.order_send()`.
    Registra decisiones en `trader/state/broker.json`.
    """

    name = "Agente 08 (/trader-broker · Ticket MT5, order_check & Ejecución)"

    def run(
        self,
        engine: MT5ExecutionEngine,
        orders_doc: Dict[str, Any],
        risk_doc: Dict[str, Any],
        auto_execute: bool = False,
        committee_confidence: float = 0.0,
        consensus_score: float = 0.0,
    ) -> Dict[str, Any]:
        now_ven = get_venezuela_now()
        orders = orders_doc.get("orders", [])
        if not orders:
            return {"ready": False, "executed": False, "status": "NO_ORDERS"}

        o = orders[0]
        fp = o.get("fingerprint")
        risk_ok = risk_doc.get("verdict") == "PASS" and risk_doc.get("fingerprint") == fp

        cfg = load_guide_config()
        order_exec_mode = str(o.get("type") or cfg.get("order_execution_type", "MARKET")).upper()

        _setup_comm_l = str(o.get("setup") or "").lower()
        _market_comment = (
            "FT-MOC_LAST30" if _setup_comm_l.startswith("us_moc_last30_fade")
            else ("FT-IB30-MT5" if _setup_comm_l.startswith("us100_ib30_retest") else "FT-Market-MT5")
        )
        if order_exec_mode == "LIMIT":
            limit_p = float(o.get("limit_price") or o.get("entry"))
            mt5_req = engine.build_limit_order_request(
                symbol=o["symbol"],
                side=o["side"],
                price=limit_p,
                volume=float(o["volume"]),
                sl=float(o["sl"]),
                tp=float(o["tp"]),
                expiration_hours=int(cfg.get("limit_order_expiration_hours", 2)),
                comment="FT-Limit-MT5",
            )
        else:
            mt5_req = engine.build_order_request(
                symbol=o["symbol"],
                side=o["side"],
                volume=float(o["volume"]),
                sl=float(o["sl"]),
                tp=float(o["tp"]),
                comment=_market_comment,
            )
        check_res = engine.pre_validate_order(mt5_req)

        ready = bool(risk_ok and check_res.get("valid"))
        exec_res: Optional[Dict[str, Any]] = None

        if ready and auto_execute:
            # Candado C2: re-verificar bot_paused en disco bajo lock justo antes de disparar en MT5
            live_disk_cfg = read_json_safe(CONFIG_PATH, {}) or {}
            if bool(live_disk_cfg.get("bot_paused", False)):
                ready = False
                exec_res = {
                    "executed": False,
                    "stage": "bot_paused_guard",
                    "retcode": -3,
                    "comment": "Abortado antes de order_send: bot_paused=True en config.json (/stop activo).",
                }
            elif order_exec_mode == "LIMIT":
                limit_p = float(o.get("limit_price") or o.get("entry"))
                exec_res = engine.execute_limit_order(
                    symbol=o["symbol"],
                    side=o["side"],
                    price=limit_p,
                    volume=float(o["volume"]),
                    sl=float(o["sl"]),
                    tp=float(o["tp"]),
                    expiration_hours=int(cfg.get("limit_order_expiration_hours", 2)),
                    comment="FT-Limit-MT5",
                    prevalidated_request=check_res.get("request"),
                )
            else:
                exec_res = engine.execute_market_order(
                    symbol=o["symbol"],
                    side=o["side"],
                    volume=float(o["volume"]),
                    sl=float(o["sl"]),
                    tp=float(o["tp"]),
                    comment=_market_comment,
                    expected_price=float(o["entry"]),
                    prevalidated_request=check_res.get("request"),
                )

            if exec_res and exec_res.get("executed"):
                try:
                    Agent07_TraderRisk.record_last_entry_server_time(engine.get_server_time())
                except Exception:
                    pass
                try:
                    plan_doc = read_json_safe(PLAN_PATH, {}) or {}
                    tm_doc = read_json_safe(TIMEMACHINE_PATH, {}) or {}
                    watch_doc = read_json_safe(WATCHLIST_PATH, {}) or {}
                    matched_hit = next(
                        (h for h in watch_doc.get("hits", []) if h.get("symbol") == o["symbol"]),
                        {},
                    )
                    cur_h = now_ven.hour + now_ven.minute / 60.0
                    kz_name = (
                        "LONDON" if 3.0 <= cur_h < 6.5
                        else "OVERLAP_NY_LON" if 8.0 <= cur_h < 11.5
                        else "NY_AFTERNOON" if 13.5 <= cur_h < 16.0
                        else "TOKYO" if 20.0 <= cur_h < 23.5
                        else "OFF_PEAK"
                    )
                    get_learning_engine().record_entry_context(
                        symbol=o["symbol"],
                        side=o["side"],
                        order_ticket=int(exec_res.get("order_ticket") or 0),
                        order_type=order_exec_mode,
                        entry_price=float(exec_res.get("fill_price") or o.get("limit_price") or o["entry"]),
                        sl=float(o["sl"]),
                        tp=float(o["tp"]),
                        volume=float(o["volume"]),
                        risk_usd=float(o.get("max_loss_usd", 1.0)),
                        setup=str(plan_doc.get("setup", matched_hit.get("setup", "orb"))),
                        regime=str(matched_hit.get("regime", "UNKNOWN")),
                        adx=float(matched_hit.get("adx", 0.0)),
                        atr_ratio=float(matched_hit.get("atr_ratio", 1.0)),
                        killzone=kz_name,
                        timemachine_avg_r=float(tm_doc.get("avg_r", 0.0)),
                        committee_confidence=float(committee_confidence or 0.0),
                        consensus_score=float(consensus_score or 0.0),
                        sl_pips=float(o.get("sl_pips", 0.0)),
                        h4_state=str(matched_hit.get("h4_state", "NEUTRAL_OR_MODERATE")),
                        h4_bias=str(matched_hit.get("h4_bias", "MIXED")),
                        h4_bb_pct_b=float(matched_hit.get("h4_bb_pct_b", 0.5)),
                        h4_adx_14=float(matched_hit.get("h4_adx_14", 20.0)),
                        h1_range_pct=float(matched_hit.get("h1_range_pct") or 50.0),
                        rvol=float(matched_hit.get("rvol", 1.0)),
                        adr_consumed_pct=float(matched_hit.get("adr_consumed_pct", 0.0)),
                    )
                    get_learning_engine().record_execution_telemetry(
                        {
                            **exec_res,
                            "symbol": o["symbol"],
                            "side": o["side"],
                        }
                    )
                    try:
                        from ai_trade_advisor import save_execution_snapshot
                        entry_doc_snap = read_json_safe(ENTRY_PATH, {}) or {}
                        save_execution_snapshot(
                            ticket=int(exec_res.get("order_ticket") or 0),
                            res={
                                "symbol": o["symbol"],
                                "selected_scanner_hit": matched_hit,
                                "agent_03_entry": entry_doc_snap,
                                "agent_04_exit": plan_doc,
                                "agent_05_timemachine": tm_doc,
                                "agent_06_budget": orders_doc,
                                "agent_07_risk": risk_doc,
                                "agent_08_broker": exec_res,
                                "config": cfg,
                            },
                            broker_doc=exec_res,
                        )
                    except Exception as snap_exc:
                        print(f"[Agent08] ⚠️ Error guardando ai_trade_snapshots.json para #{exec_res.get('order_ticket')}: {snap_exc}")
                except Exception as ctx_exc:
                    print(f"[Agent08] ⚠️ Error registrando contexto/telemetría post-ejecución: {ctx_exc}")

        broker_state = read_json_safe(BROKER_STATE_PATH, {"orders": []})
        record = {
            "at_venezuela": now_ven.strftime("%Y-%m-%d %H:%M:%S"),
            "date": now_ven.date().isoformat(),
            "fingerprint": fp,
            "symbol": o["symbol"],
            "side": o["side"],
            "setup": o.get("setup"),
            "volume": o["volume"],
            "entry": o["entry"],
            "sl": o["sl"],
            "tp": o["tp"],
            "max_loss_usd": o["max_loss_usd"],
            "risk_verdict": risk_doc.get("verdict"),
            "mt5_order_check_valid": check_res.get("valid", False),
            "mt5_order_check_retcode": check_res.get("retcode"),
            "mt5_order_check_comment": check_res.get("comment"),
            "margin_required_usd": check_res.get("margin", 0.0),
            "ready": ready,
            "executed": bool(exec_res and exec_res.get("executed")),
            "order_ticket": exec_res.get("order_ticket") if exec_res else None,
            "execution_comment": exec_res.get("comment") if exec_res else None,
            "quoted_price": exec_res.get("quoted_price") if exec_res else None,
            "broker_quoted_price": exec_res.get("broker_quoted_price") if exec_res else None,
            "fill_price": exec_res.get("fill_price") if exec_res else None,
            "slippage_pips": exec_res.get("slippage_pips") if exec_res else None,
            "broker_slippage_pips": exec_res.get("broker_slippage_pips") if exec_res else None,
            "slippage_cost_usd": exec_res.get("slippage_cost_usd") if exec_res else None,
            "spread_points": exec_res.get("spread_points") if exec_res else None,
            "spread_pips": exec_res.get("spread_pips") if exec_res else None,
            "latency_ms": exec_res.get("latency_ms") if exec_res else None,
        }
        broker_state.setdefault("orders", []).append(record)
        broker_state["orders"] = broker_state["orders"][-100:]
        write_json_atomic(BROKER_STATE_PATH, broker_state)
        return record


class Agent09_TraderAlerts:
    """
    Agente 09 (`/trader-alerts`):
    - Break-Even+ siempre activo (1.0R o 0.8R, ó Time-Decay >=120m con >=+0.5R) con Fee-Buffer (+Comisión + Swap + 3 pips)
    - NUNCA cierra trades ganadores al terminar la ventana de entrada
    - Cierre selectivo 15:55 VNZ (Lun-Jue): protege ganadores >= +1.0R con BE+ y cierra solo estancadas/negativas leves
    - Viernes >= 15:00 VNZ: bloquea entradas y cierra posiciones vulnerables antes del fin de semana
    """

    name = "Agente 09 (/trader-alerts · Guardián BE+ Dinámico y Pre-Rollover Selectivo)"

    def __init__(self) -> None:
        self.known_open_tickets: Optional[set[int]] = None

    @staticmethod
    def _load_persisted_open_tickets() -> Optional[set[int]]:
        data = read_json_safe(OPEN_TICKETS_STATE_PATH, None)
        if isinstance(data, dict) and isinstance(data.get("tickets"), list):
            try:
                return {int(x) for x in data["tickets"] if int(x) > 0}
            except Exception:
                return None
        return None

    @staticmethod
    def _save_persisted_open_tickets(tickets: set[int]) -> None:
        try:
            write_json_atomic(
                OPEN_TICKETS_STATE_PATH,
                {
                    "updated_at_venezuela": get_venezuela_now().strftime("%Y-%m-%d %H:%M:%S"),
                    "tickets": sorted(int(t) for t in tickets if int(t) > 0),
                },
            )
        except Exception as exc:
            print(f"[Agent09] Error persistiendo open_tickets_state.json: {exc}")

    def run(
        self,
        engine: MT5ExecutionEngine,
        cfg: Dict[str, Any],
        plan_doc: Optional[Dict[str, Any]] = None,
        enforce_flat_by: bool = True,
        news_doc: Optional[Dict[str, Any]] = None,
        now_ven_override: Optional[dt.datetime] = None,
    ) -> Dict[str, Any]:
        now_ven = now_ven_override or get_venezuela_now()
        preroll_info = get_daily_prerollover_status(now_ven, cfg)
        flat_by_hhmm = str(preroll_info["effective_hhmm"])
        is_prop_firm = str(cfg.get("account_mode", "PROP_FIRM")).upper() == "PROP_FIRM"
        is_synthetic_run = (now_ven_override is not None) or bool(cfg.get("_is_synthetic_test", False))

        rules: List[Dict[str, Any]] = []
        if plan_doc and plan_doc.get("symbol"):
            sym = plan_doc["symbol"]
            rules = [
                {"id": f"{sym.lower()}-plan-stop", "symbol": sym, "type": "stop", "price": plan_doc["stop"]},
                {"id": f"{sym.lower()}-plan-target", "symbol": sym, "type": "target", "price": plan_doc["target"]},
                {"id": f"{sym.lower()}-flat-by", "symbol": sym, "type": "time", "at": flat_by_hhmm},
            ]
            write_json_atomic(ALERTS_PATH, {"rules": rules})

        open_pos = engine.get_open_positions()
        current_tickets = {int(p["ticket"]) for p in open_pos}

        if self.known_open_tickets is None and not is_synthetic_run:
            persisted = self._load_persisted_open_tickets()
            if persisted is not None:
                self.known_open_tickets = persisted

        had_first_sync = self.known_open_tickets is None
        closed_tickets: set[int] = set()
        if self.known_open_tickets is not None:
            closed_tickets = self.known_open_tickets - current_tickets
            if closed_tickets:
                self._notify_closed_positions(engine, closed_tickets, cfg=cfg)
        prev_known = self.known_open_tickets
        self.known_open_tickets = current_tickets
        if (not is_synthetic_run) and (prev_known != current_tickets):
            self._save_persisted_open_tickets(current_tickets)

        if had_first_sync or closed_tickets:
            try:
                get_learning_engine().sync_from_mt5(engine=engine, lookback_days=30)
            except Exception:
                pass

        snapshots_db_a09 = read_json_safe(TRADER_DIR / "ai_trade_snapshots.json", {})
        if not isinstance(snapshots_db_a09, dict):
            snapshots_db_a09 = {}

        def _is_bot_pos(pos_item: Dict[str, Any]) -> bool:
            return MT5ExecutionEngine.is_bot_managed_position(pos_item, snapshots_db_a09)

        # ── CIRCUIT-BREAKER INTRADÍA DE EQUIDAD FLOTANTE (C4 — PROTECCIÓN FOR TRADERS) ──
        if (
            is_prop_firm
            and (bool(cfg.get("enable_daily_loss_limit", True)) or bool(cfg.get("enable_drawdown_limit", True)))
            and hasattr(engine, "get_account_summary")
        ):
            try:
                acc_cb = engine.get_account_summary() or {}
                if acc_cb.get("connected") and float(acc_cb.get("balance", 0.0) or 0.0) > 0:
                    bal_cb = float(acc_cb["balance"])
                    eq_cb = float(acc_cb.get("equity", bal_cb) or bal_cb)
                    start_bal_cb = float(cfg.get("starting_balance_usd") or detect_prop_firm_tier(bal_cb) or bal_cb)
                    srv_now_cb = (
                        engine.get_server_time()
                        if hasattr(engine, "get_server_time")
                        else dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)
                    )
                    risk_ref_cb = max(1.0, round(min(bal_cb, eq_cb) * (PROP_FIRM_RISK_PCT_LOCK / 100.0), 2))
                    hist_cb = Agent07_TraderRisk._inspect_server_day_history(
                        srv_now_cb, "", risk_ref_cb, open_pids=current_tickets
                    )
                    if hist_cb.get("history_unavailable"):
                        print(
                            f"[Agent09] ⚠️ Circuit-Breaker sin historial diario MT5 ({hist_cb.get('history_error') or 'None'}); "
                            "evaluando protección sobre caída de equidad vs day_reference_capital."
                        )
                    realized_today_cb = float(hist_cb.get("realized_today_pnl", 0.0))
                    day_state_cb = Agent07_TraderRisk._sync_server_day_state(
                        srv_now_cb,
                        bal_cb,
                        eq_cb,
                        persist=(not is_synthetic_run),
                        realized_today_pnl=(0.0 if hist_cb.get("history_unavailable") else realized_today_cb),
                    )
                    day_ref_cb = float(day_state_cb.get("day_reference_capital") or max(bal_cb, eq_cb))
                    eq_drop_00_cb = round(max(0.0, day_ref_cb - eq_cb), 2)
                    floating_cb = round(eq_cb - bal_cb, 2)
                    daily_net_cb = round(realized_today_cb + floating_cb, 2)
                    effective_daily_loss_cb = round(max(eq_drop_00_cb, max(0.0, -daily_net_cb)), 2)

                    bot_dll_pct = min(float(cfg.get("daily_loss_limit_pct", 2.0) or 2.0), 2.0)
                    bot_dll_usd = round(start_bal_cb * (bot_dll_pct / 100.0), 2)
                    official_emerg_usd = round(start_bal_cb * 0.035, 2)  # -3.5% colchón duro antes de -4.0% For Traders
                    static_emerg_floor = round(start_bal_cb * (1.0 - 0.075), 2)  # -7.5% antes de -8.0% estático

                    hard_survival_breach = (
                        (bool(cfg.get("enable_daily_loss_limit", True)) and effective_daily_loss_cb >= official_emerg_usd)
                        or (bool(cfg.get("enable_drawdown_limit", True)) and min(bal_cb, eq_cb) <= static_emerg_floor)
                    )
                    bot_dll_breach = (
                        bool(cfg.get("enable_daily_loss_limit", True))
                        and effective_daily_loss_cb >= bot_dll_usd
                    )

                    if hard_survival_breach or bot_dll_breach:
                        targets_to_close = (
                            list(open_pos)
                            if hard_survival_breach
                            else [p for p in open_pos if _is_bot_pos(p)]
                        )
                        manual_remaining = [p for p in open_pos if not _is_bot_pos(p)] if not hard_survival_breach else []
                        pending_cb = engine.get_pending_orders() if hasattr(engine, "get_pending_orders") else []

                        if targets_to_close or pending_cb:
                            cb_closed: List[int] = []
                            cb_canceled: List[int] = []
                            for pend in pending_cb:
                                tp_id = int(pend.get("ticket", 0))
                                if tp_id > 0 and hasattr(engine, "cancel_pending_order") and engine.cancel_pending_order(tp_id).get("ok"):
                                    cb_canceled.append(tp_id)
                            for p_c in targets_to_close:
                                tid_c = int(p_c["ticket"])
                                if engine.close_position(tid_c).get("ok"):
                                    cb_closed.append(tid_c)

                            if not is_synthetic_run:
                                update_json_atomic(CONFIG_PATH, lambda c: c.__setitem__("bot_paused", True))

                            cb_mode = "SUPERVIVENCIA CUENTA (-3.5% DLL / -7.5% ESTÁTICO)" if hard_survival_breach else f"DLL BOT (-{bot_dll_pct:.2f}%)"
                            cb_reason = (
                                f"CIRCUIT-BREAKER {cb_mode}: DD Diario Efectivo=-${effective_daily_loss_cb:.2f} USD "
                                f"(Caída desde Ref 00:00 [${day_ref_cb:,.2f}]=-${eq_drop_00_cb:.2f} | Neto={daily_net_cb:+.2f}) | "
                                f"Equidad=${eq_cb:,.2f} (Piso -7.5%=${static_emerg_floor:,.2f}). "
                                f"Cerradas={len(cb_closed)}, Pendientes canceladas={len(cb_canceled)}, Bot PAUSADO."
                            )
                            manual_warn = (
                                f"\n⚠️ <b>Atención:</b> Permanecen {len(manual_remaining)} posición(es) MANUALES abiertas."
                                if manual_remaining
                                else ""
                            )
                            try:
                                from telegram_notifier import send_telegram_message_async
                                send_telegram_message_async(
                                    f"🚨 <b>CIRCUIT-BREAKER INTRADÍA ACTIVADO ({cb_mode})</b>\n"
                                    f"━━━━━━━━━━━━━━\n"
                                    f"• <b>DD Diario Efectivo:</b> <code>-${effective_daily_loss_cb:.2f} USD</code> "
                                    f"(Ref 00:00: <code>${day_ref_cb:,.2f}</code> · Caída: <code>-${eq_drop_00_cb:.2f}</code>)\n"
                                    f"• <b>Diario Neto (Real + Flot):</b> <code>${daily_net_cb:+.2f} USD</code> "
                                    f"(Real: <code>${realized_today_cb:+.2f}</code> · Flot: <code>${floating_cb:+.2f}</code>)\n"
                                    f"• <b>Balance / Equidad:</b> <code>${bal_cb:,.2f}</code> / <code>${eq_cb:,.2f}</code>\n"
                                    f"• <b>Posiciones liquidadas:</b> <code>{len(cb_closed)}</code> | <b>Pendientes canceladas:</b> <code>{len(cb_canceled)}</code>\n"
                                    f"• <b>Estado:</b> ⏸️ <b>BOT PAUSADO AUTOMÁTICAMENTE</b> para proteger la cuenta For Traders.{manual_warn}"
                                )
                            except Exception:
                                pass

                            alert_state = {
                                "agent": self.name,
                                "checked_at_venezuela": now_ven.strftime("%Y-%m-%d %H:%M:%S"),
                                "flat_by_time": flat_by_hhmm,
                                "open_positions_monitored": max(0, len(open_pos) - len(cb_closed)),
                                "break_even_trigger_r": cfg.get("break_even_trigger_r"),
                                "break_even_actions": [],
                                "canceled_pending_tickets": cb_canceled,
                                "flattened_tickets": cb_closed,
                                "circuit_breaker_triggered": True,
                                "circuit_breaker_reason": cb_reason,
                                "rings": [f"🚨 {cb_reason}"],
                            }
                            write_json_atomic(ALERTS_STATE_PATH, alert_state)
                            return alert_state
            except Exception as cb_exc:
                print(f"[Agent09] Aviso evaluando circuit-breaker de equidad: {cb_exc}")

        active_news = news_doc if news_doc is not None else (read_json_safe(NEWS_STATE_PATH, {}) or {})
        macro_halt_now = bool(active_news.get("emergency_halt", False))
        imminent_currencies = {
            str(c).upper() for c in (active_news.get("imminent_currencies") or []) if c
        }

        raw_be = cfg.get("break_even_trigger_r")
        be_disabled = raw_be is not None and float(raw_be) <= 0.0
        if be_disabled:
            eff_trig = 99.0
        elif is_prop_firm:
            if raw_be is not None:
                be_f = float(raw_be)
                if abs(be_f - 0.8) < 0.05:
                    eff_trig = 0.8
                elif abs(be_f - 1.0) < 0.05:
                    eff_trig = 1.0
                elif abs(be_f - 1.2) < 0.05:
                    eff_trig = 1.2
                elif abs(be_f - 1.5) < 0.05:
                    eff_trig = 1.5
                else:
                    eff_trig = 1.45
            else:
                eff_trig = 1.45
        else:
            eff_trig = float(raw_be) if raw_be is not None else 99.0

        enable_trail = bool(cfg.get("enable_trailing_stop", True))
        be_actions: List[Dict[str, Any]] = []
        if open_pos:
            be_actions = engine.apply_break_even_and_trailing(
                trigger_r=eff_trig,
                lock_pips_buffer=0.6,
                enable_trailing=enable_trail,
                time_decay_minutes=999999.0 if be_disabled else 240.0,
                time_decay_min_r=0.85,
                cfg=cfg,
                macro_emergency_active=macro_halt_now,
                macro_emergency_currencies=imminent_currencies or None,
            )

        rings: List[str] = []
        for act in be_actions:
            act_name = str(act.get("action", "BE_PURE"))
            if act_name in ("SCALED_PARTIAL_TP1_AND_BE", "MACRO_PARTIAL_AND_BE"):
                ring_txt = (
                    f"🪜 {act_name} #{act.get('ticket')} ({act.get('symbol')} @ {float(act.get('r_multiple', 0.0)):+.2f}R): "
                    f"Cerrado {act.get('closed_volume')} lotes @ {act.get('tp1_fill_price')} | "
                    f"Runner {act.get('remaining_volume')} lotes protegido en BE puro SL={act.get('new_sl')}"
                )
                rings.append(ring_txt)
                try:
                    from telegram_notifier import send_telegram_message_async
                    send_telegram_message_async(
                        f"🪜 <b>TOMA PARCIAL TP1 (50%) + BE PURO</b>\n"
                        f"━━━━━━━━━━━━━━\n"
                        f"• <b>Ticket:</b> <code>#{act.get('ticket')}</code> (<code>{act.get('symbol')}</code> @ <b>{float(act.get('r_multiple', 0.0)):+.2f}R</b>)\n"
                        f"• <b>Cobrado 50%:</b> <code>{act.get('closed_volume')} lotes</code> @ <code>{act.get('tp1_fill_price')}</code>\n"
                        f"• <b>Runner 50%:</b> <code>{act.get('remaining_volume')} lotes</code> con SL en BE puro <code>{act.get('new_sl')}</code> corriendo a TP2."
                    )
                except Exception:
                    pass
            elif act_name == "STAGNATION_RISK_CUT_HALF":
                rings.append(
                    f"✂️ {act_name} #{act.get('ticket')} ({act.get('symbol')} · {float(act.get('minutes_open', 0)):.0f}m en rango muerto) -> SL ajustado a {act.get('new_sl')} (-0.50R)"
                )
            else:
                rings.append(
                    f"🛡️ {act_name} en #{act.get('ticket')} ({act.get('symbol')} @ {float(act.get('r_multiple', 0.0)):+.2f}R) -> SL={act.get('new_sl')} (+{act.get('buffer_pips', 0.6)}p)"
                )

        canceled_pending_tickets: List[int] = []
        if macro_halt_now and hasattr(engine, "get_pending_orders") and hasattr(engine, "cancel_pending_order"):
            for pend in engine.get_pending_orders():
                t_pend = int(pend.get("ticket", 0))
                p_sym = str(pend.get("symbol") or "")
                pend_exposed = (not imminent_currencies) or bool(
                    MT5ExecutionEngine.get_symbol_macro_currencies(p_sym) & imminent_currencies
                )
                if t_pend > 0 and pend_exposed:
                    c_res = engine.cancel_pending_order(t_pend)
                    if c_res.get("ok"):
                        canceled_pending_tickets.append(t_pend)
                        rings.append(f"🧹 Orden pendiente #{t_pend} ({p_sym}) cancelada por evento macro.")

        # Gestión selectiva pre-rollover (15:55 NY = 15:55 EDT / 16:55 EST en VNZ Lun-Jue) y cierre preventivo de viernes sincronizado con DST
        flattened_tickets: List[int] = []
        fri_a09 = get_friday_cutoff_status(now_ven, cfg)
        is_friday_close = bool(fri_a09["is_close_window"])
        is_daily_prerollover = bool(preroll_info["is_daily_prerollover"])
        enable_flat_by = bool(cfg.get("enable_flat_by", True if is_prop_firm else False))

        # Cancelar órdenes pendientes huérfanas antes del fin de semana o pre-rollover (aunque no haya posiciones abiertas)
        if enforce_flat_by and enable_flat_by and (is_friday_close or is_daily_prerollover):
            if hasattr(engine, "get_pending_orders") and hasattr(engine, "cancel_pending_order"):
                for pend in engine.get_pending_orders():
                    t_p = int(pend.get("ticket", 0))
                    if t_p > 0 and t_p not in canceled_pending_tickets and engine.cancel_pending_order(t_p).get("ok"):
                        canceled_pending_tickets.append(t_p)
                        lbl_c = f"Viernes >= {fri_a09['cutoff_hhmm']} VNZ" if is_friday_close else f"Pre-rollover ({flat_by_hhmm} VNZ)"
                        rings.append(f"🧹 Orden pendiente #{t_p} ({pend.get('symbol')}) cancelada por {lbl_c}.")

        bot_managed_open_pos = [p for p in open_pos if _is_bot_pos(p)]

        # Cierre incondicional a las 15:55 America/New_York para posiciones US_MOC_LAST30_FADE (salida por reloj)
        if enforce_flat_by and bot_managed_open_pos and get_nyse_cash_open_window_utc is not None:
            _now_utc_moc = (
                (now_ven_override + dt.timedelta(hours=4)).replace(tzinfo=dt.timezone.utc)
                if now_ven_override is not None
                else dt.datetime.now(dt.timezone.utc)
            )
            _nyse_moc = get_nyse_cash_open_window_utc(_now_utc_moc)
            if _nyse_moc.get("in_moc_close_window", False):
                _moc_closed_now: List[int] = []
                for p in list(bot_managed_open_pos):
                    t_id = int(p["ticket"])
                    snap_p = snapshots_db_a09.get(str(t_id)) if isinstance(snapshots_db_a09, dict) else None
                    p_case = str((snap_p.get("case_id") if isinstance(snap_p, dict) else "") or "").upper()
                    p_setup = str((snap_p.get("setup") if isinstance(snap_p, dict) else "") or "").lower()
                    p_comm = str(p.get("comment") or "").upper()
                    is_moc_pos = (
                        p_case == "US_MOC_LAST30_FADE"
                        or p_setup.startswith("us_moc_last30_fade")
                        or "MOC_LAST30" in p_comm
                    )
                    if is_moc_pos and engine.close_position(t_id).get("ok"):
                        flattened_tickets.append(t_id)
                        _moc_closed_now.append(t_id)
                if _moc_closed_now:
                    bot_managed_open_pos = [p for p in bot_managed_open_pos if int(p["ticket"]) not in _moc_closed_now]
                    rings.append(
                        f"🔔 Cierre MOC Cash 15:55 NY ({_nyse_moc['ny_local_str']} {_nyse_moc['ny_tz_label']}): "
                        f"{len(_moc_closed_now)} posición(es) US_MOC_LAST30_FADE liquidada(s) al cierre."
                    )
                    try:
                        from telegram_notifier import send_telegram_message_async
                        send_telegram_message_async(
                            f"🔔 <b>CIERRE POR RELOJ MOC (15:55 NY)</b>\n"
                            f"━━━━━━━━━━━━━━\n"
                            f"• <b>Tickets cerrados:</b> <code>{', '.join('#' + str(x) for x in _moc_closed_now)}</code>\n"
                            f"• <b>Hora NY:</b> <code>{_nyse_moc['ny_local_str']} {_nyse_moc['ny_tz_label']}</code>\n"
                            f"• <b>Motivo:</b> Salida programada fin de ventana US_MOC_LAST30_FADE."
                        )
                    except Exception:
                        pass

        is_set_and_forget_pure = be_disabled and (not bool(cfg.get("enable_scaled_exits", True)))
        if enforce_flat_by and enable_flat_by and bot_managed_open_pos:
            if is_friday_close:
                for p in bot_managed_open_pos:
                    c_res = engine.close_position(int(p["ticket"]))
                    if c_res.get("ok"):
                        flattened_tickets.append(int(p["ticket"]))
                if flattened_tickets:
                    rings.append(
                        f"📅 Protección Viernes >= {fri_a09['cutoff_hhmm']} VNZ: {len(flattened_tickets)} posición(es) cerrada(s) para evitar gaps del domingo."
                    )
            elif is_daily_prerollover and (not is_set_and_forget_pure):
                protected_tickets: set[int] = {
                    int(a.get("ticket", 0))
                    for a in be_actions
                    if int(a.get("ticket", 0)) > 0 and bool(a.get("ok", True))
                }
                need_force_be = any(
                    (float(p.get("r_multiple", 0.0)) >= 1.0 or bool(p.get("partial_done", False)))
                    and (not bool(p.get("is_at_break_even", False)))
                    and (int(p["ticket"]) not in protected_tickets)
                    for p in bot_managed_open_pos
                )
                if need_force_be:
                    pre_be_actions = engine.apply_break_even_and_trailing(
                        trigger_r=1.0,
                        lock_pips_buffer=0.6,
                        enable_trailing=enable_trail,
                        cfg=cfg,
                        force_prerollover_be=True,
                    )
                    if pre_be_actions:
                        be_actions.extend(pre_be_actions)
                        for a in pre_be_actions:
                            if int(a.get("ticket", 0)) > 0 and bool(a.get("ok", True)):
                                protected_tickets.add(int(a.get("ticket", 0)))

                for p in bot_managed_open_pos:
                    t_id = int(p["ticket"])
                    r_now = float(p.get("r_multiple", 0.0))
                    if r_now >= 1.0 or bool(p.get("partial_done", False)):
                        if bool(p.get("is_at_break_even", False)) or (t_id in protected_tickets):
                            rings.append(
                                f"🟢 #{t_id} ({p['symbol']}) en {r_now:+.2f}R (parcial={bool(p.get('partial_done'))}): protegida en BE puro y mantenida en pre-rollover."
                            )
                        else:
                            rings.append(
                                f"⚠️ #{t_id} ({p['symbol']}) en {r_now:+.2f}R: NO se pudo confirmar movimiento de SL a BE puro en pre-rollover (revisar stops/freeze en MT5)."
                            )
                    else:
                        c_res = engine.close_position(t_id)
                        if c_res.get("ok"):
                            flattened_tickets.append(t_id)
                if flattened_tickets:
                    rings.append(
                        f"⏰ Pre-rollover ({flat_by_hhmm} VNZ): {len(flattened_tickets)} posición(es) estancada(s) (<+1.0R) cerrada(s) antes de apertura de spreads."
                    )

        alert_state = {
            "agent": self.name,
            "checked_at_venezuela": now_ven.strftime("%Y-%m-%d %H:%M:%S"),
            "flat_by_time": flat_by_hhmm,
            "open_positions_monitored": len(open_pos),
            "break_even_trigger_r": eff_trig if is_prop_firm else raw_be,
            "break_even_actions": be_actions,
            "canceled_pending_tickets": canceled_pending_tickets,
            "flattened_tickets": flattened_tickets,
            "rings": rings,
        }
        write_json_atomic(ALERTS_STATE_PATH, alert_state)
        return alert_state

    def _notify_closed_positions(
        self,
        engine: MT5ExecutionEngine,
        tickets: set[int],
        cfg: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Envía notificación a Telegram detallando razón de cierre, P&L neto y balance actualizado."""
        try:
            from telegram_notifier import send_telegram_message_async
            srv_now = engine.get_server_time()
            srv_ts = int(srv_now.replace(tzinfo=dt.timezone.utc).timestamp())
            with MT5_GLOBAL_LOCK:
                deals = mt5.history_deals_get(srv_ts - 86400, srv_ts + 300)
            if not deals:
                return

            acc = engine.get_account_summary()
            balance_now = float(acc.get("balance", 0.0))
            badge = get_account_badge(cfg, balance_now)

            for t in tickets:
                pos_deals = [d for d in deals if getattr(d, "position_id", None) == t]
                if not pos_deals:
                    continue

                close_deals = [d for d in pos_deals if is_real_trade_close_deal(d)]
                if not close_deals:
                    continue
                close_deal = max(close_deals, key=lambda x: int(getattr(x, "time", 0)))

                raw_sym = str(close_deal.symbol)
                clean_sym = canonical_symbol(raw_sym)
                vol = round(sum(float(getattr(d, "volume", 0.0) or 0.0) for d in close_deals), 2)
                is_scaled = len(close_deals) > 1
                gross_profit = sum(float(d.profit) for d in pos_deals)
                total_comm = sum(float(d.commission) for d in pos_deals)
                total_swap = sum(float(d.swap) for d in pos_deals)
                net_profit = round(gross_profit + total_comm + total_swap, 2)

                reason_code = getattr(close_deal, "reason", 0)
                comment = str(getattr(close_deal, "comment", "")).lower()

                if is_scaled:
                    if reason_code == mt5.DEAL_REASON_TP or "tp" in comment:
                        reason_label = f"🪜🎯 <b>SALIDA ESCALONADA COMPLETA (TP1 + TP2) · [{badge}]</b>"
                    elif reason_code == mt5.DEAL_REASON_SL or "sl" in comment:
                        if net_profit >= 0:
                            reason_label = f"🪜🛡️ <b>SALIDA ESCALONADA (TP1 50% + BE/TRAIL RUNNER) · [{badge}]</b>"
                        else:
                            reason_label = f"🪜🛑 <b>SL CON PARCIAL PREVIO · [{badge}]</b>"
                    else:
                        reason_label = f"🪜🚪 <b>SALIDA ESCALONADA CERRADA · [{badge}]</b>"
                elif reason_code == mt5.DEAL_REASON_TP or "tp" in comment:
                    reason_label = f"🎯 <b>TAKE PROFIT (TP) · [{badge}]</b>"
                elif reason_code == mt5.DEAL_REASON_SL or "sl" in comment:
                    if net_profit >= 0:
                        reason_label = f"🛡️ <b>BREAK-EVEN PURO PROTEGIDO · [{badge}]</b>"
                    else:
                        reason_label = f"🛑 <b>STOP LOSS (SL) · [{badge}]</b>"
                elif "flat" in comment:
                    reason_label = f"⏰ <b>CIERRE PRE-ROLLOVER · [{badge}]</b>"
                else:
                    reason_label = f"🚪 <b>OPERACIÓN CERRADA · [{badge}]</b>"

                net_icon = "🟢" if net_profit >= 0 else "🔴"
                net_str = f"+${net_profit:.2f}" if net_profit >= 0 else f"-${abs(net_profit):.2f}"
                gross_str = f"+${gross_profit:.2f}" if gross_profit >= 0 else f"-${abs(gross_profit):.2f}"

                msg = (
                    f"{reason_label}\n"
                    f"━━━━━━━━━━━━━━\n"
                    f"• <b>Par:</b> <code>{clean_sym}</code> (#{t} · {vol:.2f} lotes)\n"
                    f"• <b>Bruto:</b> <code>{gross_str}</code> | <b>Com/Swap:</b> <code>${total_comm + total_swap:+.2f}</code>\n"
                    f"• <b>Neto Real:</b> {net_icon} <b>{net_str} USD</b>\n"
                    f"━━━━━━━━━━━━━━\n"
                    f"💰 <b>Balance:</b> <code>${balance_now:,.2f} USD</code>\n"
                    f"⏱ <i>{get_venezuela_now().strftime('%I:%M:%S %p')} VNZ · Agente 09</i>"
                )
                is_sl_loss = (reason_code == mt5.DEAL_REASON_SL or "sl" in comment) and (net_profit < 0.0)
                if is_sl_loss:
                    try:
                        from trade_chart_renderer import dispatch_sl_close_chart_telegram_async
                        entry_deals = [d for d in pos_deals if getattr(d, "entry", None) == getattr(mt5, "DEAL_ENTRY_IN", 0)]
                        ent_d = min(entry_deals, key=lambda x: int(getattr(x, "time", 0))) if entry_deals else None
                        ent_px_d = float(getattr(ent_d, "price", 0.0) or 0.0) if ent_d is not None else 0.0
                        exit_px_d = float(getattr(close_deal, "price", 0.0) or 0.0)
                        side_d = ""
                        if ent_d is not None:
                            side_d = "BUY" if getattr(ent_d, "type", 0) == getattr(mt5, "DEAL_TYPE_BUY", 0) else "SELL"
                        else:
                            # El deal de cierre tiene dirección inversa a la posición original
                            side_d = "SELL" if getattr(close_deal, "type", 0) == getattr(mt5, "DEAL_TYPE_BUY", 0) else "BUY"
                        open_dt_d = (
                            dt.datetime.fromtimestamp(int(getattr(ent_d, "time", 0)), tz=dt.timezone.utc).replace(tzinfo=None)
                            if (ent_d is not None and int(getattr(ent_d, "time", 0)) > 0)
                            else None
                        )
                        close_dt_d = (
                            dt.datetime.fromtimestamp(int(getattr(close_deal, "time", 0)), tz=dt.timezone.utc).replace(tzinfo=None)
                            if int(getattr(close_deal, "time", 0)) > 0
                            else srv_now
                        )
                        dispatch_sl_close_chart_telegram_async(
                            engine=engine,
                            ticket=int(t),
                            raw_sym=raw_sym,
                            clean_sym=clean_sym,
                            side=side_d,
                            volume=vol,
                            entry_price=ent_px_d,
                            exit_price=exit_px_d,
                            gross_profit=gross_profit,
                            commission_and_swap=total_comm + total_swap,
                            net_profit=net_profit,
                            balance_after=balance_now,
                            open_time_mt5=open_dt_d,
                            close_time_mt5=close_dt_d,
                            caption_html=msg,
                            account_badge=badge,
                            vnz_time_str=get_venezuela_now().strftime("%I:%M:%S %p"),
                        )
                    except Exception:
                        send_telegram_message_async(msg)
                else:
                    send_telegram_message_async(msg)

        except Exception as exc:
            print(f"[Agent09] Error notificando cierre de trade: {exc}")


class Agent10_TraderAnalyst:
    """
    Agente 10 (`/trader-analyst`):
    Audita progreso hacia la meta de fase (+8% / +5%) y colchón de Drawdown sin duplicar métricas de TimeMachine.
    Escribe `trader/metrics.json`.
    """

    name = "Agente 10 (/trader-analyst · Auditor de Progreso & Supervivencia)"

    def run(
        self,
        account_info: Dict[str, Any],
        cfg: Dict[str, Any],
        timemachine_doc: Optional[Dict[str, Any]] = None,
        llm: Optional[LLMManager] = None,
        use_ai_synthesis: bool = False,
    ) -> Dict[str, Any]:
        balance = float(account_info.get("balance") or cfg.get("starting_balance_usd") or 15000.0)
        equity = float(account_info.get("equity") or balance)
        start_bal = float(cfg.get("starting_balance_usd") or detect_prop_firm_tier(balance) or balance)
        net_profit = round(equity - start_bal, 2)

        account_mode = str(cfg.get("account_mode", "PROP_FIRM")).upper()
        badge = get_account_badge(cfg, balance)

        if account_mode == "PERSONAL":
            target_g = float(cfg.get("profit_target_usd") or (start_bal * 0.06))
            drawdown_b = float(cfg.get("max_drawdown_usd") or (start_bal * 0.04))
            le = get_learning_engine()
            rp = le.compute_dynamic_risk_plan(balance, equity, cfg)
            st = le.get_stats()
            ov = st.get("overall", {})
            current_phase = str(rp.get("capital_phase", "DERIV PERSONAL"))
            milestones = [(150.0, 50.0), (10000.0, 150.0), (100000.0, 10000.0), (1000000.0, 100000.0)]
            next_cap, floor_cap = 1000000.0, 100000.0
            for hi, lo in milestones:
                if equity < hi:
                    next_cap, floor_cap = hi, lo
                    break
            phase_progress_pct = round(max(0.0, min(100.0, ((equity - floor_cap) / max(next_cap - floor_cap, 1e-9)) * 100.0)), 1)
            hist_avg_r = float(ov.get("avg_r", 0.0))
            hist_trades = int(ov.get("trades", 0))
            dd_pct = float(rp.get("drawdown_from_peak_pct", 0.0))
            remaining_buffer_b = max(0.0, drawdown_b + net_profit)
            remaining_target_g = max(0.0, target_g - net_profit)
            gamblers_ruin_prob = (
                round(max(0.0, 100.0 - dd_pct), 2)
                if hist_trades > 0
                else (100.0 if remaining_target_g <= 0 else PropFirmExpectancyEngine.calculate_gamblers_ruin_static(remaining_target_g, remaining_buffer_b))
            )
            executive_note = (
                f"[{badge}] {current_phase} ({phase_progress_pct}% hacia ${next_cap:,.0f}) | "
                f"Diario={hist_trades}t (E[R]={hist_avg_r:+.2f}R, DD={dd_pct:.1f}%)."
            )
        else:
            phase_num = int(cfg.get("prop_firm_phase", 1) or 1)
            target_pct = 8.0 if phase_num == 1 else 5.0
            target_g = round(start_bal * (target_pct / 100.0), 2)
            drawdown_b = round(start_bal * 0.08, 2)
            current_phase = f"[{badge}] Fase {phase_num} (+{target_pct:.0f}% Meta)"
            phase_progress_pct = round(max(0.0, min(100.0, (net_profit / max(target_g, 1e-9)) * 100.0)), 1)
            remaining_buffer_b = max(0.0, drawdown_b + net_profit)
            remaining_target_g = max(0.0, target_g - net_profit)
            gamblers_ruin_prob = (
                100.0
                if remaining_target_g <= 0
                else PropFirmExpectancyEngine.calculate_gamblers_ruin_static(remaining_target_g, remaining_buffer_b)
            )
            executive_note = (
                f"[{badge}] Fase {phase_num}: {phase_progress_pct:.1f}% (+${max(0.0, net_profit):,.2f}/${target_g:,.2f}) · "
                f"Colchón -8%: ${remaining_buffer_b:,.2f} · P(Meta)={gamblers_ruin_prob:.1f}%."
            )

        if use_ai_synthesis and llm is not None and timemachine_doc:
            class _AnalystSynthesisSchema(BaseModel):
                synthesis: str = Field(description="Síntesis ejecutiva concisa en español")

            prompt = (
                f"Actúa como el Agente 10 (/trader-analyst) en cuenta [{badge}]. "
                f"Resume en 1 frase concisa el estado de meta ({phase_progress_pct}%) y riesgo para {timemachine_doc.get('symbol')}."
            )
            res = llm.generate_structured(
                system_prompt="Responde JSON con la clave 'synthesis' en español conciso.",
                user_prompt=prompt,
                response_model=_AnalystSynthesisSchema,
                temperature=0.1,
            )
            if isinstance(res, _AnalystSynthesisSchema) and res.synthesis:
                syn_txt = res.synthesis.strip()
                executive_note = syn_txt if f"[{badge}]" in syn_txt else f"[{badge}] {syn_txt}"
            elif isinstance(res, dict) and res.get("synthesis"):
                syn_txt = str(res["synthesis"]).strip()
                executive_note = syn_txt if f"[{badge}]" in syn_txt else f"[{badge}] {syn_txt}"

        metrics_doc = {
            "agent": self.name,
            "as_of_venezuela": get_venezuela_now().strftime("%Y-%m-%d %H:%M:%S"),
            "account_badge": badge,
            "starting_balance_usd": start_bal,
            "current_balance_usd": balance,
            "current_equity_usd": equity,
            "net_profit_usd": net_profit,
            "profit_target_usd": target_g,
            "max_drawdown_usd": drawdown_b,
            "gamblers_ruin_survival_prob_pct": round(gamblers_ruin_prob, 2),
            "current_money_phase": current_phase,
            "phase_progress_pct": phase_progress_pct,
            "executive_synthesis": executive_note,
        }
        write_json_atomic(METRICS_PATH, metrics_doc)
        return metrics_doc


class Agent11_TraderPelosi:
    """
    Agente 11 (`/trader-pelosi`):
    Desactivado en el loop autónomo (cero descargas H1, cero tráfico MT5 y sin bloque legado House Clerk PTR),
    ya que ningún agente de decisión (01–10) consume su salida.
    """

    name = "Agente 11 (/trader-pelosi · Desactivado / 0 I/O)"

    def run(
        self,
        fetch_live: bool = False,
        engine: Optional[MT5ExecutionEngine] = None,
        cfg: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        now_ven = get_venezuela_now()
        return {
            "agent": self.name,
            "checked_at_venezuela": now_ven.strftime("%Y-%m-%d %H:%M:%S"),
            "enabled": False,
            "is_live_data": False,
            "ptr_filings_indexed": 0,
            "dxy_bias": "DISABLED",
            "currency_strength": {},
            "institutional_index_bias": "DISABLED",
            "summary": "Desactivado en loop autónomo (0 llamadas H1 / 0 latencia MT5; no consumido por Agentes 01–10).",
        }


# =====================================================================
# ORQUESTADOR DE LOS 11 AGENTES EN CADENA (`ElevenAgentsSuite`)
# =====================================================================

class ElevenAgentsSuite:
    """
    Ejecuta en cadena los 11 Agentes conectados a MetaTrader 5:
    01 Scanner -> 02 News -> 11 Pelosi -> 03 Entry -> 04 Exit -> 05 TimeMachine (10,000x)
    -> 06 Budget -> 07 Risk (Candados Inmutables) -> 08 Broker -> 09 Alerts -> 10 Analyst.
    """

    def __init__(
        self,
        engine: Optional[MT5ExecutionEngine] = None,
        llm: Optional[LLMManager] = None,
    ) -> None:
        self.engine = engine or get_shared_mt5_engine(auto_connect=True)
        self.llm = llm or get_llm_manager()

        self.agent_01_scanner = Agent01_TraderScanner()
        self.agent_02_news = Agent02_TraderNews()
        self.agent_03_entry = Agent03_TraderEntry()
        self.agent_04_exit = Agent04_TraderExit()
        self.agent_05_timemachine = Agent05_TraderTimeMachine()
        self.agent_06_budget = Agent06_TraderBudget()
        self.agent_07_risk = Agent07_TraderRisk()
        self.agent_08_broker = Agent08_TraderBroker()
        self.agent_09_alerts = Agent09_TraderAlerts()
        self.agent_10_analyst = Agent10_TraderAnalyst()
        self.agent_11_pelosi = Agent11_TraderPelosi()

    def run_full_11_agents_pipeline(
        self,
        target_symbol: Optional[str] = None,
        risk_per_trade_usd: Optional[float] = None,
        auto_execute: bool = False,
        fetch_live_news: bool = True,
        use_ai_synthesis: bool = False,
        size_multiplier: float = 1.0,
        now_ven_override: Optional[dt.datetime] = None,
        precomputed_alerts_doc: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Ejecuta los 11 agentes de principio a fin (0 ms latencia LLM) respetando los candados duros de fondeo."""
        t_start = dt.datetime.now()
        acc = self.engine.get_account_summary()
        open_pos = self.engine.get_open_positions() if acc.get("connected") else []
        pending_orders = (
            self.engine.get_pending_orders()
            if (acc.get("connected") and hasattr(self.engine, "get_pending_orders"))
            else []
        )

        cfg = load_guide_config(acc.get("balance"), acc.get("equity"))
        eval_cfg = dict(cfg)
        is_prop_firm = str(eval_cfg.get("account_mode", "PROP_FIRM")).upper() == "PROP_FIRM"
        if not is_prop_firm:
            if risk_per_trade_usd is not None and risk_per_trade_usd > 0:
                eval_cfg["risk_per_trade_usd"] = round(float(risk_per_trade_usd), 2)
                eval_cfg["use_fixed_usd_risk"] = True
            elif size_multiplier != 1.0 and size_multiplier > 0:
                if eval_cfg.get("use_fixed_usd_risk", False):
                    eval_cfg["risk_per_trade_usd"] = max(0.50, round(float(eval_cfg.get("risk_per_trade_usd", 1.0)) * size_multiplier, 2))
                else:
                    eval_cfg["risk_per_trade_pct"] = max(0.25, round(float(eval_cfg.get("risk_per_trade_pct", 2.0)) * size_multiplier, 3))

        symbols_to_scan = [target_symbol] if target_symbol else self.engine.get_watchlist()
        scan_doc = self.agent_01_scanner.run(
            self.engine,
            symbols=symbols_to_scan,
            enable_learning=bool(eval_cfg.get("enable_learning", True)),
            strict_session_open=bool(eval_cfg.get("strict_session_open_orb", True)),
            enable_range_strategy=bool(eval_cfg.get("enable_range_strategy", True)),
            enable_bb_ema_wick=bool(eval_cfg.get("enable_bb_ema_wick", False)),
            enable_us100_ib30_retest=bool(eval_cfg.get("enable_us100_ib30_retest", True)),
            enable_us_moc_last30_fade=bool(eval_cfg.get("enable_us_moc_last30_fade", True)),
            use_dynamic_dst=bool(eval_cfg.get("use_dynamic_dst_sessions", True)),
            now_ven_override=now_ven_override,
        )
        hits = scan_doc.get("hits", [])
        if not hits:
            raise RuntimeError("El Agente 01 (/trader-scanner) no encontró datos válidos en MT5.")

        best_hit = hits[0]
        best_entry = None
        best_plan = None
        best_tm = None
        best_specs = None

        active_symbols = {
            canonical_symbol(x.get("symbol", ""))
            for x in (list(open_pos) + list(pending_orders))
            if x.get("symbol")
        }
        _dt_u_rank = (
            (now_ven_override + dt.timedelta(hours=4)).replace(tzinfo=dt.timezone.utc)
            if now_ven_override is not None
            else dt.datetime.now(dt.timezone.utc)
        )
        _allow_24_5_rank = bool(eval_cfg.get("allow_24_5_killzones", False))

        def _sym_in_active_window(sym_name: str) -> bool:
            if target_symbol or _allow_24_5_rank or is_symbol_allowed_in_dst_window is None:
                return True
            try:
                return bool(is_symbol_allowed_in_dst_window(sym_name, _dt_u_rank)[0])
            except Exception:
                return True

        _cal_fc_rank = bool(is_prop_firm and eval_cfg.get("macro_fail_closed_prop_firm", True))
        _cal_ps_rank = int(eval_cfg.get("macro_post_shock_cooldown_minutes", 90) or 90)

        def _sym_macro_clear(sym_name: str) -> bool:
            if target_symbol or get_economic_calendar is None or now_ven_override is not None:
                return True
            try:
                c_chk = get_economic_calendar().check_now(
                    symbol=sym_name,
                    fail_closed_if_unavailable=_cal_fc_rank,
                    post_shock_cooldown_minutes=_cal_ps_rank,
                )
                return not bool(c_chk.get("block_new_entries", False))
            except Exception:
                return not _cal_fc_rank

        candidates = hits[:1] if target_symbol else hits[:6]
        for cand in candidates:
            sym = cand["symbol"]
            specs = self.engine.get_symbol_specs(sym)
            entry_doc = self.agent_03_entry.run(cand, eval_cfg)
            plan_doc = self.agent_04_exit.run(entry_doc, cand, specs, eval_cfg, now_ven_override=now_ven_override)
            if entry_doc.get("status") == "TRIGGERED":
                tm_doc = self.agent_05_timemachine.run(
                    self.engine,
                    plan_doc,
                    n_replays=10000,
                    seed=19,
                    be_trigger_r=eval_cfg.get("break_even_trigger_r"),
                    enable_trailing=bool(eval_cfg.get("enable_trailing_stop", True)),
                    spread_points=float(specs.get("spread_points", 12)),
                    point=float(specs.get("point", 0.00001)),
                    cfg=eval_cfg,
                )
                # Aplicar el TP óptimo θ* de la curva TimeMachine 10,000x al plan (sin violar muros ni ADR)
                opt_r = tm_doc.get("optimized_r")
                if opt_r is not None and float(opt_r) > 0.0 and not bool(plan_doc.get("plan_veto", False)):
                    plan_doc = apply_optimized_tp_to_plan(
                        plan_doc,
                        best_r=float(opt_r),
                        digits=int(specs["digits"]),
                        pip_size=float(specs["pip_size"]),
                    )
            else:
                tm_doc = {
                    "agent": self.agent_05_timemachine.name,
                    "symbol": sym,
                    "side": plan_doc.get("side", "BUY"),
                    "case_id": plan_doc.get("case_id", ""),
                    "entry": plan_doc.get("entry", 0.0),
                    "stop": plan_doc.get("stop", 0.0),
                    "target": plan_doc.get("target", 0.0),
                    "reward_risk": plan_doc.get("reward_risk", 1.5),
                    "optimized_r": plan_doc.get("reward_risk", 1.5),
                    "scaled_exit_modeled": bool(eval_cfg.get("enable_scaled_exits", True)),
                    "tp1_r_modeled": 1.25,
                    "replays": 0,
                    "seed": 19,
                    "m5_bars_analyzed": 0,
                    "m5_total_bars_loaded": 0,
                    "m5_cache_hit": False,
                    "conditioned_sample_count": 0,
                    "conditioned_pool_source": "WAITING_TRIGGER_SKIPPED",
                    "conditioned_fallback_used": False,
                    "time_of_day_matched": False,
                    "order_execution_type": str(plan_doc.get("order_execution_type", eval_cfg.get("order_execution_type", "MARKET"))).upper(),
                    "spread_points_modeled": round(float(specs.get("spread_points", 0.0) or 0.0), 1),
                    "commission_price_modeled": 0.0,
                    "slippage_pips_modeled": 0.0,
                    "be_trigger_r": eval_cfg.get("break_even_trigger_r"),
                    "enable_trailing": bool(eval_cfg.get("enable_trailing_stop", True)),
                    "fill_rate_pct": 100.0,
                    "conditional_filled_avg_r": -0.05,
                    "horizon_minutes": 180,
                    "p_target_pct": 0.0,
                    "p_tp1_pct": 0.0,
                    "p_stop_pct": 0.0,
                    "p_be_pct": 0.0,
                    "p_neither_pct": 100.0,
                    "p_green_pct": 0.0,
                    "avg_r": -0.05,
                    "median_r": 0.0,
                    "p10_r": 0.0,
                    "p90_r": 0.0,
                    "median_minutes_to_target": 0,
                    "verdict": "Waiting trigger",
                    "verdict_es": "En espera de gatillo M5 (TimeMachine omitida en WAITING)",
                }

            cand_win_ok = _sym_in_active_window(sym)
            best_win_ok = _sym_in_active_window(best_hit["symbol"])
            cand_macro_ok = _sym_macro_clear(sym)
            best_macro_ok = _sym_macro_clear(best_hit["symbol"])
            cand_free_sym = True if target_symbol else (canonical_symbol(sym) not in active_symbols)
            best_free_sym = True if target_symbol else (canonical_symbol(best_hit["symbol"]) not in active_symbols)
            cand_rank = (
                cand_win_ok,
                cand_macro_ok,
                cand_free_sym,
                bool(cand.get("regime_allow", True)),
                entry_doc.get("status") == "TRIGGERED",
                not bool(plan_doc.get("plan_veto", False)),
                not bool(cand.get("is_overextended", False)),
                bool(cand["is_orb_broken"] or cand.get("is_range_signal", False) or cand.get("is_bb_wick_signal", False) or cand.get("is_index_alpha_signal", False)),
                float(tm_doc["avg_r"]),
                float(tm_doc.get("p_tp1_pct", tm_doc["p_target_pct"])),
            )
            best_rank = (
                best_win_ok,
                best_macro_ok,
                best_free_sym,
                bool(best_hit.get("regime_allow", True)),
                (best_entry is not None and best_entry.get("status") == "TRIGGERED"),
                (best_plan is not None and not bool(best_plan.get("plan_veto", False))),
                not bool(best_hit.get("is_overextended", False)),
                bool(best_hit["is_orb_broken"] or best_hit.get("is_range_signal", False) or best_hit.get("is_bb_wick_signal", False) or best_hit.get("is_index_alpha_signal", False)),
                float(best_tm["avg_r"]) if best_tm is not None else -999.0,
                float(best_tm.get("p_tp1_pct", best_tm["p_target_pct"])) if best_tm is not None else -999.0,
            )

            if best_tm is None or cand_rank > best_rank:
                best_hit = cand
                best_entry = entry_doc
                best_plan = plan_doc
                best_tm = tm_doc
                best_specs = specs

        assert best_entry is not None and best_plan is not None and best_tm is not None and best_specs is not None
        chosen_symbol = best_hit["symbol"]

        write_json_atomic(ENTRY_PATH, best_entry)
        write_json_atomic(PLAN_PATH, best_plan)
        write_json_atomic(TIMEMACHINE_PATH, best_tm)

        news_doc = self.agent_02_news.run(
            [chosen_symbol],
            fetch_live_rss=fetch_live_news,
            prop_firm_fail_closed=(is_prop_firm and bool(eval_cfg.get("macro_fail_closed_prop_firm", True))),
            post_shock_cooldown_minutes=int(eval_cfg.get("macro_post_shock_cooldown_minutes", 90) or 90),
        )
        pelosi_doc = self.agent_11_pelosi.run(fetch_live=False, engine=self.engine, cfg=eval_cfg)

        cand_regime = str(best_hit.get("regime", "UNKNOWN"))
        orders_doc = self.agent_06_budget.run(
            self.engine,
            best_plan,
            best_specs,
            acc,
            eval_cfg,
            regime=cand_regime,
        )

        regime_info_cand = {
            "regime": cand_regime,
            "regime_es": best_hit.get("regime_es", "Estándar"),
            "allow_new_entries": bool(best_hit.get("regime_allow", True)),
            "recommended_action": str(best_hit.get("regime_action", "")),
        }
        risk_doc = self.agent_07_risk.run(
            orders_doc,
            best_tm,
            best_specs,
            acc,
            open_pos,
            eval_cfg,
            pending_orders=pending_orders,
            news_doc=news_doc,
            regime_info=regime_info_cand,
            learning_eval=best_hit.get("learning_eval"),
            engine=self.engine,
            now_ven_override=now_ven_override,
        )

        should_exec = bool(auto_execute and best_entry["status"] == "TRIGGERED" and risk_doc["verdict"] == "PASS")
        broker_doc = self.agent_08_broker.run(self.engine, orders_doc, risk_doc, auto_execute=should_exec)

        if precomputed_alerts_doc is not None:
            alerts_doc = precomputed_alerts_doc
        else:
            alerts_doc = self.agent_09_alerts.run(
                self.engine, eval_cfg, plan_doc=best_plan, enforce_flat_by=auto_execute, news_doc=news_doc, now_ven_override=now_ven_override
            )

        analyst_doc = self.agent_10_analyst.run(
            acc, eval_cfg, timemachine_doc=best_tm, llm=self.llm, use_ai_synthesis=use_ai_synthesis
        )

        elapsed_ms = round((dt.datetime.now() - t_start).total_seconds() * 1000.0, 1)

        return {
            "symbol": chosen_symbol,
            "elapsed_ms": elapsed_ms,
            "config": eval_cfg,
            "agent_01_scanner": scan_doc,
            "selected_scanner_hit": best_hit,
            "agent_02_news": news_doc,
            "agent_03_entry": best_entry,
            "agent_04_exit": best_plan,
            "agent_05_timemachine": best_tm,
            "agent_06_budget": orders_doc,
            "agent_07_risk": risk_doc,
            "agent_08_broker": broker_doc,
            "agent_09_alerts": alerts_doc,
            "agent_10_analyst": analyst_doc,
            "agent_11_pelosi": pelosi_doc,
        }
