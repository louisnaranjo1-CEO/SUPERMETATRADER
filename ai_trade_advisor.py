"""
Asesor IA de Operaciones en Vivo (ai_trade_advisor.py)
=====================================================
Módulo responsable de:
1. Guardar snapshots inmutables por ticket al ejecutarse una orden en MT5 (`trader/ai_trade_snapshots.json`).
2. Emitir de forma asíncrona (hilo en segundo plano, 0ms de latencia sobre MT5) el informe
   crítico post-ejecución con justificación técnica/histórica, riesgos reales, % de riesgo y
   criterios objetivos para dejar correr o cerrar manualmente.
3. Analizar en vivo cualquier posición abierta por su `#ticket` exacto combinando:
   - Métricas reales de MT5 (entrada, precio actual, SL, TP, distancia en pips, R actual, comisión, % de riesgo real).
   - Contexto MTF (últimas velas M5/M15/H1/H4, Session VWAP, EMA 50/200/300, Bollinger 20/2.0, RSI, ADX, ATR, SMC, DXY sintético).
   - Catalizadores externos reales (Calendario Económico ForexFactory + Yahoo Finance RSS).
   - Estadísticas históricas verificadas (Diario Bayesiano LearningEngine + estudio empírico horario en MT5 H1).
4. Mantener conversaciones multi-turno estrictamente aisladas por `#ticket` para evitar cruces
   cuando hay múltiples operaciones abiertas simultáneamente.
"""

from __future__ import annotations

import html
import json
import re
import threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

from learning_engine import (
    MT5_GLOBAL_LOCK,
    clean_symbol,
    get_learning_engine,
    is_real_trade_close_deal,
    write_json_atomic_durable,
)
from llm_manager import get_llm_manager
from strategy_spec import (
    CASE_PROFILES,
    STRATEGY_VERSION,
    analyze_candle_patterns,
    compute_full_mtf_indicators,
)

SNAPSHOTS_PATH = Path(__file__).resolve().parent / "trader" / "ai_trade_snapshots.json"
JOURNAL_PATH = Path(__file__).resolve().parent / "trader" / "state" / "trade_journal.json"
CONFIG_PATH = Path(__file__).resolve().parent / "trader" / "config.json"

_SNAPSHOT_LOCK = threading.Lock()
MAX_SNAPSHOTS_KEPT = 200
MAX_TELEGRAM_HTML_LEN = 3850
MAX_CHAT_TURNS = 10

DEFAULT_ADVISOR_MODEL_KEY = "deepseek"

ADVISOR_MODEL_CHOICES: Dict[str, Dict[str, str]] = {
    "deepseek": {
        "key": "deepseek",
        "label": "DeepSeek V4.1",
        "btn": "🐋 DeepSeek V4.1",
        "model_id": "deepseek/deepseek-v4.1",
        "desc": "DeepSeek V4.1 Completo (Predeterminado)",
    },
    "deepseek_v41": {
        "key": "deepseek_v41",
        "label": "DeepSeek V4.1",
        "btn": "🧠 DeepSeek V4.1",
        "provider": "openrouter",
        "model_id": "deepseek/deepseek-v4.1",
        "price_hint": "Modelo completo DeepSeek V4.1 (Fallback/Auditoría Profunda)",
    },
    "geminineon": {
        "key": "geminineon",
        "label": "Gemini 4 Neon",
        "btn": "🌟 Gemini 4 Neon",
        "model_id": "google/gemini-4-neon",
        "desc": "Google Gemini 4 Neon ($3.00/$15.00 por 1M · Razonamiento Frontier)",
    },
    "cloude": {
        "key": "cloude",
        "label": "Claude Haiku",
        "btn": "🧠 Claude Haiku",
        "model_id": "anthropic/claude-haiku-5.5",
        "desc": "Anthropic Claude Haiku 5.5",
    },
    "gemini": {
        "key": "gemini",
        "label": "Gemini Flash",
        "btn": "💎 Gemini Flash",
        "model_id": "google/gemini-2.5-flash",
        "desc": "Google Gemini 2.5 Flash",
    },
}

COMMITTEE_MODEL_CHOICES: Dict[str, Dict[str, str]] = {
    "deepseek": {
        "key": "deepseek",
        "label": "DeepSeek V4.1 Flash",
        "btn": "🐋 DeepSeek V4.1 Flash",
        "provider": "openrouter",
        "model_id": "deepseek/deepseek-v4.1-flash-1017",
        "price_hint": "$0.15/$0.60 por 1M · Máximo Razonamiento Cuantitativo (Think)",
    },
    "deepseek_v41": {
        "key": "deepseek_v41",
        "label": "DeepSeek V4.1",
        "btn": "🧠 DeepSeek V4.1",
        "provider": "openrouter",
        "model_id": "deepseek/deepseek-v4.1",
        "price_hint": "Modelo completo DeepSeek V4.1 (Fallback/Auditoría Profunda)",
    },
    "geminineon": {
        "key": "geminineon",
        "label": "Gemini 4 Neon",
        "btn": "🌟 Gemini 4 Neon",
        "provider": "openrouter",
        "model_id": "google/gemini-4-neon",
        "price_hint": "$3.00/$15.00 por 1M · Razonamiento Frontier (~20-25x costo vs DeepSeek)",
    },
    "deepseek_v4": {
        "key": "deepseek_v4",
        "label": "DeepSeek V4 Flash",
        "btn": "⚡ DeepSeek V4 Flash",
        "provider": "openrouter",
        "model_id": "deepseek/deepseek-v4-flash",
        "price_hint": "$0.09/$0.18 por 1M · Ultra Rápido & Económico",
    },
    "gemini": {
        "key": "gemini",
        "label": "Gemini 2.5 Flash",
        "btn": "💎 Gemini 2.5 Flash",
        "provider": "openrouter",
        "model_id": "google/gemini-2.5-flash",
        "price_hint": "$0.30/$2.50 por 1M · Multimodal Rápido",
    },
    "claude": {
        "key": "claude",
        "label": "Claude Haiku 5.5",
        "btn": "🧠 Claude Haiku 5.5",
        "provider": "openrouter",
        "model_id": "anthropic/claude-haiku-5.5",
        "price_hint": "$0.10/$0.50 por 1M · Precisión JSON Estricta",
    },
    "gpt41mini": {
        "key": "gpt41mini",
        "label": "GPT-4.1 Mini",
        "btn": "⚙️ GPT-4.1 Mini",
        "provider": "openrouter",
        "model_id": "openai/gpt-4.1-mini",
        "price_hint": "$0.40/$1.60 por 1M · Estricto en Reglas",
    },
}


def resolve_committee_model(model_key: Optional[str] = None) -> Dict[str, str]:
    k = str(model_key or "deepseek").strip().lower()
    return COMMITTEE_MODEL_CHOICES.get(k, COMMITTEE_MODEL_CHOICES["deepseek"])


def build_committee_model_selector_message(just_switched: Optional[str] = None) -> Tuple[str, Dict[str, Any]]:
    """
    Construye el selector interactivo de modelo IA para Auditoría Post-Ejecución y Diagnóstico.
    Permite cambiar en caliente el modelo activo de `LLMManager` y persistirlo en `.env`.
    """
    llm = get_llm_manager()
    cur_prov = str(getattr(llm, "provider", "openrouter") or "openrouter").lower()
    cur_model = str(getattr(llm, "resolved_model", "") or getattr(llm, "configured_model", "")).strip()

    header_note = ""
    if just_switched:
        header_note = f"✅ <b>Modelo del Consenso actualizado en caliente a:</b> <code>{html.escape(just_switched)}</code> (guardado en <code>.env</code>).\n\n"

    lines = [
        "🤖 <b>MODELO DE IA PARA AUDITORÍA POST-EJECUCIÓN Y DIAGNÓSTICO</b>",
        "━━━━━━━━━━━━━━",
        header_note + f"• <b>Modelo predeterminado activo:</b> <code>{html.escape(cur_prov)} / {html.escape(cur_model)}</code>",
        "• <b>Arquitectura v3.0 (0 ms latencia):</b> El LLM NO frena ni retrasa la ejecución en MT5; audita críticamente <b>solo después de ejecutar</b> y en consultas manuales.",
        "• <b>Cambio en caliente:</b> Aplica al instante sin reiniciar el bot y queda guardado en <code>.env</code>.\n",
        "<b>Modelos disponibles en OpenRouter:</b>",
    ]
    rows: List[List[Dict[str, str]]] = []
    for k, info in COMMITTEE_MODEL_CHOICES.items():
        is_act = (cur_model.lower() == info["model_id"].lower())
        mark = "✅ " if is_act else ""
        lines.append(
            f"• {mark}<b>{html.escape(info['label'])}</b> (<code>{html.escape(info['model_id'])}</code>)\n"
            f"  <i>{html.escape(info['price_hint'])}</i>"
        )
        rows.append([
            {"text": f"{mark}{info['btn']}", "callback_data": f"ai_comm_{k}"}
        ])

    rows.append([
        {"text": "🤖 Volver a /ia", "callback_data": "cmd_ia"},
        {"text": "🎛️ Menú", "callback_data": "back_to_menu"},
    ])
    return "\n".join(lines), {"inline_keyboard": rows}


def get_active_advisor_model_key() -> str:
    """Devuelve la clave del modelo activo configurado en `LLMManager` (respetando cambios en caliente desde Telegram)."""
    try:
        llm = get_llm_manager()
        cur_id = str(getattr(llm, "resolved_model", "") or getattr(llm, "configured_model", "")).strip().lower()
        for k, cfg_m in ADVISOR_MODEL_CHOICES.items():
            if cfg_m["model_id"].lower() == cur_id:
                return k
        for k, cfg_c in COMMITTEE_MODEL_CHOICES.items():
            if cfg_c["model_id"].lower() == cur_id:
                return k
    except Exception:
        pass
    return DEFAULT_ADVISOR_MODEL_KEY


def resolve_advisor_model(model_key: Optional[str] = None) -> Dict[str, str]:
    k = str(model_key or get_active_advisor_model_key()).strip().lower()
    if k in ADVISOR_MODEL_CHOICES:
        return ADVISOR_MODEL_CHOICES[k]
    if k in COMMITTEE_MODEL_CHOICES:
        c = COMMITTEE_MODEL_CHOICES[k]
        return {
            "key": c["key"],
            "label": c["label"],
            "btn": c["btn"],
            "model_id": c["model_id"],
            "desc": c.get("price_hint", c["label"]),
        }
    return ADVISOR_MODEL_CHOICES[DEFAULT_ADVISOR_MODEL_KEY]


def _get_instrument_profile(clean_sym: str) -> Dict[str, Any]:
    """
    Perfil profesional real del instrumento operado para contextualizar al analista IA
    como especialista del mercado exacto (Forex Major/Commodity/JPY, Índice, Metal o Crypto).
    """
    s = str(clean_sym or "").upper().replace(".0", "").strip()
    profiles: Dict[str, Dict[str, Any]] = {
        "EURUSD": {
            "instrument_type": "Par Forex Major (EUR/USD)",
            "specialist_role": "Operador institucional de mesa FX especializado en EURUSD",
            "unit_name": "pips",
            "key_drivers": "Diferencial de tasas Fed vs BCE, Índice Dólar (DXY), rendimientos de bonos US10Y vs Bund alemán y flujos de Londres/Nueva York.",
            "primary_sessions": "Apertura de Londres y solapamiento Londres–Nueva York (08:00–12:00 EST).",
        },
        "GBPUSD": {
            "instrument_type": "Par Forex Major (GBP/USD · Cable)",
            "specialist_role": "Operador institucional de mesa FX especializado en GBPUSD (Cable)",
            "unit_name": "pips",
            "key_drivers": "Diferencial Fed vs Banco de Inglaterra (BoE), DXY, datos de inflación/empleo UK y EE. UU.; suele barrer liquidez antes de definir dirección.",
            "primary_sessions": "Apertura de Londres y apertura de Nueva York; suele ser más errático fuera de estas ventanas.",
        },
        "USDJPY": {
            "instrument_type": "Par Forex Major / Carry (USD/JPY)",
            "specialist_role": "Operador institucional de mesa FX especializado en USDJPY",
            "unit_name": "pips",
            "key_drivers": "Rendimientos de bonos del Tesoro EE. UU. (US10Y/US2Y), política del Banco de Japón (BoJ), apetito de riesgo global (carry trade) y DXY.",
            "primary_sessions": "Sesión Tokio (fixing), apertura de Londres y publicación de datos/bonos en Nueva York.",
        },
        "USDCAD": {
            "instrument_type": "Par Forex Major / Commodity (USD/CAD · Loonie)",
            "specialist_role": "Operador institucional de mesa FX especializado en USDCAD (Loonie)",
            "unit_name": "pips",
            "key_drivers": "Diferencial de tasas Fed vs Banco de Canadá (BoC), precio del petróleo crudo WTI (correlación inversa con USDCAD) y DXY.",
            "primary_sessions": "Sesión de Nueva York (especialmente 08:30–11:30 EST cuando coinciden datos EE. UU./Canadá y petróleo).",
        },
        "USDCHF": {
            "instrument_type": "Par Forex Major / Refugio (USD/CHF · Swissy)",
            "specialist_role": "Operador institucional de mesa FX especializado en USDCHF",
            "unit_name": "pips",
            "key_drivers": "Correlación inversa casi espejo con EURUSD, política Fed vs SNB, DXY y flujos de aversión al riesgo.",
            "primary_sessions": "Sesión europea (Londres/Zúrich) y solapamiento con Nueva York.",
        },
        "AUDUSD": {
            "instrument_type": "Par Forex Commodity (AUD/USD)",
            "specialist_role": "Operador institucional de mesa FX especializado en AUDUSD",
            "unit_name": "pips",
            "key_drivers": "Diferencial Fed vs RBA, apetito de riesgo en bolsas (S&P 500), datos de China/materias primas y DXY.",
            "primary_sessions": "Sesión Sídney/Asia y apertura de Nueva York.",
        },
        "NZDUSD": {
            "instrument_type": "Par Forex Commodity (NZD/USD)",
            "specialist_role": "Operador institucional de mesa FX especializado en NZDUSD",
            "unit_name": "pips",
            "key_drivers": "Diferencial Fed vs RBNZ, sentimiento de riesgo global y DXY.",
            "primary_sessions": "Sesión Asia-Pacífico y solapamiento Londres–Nueva York.",
        },
        "XAUUSD": {
            "instrument_type": "Metal Precioso / Spot Gold (XAU/USD)",
            "specialist_role": "Operador institucional de mesa de metales especializado en Oro (XAUUSD)",
            "unit_name": "pips/puntos",
            "key_drivers": "Tasas reales de EE. UU. (TIPS/US10Y), DXY, flujos refugio geopolíticos y barridos de liquidez en Londres/COMEX NY.",
            "primary_sessions": "Fijación de Londres y apertura de futuros COMEX / Nueva York (08:20–11:30 EST).",
        },
    }
    if s in profiles:
        return {"symbol": s, **profiles[s]}
    if any(k in s for k in ("NAS100", "USTEC", "US100", "NDX")):
        return {
            "symbol": s,
            "instrument_type": f"Índice Bursátil Tecnológico EE. UU. ({s})",
            "specialist_role": f"Operador institucional de mesa de índices estadounidenses especializado en Nasdaq ({s})",
            "unit_name": "puntos",
            "key_drivers": "Rendimientos US10Y, megacaps tecnológicas, flujo institucional en apertura cash 09:30 EST y datos macro de inflación/empleo EE. UU.",
            "primary_sessions": "Pre-mercado y apertura cash NYSE/NASDAQ (09:30–11:30 EST) y cierre de sesión (15:00–16:00 EST).",
        }
    if any(k in s for k in ("US30", "DJ30", "DJI", "WS30")):
        return {
            "symbol": s,
            "instrument_type": f"Índice Bursátil Industrial EE. UU. ({s})",
            "specialist_role": f"Operador institucional de mesa de índices estadounidenses especializado en Dow Jones ({s})",
            "unit_name": "puntos",
            "key_drivers": "Flujo institucional de apertura cash NYSE 09:30 EST, rotación sectorial cíclica/financiera, tasas Fed y datos macro EE. UU.",
            "primary_sessions": "Apertura cash de Nueva York (09:30–11:30 EST) y tarde americana.",
        }
    if any(k in s for k in ("SPX500", "US500", "SP500", "SPY")):
        return {
            "symbol": s,
            "instrument_type": f"Índice Bursátil S&P 500 ({s})",
            "specialist_role": f"Operador institucional de mesa de índices estadounidenses especializado en S&P 500 ({s})",
            "unit_name": "puntos",
            "key_drivers": "Flujo cash NYSE 09:30 EST, amplitud de mercado, rendimientos US10Y, VIX y política de la Fed.",
            "primary_sessions": "Apertura cash de Nueva York (09:30–11:30 EST) y hora final NYSE.",
        }
    if any(k in s for k in ("GER40", "GER30", "DE40", "DAX", "UK100", "FTSE")):
        return {
            "symbol": s,
            "instrument_type": f"Índice Bursátil Europeo ({s})",
            "specialist_role": f"Operador institucional de índices europeos especializado en {s}",
            "unit_name": "puntos",
            "key_drivers": "Apertura cash europea (09:00 CET / 08:00 Londres), política del BCE, correlación con futuros EE. UU. y datos macro de Eurozona.",
            "primary_sessions": "Apertura cash europea y solapamiento con apertura de Nueva York.",
        }
    if any(k in s for k in ("BTC", "ETH", "SOL", "CRYPTO")):
        return {
            "symbol": s,
            "instrument_type": f"Criptoactivo ({s})",
            "specialist_role": f"Operador cuantitativo especializado en mercado cripto ({s})",
            "unit_name": "puntos/USD",
            "key_drivers": "Liquidez en libros de órdenes, liquidaciones de apalancamiento, correlación con Nasdaq/liquidez USD y flujos ETF.",
            "primary_sessions": "24/7 con picos de liquidez en apertura de Nueva York y cierres diarios UTC.",
        }
    return {
        "symbol": s,
        "instrument_type": f"Instrumento Financiero ({s})",
        "specialist_role": f"Operador institucional especializado en {s}",
        "unit_name": "pips",
        "key_drivers": "Liquidez de sesión activa, estructura multitemporal, volatilidad ADR y catalizadores macro asociados a las divisas/mercado del activo.",
        "primary_sessions": "Ventanas de mayor liquidez institucional de Londres y Nueva York.",
    }


def _format_api_cost_usd(cost_usd: Optional[float]) -> str:
    if cost_usd is None:
        return "N/D"
    c = float(cost_usd)
    if c <= 0.0:
        return "$0.0000 USD"
    if c < 0.0001:
        return f"${c:.6f} USD"
    if c < 0.01:
        return f"${c:.4f} USD"
    return f"${c:.4f} USD"


def _format_api_usage_footer(
    usage_info: Optional[Dict[str, Any]],
    openrouter_balance: Optional[Dict[str, Any]] = None,
) -> str:
    """Construye el bloque determinista de tokens, costo exacto en USD y balance real de OpenRouter."""
    u = usage_info or {}
    in_t = int(u.get("prompt_tokens") or 0)
    out_t = int(u.get("completion_tokens") or 0)
    tot_t = int(u.get("total_tokens") or (in_t + out_t))
    reas_t = int(u.get("reasoning_tokens") or 0)
    cost_usd = u.get("cost_usd")
    lat_ms = float(u.get("latency_ms") or 0.0)

    parts_tok = f"<code>{tot_t:,}</code> tokens (<code>{in_t:,}</code> in / <code>{out_t:,}</code> out"
    if reas_t > 0:
        parts_tok += f" · <code>{reas_t:,}</code> raz."
    parts_tok += ")"
    lat_txt = f" · <code>{lat_ms / 1000.0:.1f}s</code>" if lat_ms > 0 else ""

    cost_txt = _format_api_cost_usd(cost_usd)
    bal_txt = ""
    if isinstance(openrouter_balance, dict) and openrouter_balance.get("ok"):
        bal_val = float(openrouter_balance.get("balance_usd") or 0.0)
        bal_txt = f" | 💳 <b>Balance OpenRouter:</b> <code>${bal_val:.2f} USD</code>"
    elif isinstance(openrouter_balance, dict) and openrouter_balance.get("error"):
        bal_txt = " | 💳 <b>Balance OpenRouter:</b> <code>N/D</code>"

    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    return (
        f"📊 <b>Consumo IA:</b> {parts_tok}{lat_txt}\n"
        f"💵 <b>Costo informe:</b> <code>{cost_txt}</code>{bal_txt}\n"
        f"🕒 <b>Analizado:</b> <code>{now_str}</code>"
    )


# =====================================================================
# UTILIDADES DE PERSISTENCIA Y FORMATO HTML SEGURO PARA TELEGRAM
# =====================================================================

def _read_json_safe(path: Path, default: Any = None) -> Any:
    try:
        if path.exists():
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
    except Exception:
        pass
    return default


def _write_json_atomic(path: Path, data: Any) -> None:
    try:
        write_json_atomic_durable(path, data)
    except Exception as exc:
        print(f"[AITradeAdvisor] Error escribiendo JSON {path}: {exc}")


def _fmt_price(val: float, digits: int = 5) -> str:
    if not val or val <= 0:
        return "N/A"
    return f"{float(val):.{digits}f}".rstrip("0").rstrip(".")


def _fmt_usd(val: float) -> str:
    v = float(val or 0.0)
    return f"+${v:.2f}" if v >= 0 else f"-${abs(v):.2f}"


def to_safe_telegram_html(raw_text: str, max_len: int = MAX_TELEGRAM_HTML_LEN) -> str:
    """
    Convierte salida de LLM en HTML válido y seguro para Telegram (`parse_mode="HTML"`).
    Escapa primero `<`, `>`, `&` para evitar HTTP 400 Bad Request y luego convierte
    únicamente `**negrita**` y `` `código` ``.
    """
    txt = str(raw_text or "").strip()
    if not txt:
        return "<i>Sin respuesta generada.</i>"

    # Eliminar fences de bloque markdown si el modelo los agregó
    txt = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", txt)
    txt = re.sub(r"\s*```$", "", txt)

    # Si el modelo escribió etiquetas HTML simples, convertirlas a markdown temporalmente o limpiarlas antes del escape
    txt = re.sub(r"</?b>", "**", txt, flags=re.IGNORECASE)
    txt = re.sub(r"</?strong>", "**", txt, flags=re.IGNORECASE)
    txt = re.sub(r"</?code>", "`", txt, flags=re.IGNORECASE)
    txt = re.sub(r"</?i>", "", txt, flags=re.IGNORECASE)
    txt = re.sub(r"</?em>", "", txt, flags=re.IGNORECASE)
    txt = re.sub(r"^#{1,4}\s*(.+)$", r"**\1**", txt, flags=re.MULTILINE)

    escaped = html.escape(txt, quote=False)
    # Convertir **texto** -> <b>texto</b> y `codigo` -> <code>codigo</code>
    escaped = re.sub(r"\*\*([^*\n]+?)\*\*", r"<b>\1</b>", escaped)
    escaped = re.sub(r"`([^`\n]+?)`", r"<code>\1</code>", escaped)
    escaped = re.sub(r"\n{3,}", "\n\n", escaped).strip()

    if len(escaped) > max_len:
        cutoff = escaped[: max_len - 40].rsplit("\n", 1)[0]
        if len(cutoff) < max_len // 2:
            cutoff = escaped[: max_len - 40]
        escaped = cutoff.rstrip() + "\n<i>...(resumen acortado)</i>"
    return escaped


# =====================================================================
# GESTIÓN DE SNAPSHOTS DE EJECUCIÓN POR #TICKET
# =====================================================================

def _extract_committee_summary(committee_result: Optional[Any]) -> Dict[str, Any]:
    if committee_result is None:
        return {}
    out: Dict[str, Any] = {}
    try:
        for attr in (
            "agent_1_smc",
            "agent_2_mtf",
            "agent_3_quant",
            "agent_4_macro",
            "agent_5_debate",
            "agent_6_risk",
            "agent_7_portfolio",
        ):
            ag = getattr(committee_result, attr, None)
            if ag is None:
                continue
            item: Dict[str, Any] = {
                "signal": getattr(ag, "signal", "NEUTRAL"),
                "confidence": round(float(getattr(ag, "confidence", 0.0)), 1),
                "reasoning": str(getattr(ag, "reasoning", ""))[:260],
            }
            if attr == "agent_5_debate":
                item["bull_case"] = str(getattr(ag, "bull_case", ""))[:200]
                item["bear_case"] = str(getattr(ag, "bear_case", ""))[:200]
                item["fakeout_warning"] = str(getattr(ag, "fakeout_trap_warning", ""))[:200]
            elif attr == "agent_6_risk":
                item["approved"] = bool(getattr(ag, "approved", False))
                item["veto"] = bool(getattr(ag, "veto", False))
                item["rr_tp1"] = float(getattr(ag, "rr_ratio_tp1", 0.0))
                item["risk_pct"] = float(getattr(ag, "risk_pct", 0.0))
            elif attr == "agent_7_portfolio":
                item["decision"] = str(getattr(ag, "decision", "WAIT"))
                item["consensus_score"] = round(float(getattr(ag, "consensus_score", 0.0)), 1)
                item["rr_ratio"] = float(getattr(ag, "rr_ratio", 0.0))
            out[attr] = item
    except Exception:
        pass
    return out


def save_execution_snapshot(
    ticket: int,
    res: Dict[str, Any],
    committee_result: Optional[Any] = None,
    broker_doc: Optional[Dict[str, Any]] = None,
) -> Optional[Dict[str, Any]]:
    """Persiste el contexto completo de entrada de una orden ejecutada indexado por su `#ticket`."""
    try:
        t_int = int(ticket or 0)
    except Exception:
        t_int = 0
    if t_int <= 0:
        return None

    hit = res.get("selected_scanner_hit") or {}
    entry_doc = res.get("agent_03_entry") or {}
    plan_doc = res.get("agent_04_exit") or {}
    tm_doc = res.get("agent_05_timemachine") or {}
    budget_doc = res.get("agent_06_budget") or {}
    orders = budget_doc.get("orders") or []
    order_doc = orders[0] if orders else {}
    risk_doc = res.get("agent_07_risk") or {}
    b_doc = broker_doc or res.get("agent_08_broker") or {}
    analyst_doc = res.get("agent_10_analyst") or {}
    cfg = res.get("config") or {}

    sym = str(b_doc.get("symbol") or res.get("symbol") or hit.get("symbol") or "")
    entry_p = float(b_doc.get("fill_price") or b_doc.get("price") or order_doc.get("entry") or plan_doc.get("entry") or 0.0)
    sl_p = float(order_doc.get("sl") or plan_doc.get("stop") or 0.0)
    tp_p = float(order_doc.get("tp") or plan_doc.get("target") or 0.0)
    vol = float(b_doc.get("volume") or order_doc.get("volume") or 0.0)
    side_str = str(order_doc.get("side") or hit.get("side") or "").upper()
    setup_str = str(order_doc.get("setup") or plan_doc.get("setup") or hit.get("setup") or "")

    # Inferencia determinista del motor de estrategia real (corrige clave faltante strategy_family -> strategy_engine)
    strat_engine = str(hit.get("strategy_engine") or hit.get("strategy_family") or "").strip()
    if not strat_engine:
        su_low = setup_str.lower()
        if su_low.startswith("vwap_range_mr"):
            strat_engine = "VWAP_RANGE_MR"
        elif su_low.startswith("bb_ema_wick"):
            strat_engine = "BB_EMA_WICK"
        elif su_low.startswith("orb"):
            strat_engine = "DST_ORB"

    # R:R real (corrige clave faltante rr -> reward_risk + cálculo aritmético exacto)
    initial_risk_dist = round(abs(entry_p - sl_p), 6) if (entry_p > 0 and sl_p > 0) else 0.0
    rr_val = float(
        order_doc.get("reward_risk")
        or plan_doc.get("reward_risk")
        or order_doc.get("rr")
        or plan_doc.get("rr")
        or 0.0
    )
    if rr_val <= 0.0 and initial_risk_dist > 0.0 and tp_p > 0.0:
        rr_val = round(abs(tp_p - entry_p) / initial_risk_dist, 2)

    snapshot = {
        "ticket": t_int,
        "strategy_version": str(plan_doc.get("strategy_version") or STRATEGY_VERSION),
        "case_id": str(plan_doc.get("case_id") or order_doc.get("case_id") or ""),
        "case_name_es": str(plan_doc.get("case_name_es") or order_doc.get("case_name_es") or ""),
        "symbol": sym,
        "clean_symbol": clean_symbol(sym),
        "side": side_str,
        "volume": vol,
        "order_execution_type": str(order_doc.get("type") or plan_doc.get("order_execution_type") or "MARKET").upper(),
        "entry_price": entry_p,
        "sl": sl_p,
        "tp": tp_p,
        "initial_risk_dist": initial_risk_dist,
        "sl_pips": float(order_doc.get("sl_pips") or plan_doc.get("sl_pips") or 0.0),
        "tp_pips": float(order_doc.get("tp_pips") or plan_doc.get("tp_pips") or 0.0),
        "rr_ratio": rr_val,
        "min_rr_required": float(plan_doc.get("min_rr_required") or order_doc.get("min_rr_required") or 0.0),
        "max_viable_r": float(plan_doc.get("max_viable_r") or 0.0),
        "tp_limiting_factor": str(plan_doc.get("tp_limiting_factor") or order_doc.get("tp_limiting_factor") or ""),
        "nearest_liquidity_wall": str(plan_doc.get("nearest_liquidity_wall") or order_doc.get("nearest_liquidity_wall") or "NONE"),
        "nearest_liquidity_wall_pips": plan_doc.get("nearest_liquidity_wall_pips"),
        "session_bucket": str(plan_doc.get("session_bucket") or ""),
        "scaled_exit_plan": plan_doc.get("scaled_exit_plan") or order_doc.get("scaled_exit_plan") or {},
        "flat_by": str(plan_doc.get("flat_by") or ""),
        "risk_usd": float(order_doc.get("max_loss_usd") or risk_doc.get("risk_usd") or 0.0),
        "risk_pct": float(order_doc.get("risk_pct_applied") or risk_doc.get("risk_pct_applied") or cfg.get("risk_per_trade_pct") or 0.5),
        "potential_profit_usd": float(order_doc.get("potential_profit_usd") or 0.0),
        "estimated_commission_usd": float(order_doc.get("estimated_commission_usd") or risk_doc.get("estimated_commission_usd") or 0.0),
        "setup": setup_str,
        "strategy_engine": strat_engine,
        "strategy_family": strat_engine,
        "entry_rule_description": str(entry_doc.get("rule_description") or ""),
        "stop_label": str(plan_doc.get("stop_label") or ""),
        "target_label": str(plan_doc.get("target_label") or ""),
        "scanner_score": float(hit.get("score") or 0.0),
        "regime": str(hit.get("regime") or ""),
        "regime_direction": str(hit.get("regime_direction") or ""),
        "regime_es": str(hit.get("regime_es") or ""),
        "adx": float(hit.get("adx") or 0.0),
        "atr_ratio": float(hit.get("atr_ratio") or 1.0),
        "atr_m5_pips": float(hit.get("atr_m5_pips") or 0.0),
        "atr_m15_pips": float(hit.get("atr_m15_pips") or plan_doc.get("atr_m15_pips") or 0.0),
        "adr_14_pips": float(hit.get("adr_14_pips") or 0.0),
        "adr_consumed_pct": float(hit.get("adr_consumed_pct") or 0.0),
        "adr_remaining_pips": float(hit.get("adr_remaining_pips") or 0.0),
        "zscore_20_m5": float(hit.get("zscore_20_m5") or 0.0),
        "zscore_50_m5": float(hit.get("zscore_50_m5") or 0.0),
        "macd_m5_hist": float(hit.get("macd_m5_hist") or 0.0),
        "macd_m15_hist": float(hit.get("macd_m15_hist") or 0.0),
        "rsi_14_m5_at_entry": float(hit.get("rsi_14_m5") or 50.0),
        "rsi_14_m15_at_entry": float(hit.get("rsi_14_m15") or 50.0),
        "h1_bias_at_entry": str(hit.get("h1_bias") or ""),
        "h1_rsi_14_at_entry": float(hit.get("h1_rsi_14") or 50.0),
        "h1_adx_14_at_entry": float(hit.get("h1_adx_14") or 20.0),
        "d1_bias_at_entry": str(hit.get("d1_bias") or ""),
        "m5_patterns_at_entry": list(hit.get("m5_patterns") or []),
        "m15_patterns_at_entry": list(hit.get("m15_patterns") or []),
        "bull_rejection_score_m5": float(hit.get("bull_rejection_score_m5") or 0.0),
        "bear_rejection_score_m5": float(hit.get("bear_rejection_score_m5") or 0.0),
        "bull_rejection_score_m15": float(hit.get("bull_rejection_score_m15") or 0.0),
        "bear_rejection_score_m15": float(hit.get("bear_rejection_score_m15") or 0.0),
        "h1_range_pct": hit.get("h1_range_pct"),
        "or_high": plan_doc.get("or_high") or hit.get("or_high"),
        "or_low": plan_doc.get("or_low") or hit.get("or_low"),
        "or_mid": plan_doc.get("or_mid") or hit.get("or_mid"),
        "pdh_at_entry": hit.get("pdh"),
        "pdl_at_entry": hit.get("pdl"),
        "asia_high_at_entry": hit.get("asia_high"),
        "asia_low_at_entry": hit.get("asia_low"),
        "vwap_at_entry": float(hit.get("vwap") or 0.0),
        "ema300_at_entry": float(hit.get("ema_300") or 0.0),
        "price_vs_vwap_at_entry": str(hit.get("price_vs_vwap") or ""),
        "price_vs_ema300_at_entry": str(hit.get("price_vs_ema300") or ""),
        "bb_percent_b_at_entry": hit.get("bb_percent_b"),
        "ema_50_200_bias_at_entry": str(hit.get("ema_50_200_bias") or ""),
        "p_target_pct": float(tm_doc.get("p_target_pct") or 0.0),
        "p_tp1_pct": float(tm_doc.get("p_tp1_pct") or tm_doc.get("p_target_pct") or 0.0),
        "p_stop_pct": float(tm_doc.get("p_stop_pct") or 0.0),
        "p_be_pct": float(tm_doc.get("p_be_pct") or 0.0),
        "expected_r": float(tm_doc.get("avg_r") or 0.0),
        "optimized_r": float(tm_doc.get("optimized_r") or rr_val),
        "tp_curve": list(tm_doc.get("tp_curve") or []),
        "slippage_pips": float(b_doc.get("slippage_pips") or 0.0),
        "spread_pips": float(b_doc.get("spread_pips") or risk_doc.get("spread_pips") or 0.0),
        "latency_ms": float(b_doc.get("latency_ms") or 0.0),
        "daily_dd_used_pct": float(risk_doc.get("daily_dd_used_pct") or 0.0),
        "static_dd_cushion_usd": float(risk_doc.get("static_dd_cushion_usd") or 0.0),
        "static_dd_cushion_pct": float(risk_doc.get("static_dd_cushion_pct") or 0.0),
        "account_badge": str(risk_doc.get("account_badge") or "FT-15K"),
        "eleven_agents_synthesis": str(analyst_doc.get("executive_synthesis") or ""),
        "committee_summary": _extract_committee_summary(committee_result),
        "saved_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
        "saved_at_vnz": (datetime.now(timezone.utc) - timedelta(hours=4)).strftime("%Y-%m-%d %I:%M:%S %p VNZ"),
        "ai_execution_briefing": "",
    }

    with _SNAPSHOT_LOCK:
        db = _read_json_safe(SNAPSHOTS_PATH, {})
        if not isinstance(db, dict):
            db = {}
        prev_snap = db.get(str(t_int))
        if isinstance(prev_snap, dict):
            # Conservar campos ricos ya guardados si la segunda llamada no los trae (ej. Agent08 vs Sentinel)
            for k, v in prev_snap.items():
                if k not in snapshot or snapshot[k] in ("", None, 0, 0.0, {}):
                    if v not in ("", None, 0, 0.0, {}):
                        snapshot[k] = v
        db[str(t_int)] = snapshot
        if len(db) > MAX_SNAPSHOTS_KEPT:
            # Conservar los más recientes ordenados por clave o saved_at_utc
            keys_sorted = sorted(
                db.keys(),
                key=lambda k: str((db.get(k) or {}).get("saved_at_utc", "")),
            )
            for old_k in keys_sorted[: len(db) - MAX_SNAPSHOTS_KEPT]:
                db.pop(old_k, None)
        _write_json_atomic(SNAPSHOTS_PATH, db)

    return snapshot


def get_execution_snapshot(ticket: int) -> Optional[Dict[str, Any]]:
    t_key = str(int(ticket or 0))
    with _SNAPSHOT_LOCK:
        db = _read_json_safe(SNAPSHOTS_PATH, {})
    snap = db.get(t_key) if isinstance(db, dict) else None
    if isinstance(snap, dict):
        return snap

    # Fallback a trader/state/trade_journal.json -> pending_contexts si la operación se abrió antes de este módulo
    journal = _read_json_safe(JOURNAL_PATH, {})
    if isinstance(journal, dict):
        pend = journal.get("pending_contexts")
        ctx: Optional[Dict[str, Any]] = None
        if isinstance(pend, dict):
            val = pend.get(t_key)
            if isinstance(val, dict):
                ctx = val
        elif isinstance(pend, list):
            t_int = int(ticket or 0)
            for item in pend:
                if not isinstance(item, dict):
                    continue
                if int(item.get("order_ticket") or 0) == t_int or int(item.get("deal_ticket") or 0) == t_int:
                    ctx = item
                    break
        if isinstance(ctx, dict):
            return {
                "ticket": int(ticket),
                "symbol": str(ctx.get("raw_symbol") or ctx.get("symbol", "")),
                "clean_symbol": clean_symbol(str(ctx.get("symbol", ""))),
                "side": str(ctx.get("side", "")).upper(),
                "volume": float(ctx.get("volume") or 0.0),
                "entry_price": float(ctx.get("entry_price") or 0.0),
                "sl": float(ctx.get("sl") or 0.0),
                "tp": float(ctx.get("tp") or 0.0),
                "sl_pips": float(ctx.get("sl_pips") or 0.0),
                "risk_usd": float(ctx.get("risk_usd") or 0.0),
                "setup": str(ctx.get("setup", "")),
                "strategy_family": str(ctx.get("strategy_family", "")),
                "regime_es": str(ctx.get("regime", "")),
                "scanner_score": float(ctx.get("score") or 0.0),
                "adx": float(ctx.get("adx") or 0.0),
                "atr_ratio": float(ctx.get("atr_ratio") or 1.0),
                "expected_r": float(ctx.get("timemachine_avg_r") or ctx.get("expected_r") or 0.0),
                "committee_confidence": float(ctx.get("committee_confidence") or 0.0),
                "consensus_score": float(ctx.get("consensus_score") or 0.0),
                "risk_pct": float(ctx.get("risk_pct") or 0.0),
                "slippage_pips": float(ctx.get("slippage_pips") or 0.0),
                "spread_pips": float(ctx.get("spread_pips") or 0.0),
                "latency_ms": float(ctx.get("latency_ms") or 0.0),
                "killzone": str(ctx.get("killzone", "")),
                "recorded_at_venezuela": str(ctx.get("recorded_at_venezuela", "")),
                "saved_at_utc": str(ctx.get("recorded_at_utc") or ctx.get("opened_at_utc", "")),
                "source": "trade_journal_pending_contexts",
            }
    return None


def reconcile_closed_snapshots(engine: Optional[Any] = None) -> Dict[str, Any]:
    """
    Concilia snapshots guardados en `ai_trade_snapshots.json` que ya se cerraron en el diario o MT5,
    almacenando el resultado real (`WIN`/`LOSS`/`BE`, R realizado y PnL neto) para retroalimentación IA.
    """
    with _SNAPSHOT_LOCK:
        db = _read_json_safe(SNAPSHOTS_PATH, {})
    if not isinstance(db, dict) or not db:
        return {"reconciled": 0, "total_closed": 0}

    open_tickets_now: set = set()
    try:
        if engine is not None and hasattr(engine, "get_open_positions"):
            open_tickets_now = {int(p.get("ticket", 0)) for p in (engine.get_open_positions() or [])}
    except Exception:
        pass

    journal = _read_json_safe(JOURNAL_PATH, {})
    closed_by_pid: Dict[int, Dict[str, Any]] = {}
    if isinstance(journal, dict):
        for tr in (journal.get("closed_trades") or []):
            if not isinstance(tr, dict):
                continue
            for id_k in ("position_id", "order_ticket"):
                val_id = int(tr.get(id_k) or 0)
                if val_id > 0:
                    closed_by_pid[val_id] = tr

    updated = 0
    for t_key, snap in list(db.items()):
        if not isinstance(snap, dict):
            continue
        try:
            t_int = int(t_key)
        except Exception:
            continue
        if t_int in open_tickets_now:
            continue

        existing_out = snap.get("outcome")
        tr_j = closed_by_pid.get(t_int)

        # Reparar outcomes corruptos previos donde `net_pnl_usd` quedó en 0.0 por leer la clave equivocada
        needs_repair = False
        if isinstance(existing_out, dict):
            if tr_j is not None:
                real_j_pnl = tr_j.get("net_pnl")
                if real_j_pnl is None:
                    real_j_pnl = tr_j.get("net_pnl_usd", 0.0)
                real_j_pnl_f = round(float(real_j_pnl or 0.0), 2)
                stored_pnl_f = round(float(existing_out.get("net_pnl_usd") or 0.0), 2)
                if abs(real_j_pnl_f - stored_pnl_f) > 0.05:
                    needs_repair = True
            if not needs_repair:
                continue

        if tr_j is not None:
            raw_j_pnl = tr_j.get("net_pnl")
            if raw_j_pnl is None:
                raw_j_pnl = tr_j.get("net_pnl_usd", 0.0)
            net_v = round(float(raw_j_pnl or 0.0), 2)
            r_v = round(float(tr_j.get("realized_r") or 0.0), 3)
            snap["outcome"] = {
                "status": "BE" if (abs(r_v) <= 0.12 and abs(net_v) < 5.0) else ("WIN" if net_v > 0 else "LOSS"),
                "net_pnl_usd": net_v,
                "realized_r": r_v,
                "close_reason": str(tr_j.get("close_reason", "")),
                "closed_at": str(tr_j.get("closed_at_utc") or tr_j.get("closed_at_venezuela") or ""),
                "source": "trade_journal",
            }
            updated += 1
            continue

        closed_mt5 = _fetch_closed_ticket_summary(t_int)
        if closed_mt5 and closed_mt5.get("found_closed"):
            net_v = round(float(closed_mt5.get("net_pnl") or 0.0), 2)
            risk_ref = max(0.25, float(snap.get("risk_usd") or 1.0))
            r_v = round(net_v / risk_ref, 3) if float(snap.get("risk_usd") or 0.0) > 0 else 0.0
            snap["outcome"] = {
                "status": "BE" if (abs(r_v) <= 0.12 and abs(net_v) < 5.0 and float(snap.get("risk_usd") or 0.0) > 0) else ("WIN" if net_v > 0 else "LOSS"),
                "net_pnl_usd": net_v,
                "realized_r": r_v,
                "close_reason": str(closed_mt5.get("comment", "")),
                "closed_at": str(closed_mt5.get("close_time_utc", "")),
                "source": "mt5_history",
            }
            updated += 1

    if updated > 0:
        with _SNAPSHOT_LOCK:
            _write_json_atomic(SNAPSHOTS_PATH, db)

    closed_list = [s for s in db.values() if isinstance(s, dict) and isinstance(s.get("outcome"), dict)]
    return {"reconciled": updated, "total_closed": len(closed_list)}


def _get_audited_outcomes_summary(clean_sym: str) -> Dict[str, Any]:
    with _SNAPSHOT_LOCK:
        db = _read_json_safe(SNAPSHOTS_PATH, {})
    if not isinstance(db, dict):
        return {"total_closed": 0}
    closed = [
        s for s in db.values()
        if isinstance(s, dict) and isinstance(s.get("outcome"), dict)
    ]
    if not closed:
        return {"total_closed": 0}
    wins = sum(1 for s in closed if s["outcome"].get("status") == "WIN")
    losses = sum(1 for s in closed if s["outcome"].get("status") == "LOSS")
    avg_r = round(sum(float(s["outcome"].get("realized_r") or 0.0) for s in closed) / len(closed), 3)
    sym_closed = [s for s in closed if str(s.get("clean_symbol") or "") == clean_sym]
    return {
        "total_closed": len(closed),
        "wins": wins,
        "losses": losses,
        "win_rate_pct": round((wins / len(closed)) * 100.0, 1),
        "avg_realized_r": avg_r,
        "recent_symbol_outcomes": [
            {
                "ticket": s.get("ticket"),
                "setup": s.get("setup"),
                "status": s["outcome"].get("status"),
                "net_pnl_usd": s["outcome"].get("net_pnl_usd"),
                "realized_r": s["outcome"].get("realized_r"),
            }
            for s in sym_closed[-3:]
        ],
    }


# =====================================================================
# ESTADÍSTICAS HISTÓRICAS Y CONTEXTO EN VIVO DESDE MT5
# =====================================================================

def _compute_hourly_historical_stats(
    df_h1: Optional[pd.DataFrame],
    side: str,
    pip_size: float,
    server_hour: int,
) -> Dict[str, Any]:
    """
    Calcula estadísticas empíricas reales sobre las últimas ~500 velas H1 del símbolo en MT5:
    comportamiento en la misma hora del servidor MT5 (`df_h1["time"]`) vs promedio general.
    """
    if df_h1 is None or len(df_h1) < 30 or pip_size <= 0:
        return {"available": False}
    try:
        df = df_h1.copy()
        df["time"] = pd.to_datetime(df["time"])
        df["hour_srv"] = df["time"].dt.hour
        df["range_pips"] = (df["high"].astype(float) - df["low"].astype(float)) / pip_size
        df["body_pips"] = (df["close"].astype(float) - df["open"].astype(float)) / pip_size

        same_h = df[df["hour_srv"] == int(server_hour)]
        bull_bars = int((df["body_pips"] > 0).sum())
        bear_bars = int((df["body_pips"] < 0).sum())

        if len(same_h) >= 5:
            if side == "BUY":
                favorable = int((same_h["body_pips"] > 0).sum())
            else:
                favorable = int((same_h["body_pips"] < 0).sum())
            same_h_fav_pct = round((favorable / len(same_h)) * 100.0, 1)
            same_h_avg_range = round(float(same_h["range_pips"].mean()), 1)
            same_h_avg_body = round(float(same_h["body_pips"].mean()), 2)
        else:
            same_h_fav_pct = None
            same_h_avg_range = None
            same_h_avg_body = None

        # Rango multi-día H4 / H1
        h_high = float(df["high"].max())
        h_low = float(df["low"].min())
        last_close = float(df["close"].iloc[-1])
        pos_in_range_pct = round(((last_close - h_low) / max(h_high - h_low, 1e-9)) * 100.0, 1)

        return {
            "available": True,
            "h1_bars_sample": int(len(df)),
            "h1_overall_avg_range_pips": round(float(df["range_pips"].mean()), 1),
            "h1_recent_bull_pct": round((bull_bars / len(df)) * 100.0, 1),
            "h1_recent_bear_pct": round((bear_bars / len(df)) * 100.0, 1),
            "mt5_server_hour": int(server_hour),
            "same_hour_samples": int(len(same_h)),
            "same_hour_favorable_close_pct": same_h_fav_pct,
            "same_hour_avg_range_pips": same_h_avg_range,
            "same_hour_avg_signed_body_pips": same_h_avg_body,
            "lookback_high": round(h_high, 5),
            "lookback_low": round(h_low, 5),
            "price_percentile_in_h1_range": pos_in_range_pct,
        }
    except Exception:
        return {"available": False}


def _compute_daily_adr_and_d1_context(
    df_d1: Optional[pd.DataFrame],
    today_high: Optional[float],
    today_low: Optional[float],
    current_price: float,
    tp: float,
    side: str,
    pip_size: float,
    digits: int,
) -> Dict[str, Any]:
    """
    Calcula el sesgo estructural Diario (D1) y el Rango Diario Promedio real (ADR-14 / ADR-5),
    el % de ADR ya consumido hoy y si el Take Profit exige una expansión por encima del rango diario típico.
    """
    if df_d1 is None or len(df_d1) < 6 or pip_size <= 0:
        return {"available": False}
    try:
        df = df_d1.copy()
        highs = df["high"].astype(float)
        lows = df["low"].astype(float)
        opens = df["open"].astype(float)
        closes = df["close"].astype(float)

        # Excluir la vela diaria en formación al calcular el ADR histórico
        completed = df.iloc[:-1] if len(df) >= 7 else df
        ranges_pips = (completed["high"].astype(float) - completed["low"].astype(float)) / pip_size
        adr_14 = round(float(ranges_pips.tail(14).mean()), 1)
        adr_5 = round(float(ranges_pips.tail(5).mean()), 1)

        cur_open = float(opens.iloc[-1])
        cur_high = float(today_high) if (today_high and today_high > 0) else float(highs.iloc[-1])
        cur_low = float(today_low) if (today_low and today_low > 0) else float(lows.iloc[-1])
        prev_close = float(closes.iloc[-2]) if len(closes) >= 2 else cur_open

        today_range_pips = round(max(0.0, (cur_high - cur_low) / pip_size), 1)
        adr_consumed_pct = round((today_range_pips / max(adr_14, 1e-9)) * 100.0, 1) if adr_14 > 0 else 0.0
        adr_remaining_pips = round(max(0.0, adr_14 - today_range_pips), 1)

        # Sesgo Diario D1 (EMA 10 vs EMA 20 + posición frente a apertura de hoy y cierre previo)
        e10 = float(closes.ewm(span=min(10, len(closes)), adjust=False).mean().iloc[-1])
        e20 = float(closes.ewm(span=min(20, len(closes)), adjust=False).mean().iloc[-1])
        last_c = float(closes.iloc[-1])
        if last_c > e10 and e10 > e20:
            d1_bias = "BULLISH"
        elif last_c < e10 and e10 < e20:
            d1_bias = "BEARISH"
        else:
            d1_bias = "MIXED/RANGE"

        # Verificar cuánto % del ADR-14 exigiría alcanzar el TP desde el extremo opuesto del día de hoy
        tp_projected_day_range_pips: Optional[float] = None
        tp_projected_adr_pct: Optional[float] = None
        tp_requires_adr_expansion = False
        adr_warning = ""
        if tp > 0 and adr_14 > 0:
            if side == "BUY":
                proj_rng = max(cur_high, tp) - cur_low
            else:
                proj_rng = cur_high - min(cur_low, tp)
            tp_projected_day_range_pips = round(max(0.0, proj_rng / pip_size), 1)
            tp_projected_adr_pct = round((tp_projected_day_range_pips / adr_14) * 100.0, 1)
            tp_requires_adr_expansion = tp_projected_adr_pct > 105.0

        if adr_consumed_pct >= 85.0:
            adr_warning = (
                f"⚠️ Agotamiento ADR: hoy ya se recorrieron {today_range_pips:.1f}p de un ADR(14) de {adr_14:.1f}p "
                f"({adr_consumed_pct:.0f}% consumido; quedan ~{adr_remaining_pips:.1f}p de recorrido promedio)."
            )
        elif tp_requires_adr_expansion and tp_projected_adr_pct is not None and tp_projected_day_range_pips is not None:
            adr_warning = (
                f"⚠️ TP exige expansión de rango diario: llegar al TP llevaría el día a {tp_projected_day_range_pips:.1f}p "
                f"({tp_projected_adr_pct:.0f}% del ADR-14 de {adr_14:.1f}p)."
            )

        return {
            "available": True,
            "d1_bias": d1_bias,
            "d1_close": round(last_c, digits),
            "d1_ema10": round(e10, digits),
            "d1_ema20": round(e20, digits),
            "today_open_d1": round(cur_open, digits),
            "prev_day_close_d1": round(prev_close, digits),
            "adr_14_pips": adr_14,
            "adr_5_pips": adr_5,
            "today_range_pips": today_range_pips,
            "adr_consumed_pct": adr_consumed_pct,
            "adr_remaining_pips": adr_remaining_pips,
            "tp_projected_day_range_pips": tp_projected_day_range_pips,
            "tp_projected_adr_pct": tp_projected_adr_pct,
            "tp_requires_adr_expansion": tp_requires_adr_expansion,
            "adr_warning": adr_warning,
        }
    except Exception:
        return {"available": False}


def _compute_institutional_liquidity_levels(
    df_h1: Optional[pd.DataFrame],
    srv_now: datetime,
    current_price: float,
    sl: float,
    tp: float,
    side: str,
    pip_size: float,
    digits: int,
    entry_price: float = 0.0,
    be_trigger_price: Optional[float] = None,
    be_trigger_r: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Calcula niveles institucionales reales en hora del servidor MT5:
    - PDH / PDL / PDC (Máximo, Mínimo y Cierre del Día Anterior de negociación).
    - Today High / Low y Rango de Sesión Asiática de hoy (`00:00–07:59 Srv`).
    - Distancias en pips desde el precio actual y alertas de liquidez frente a SL, TP y BE+ (incluyendo trampa BE+ vs PDL/PDH y magnetismo de SL sobre niveles rotos).
    """
    if df_h1 is None or len(df_h1) < 10 or pip_size <= 0:
        return {"available": False}
    try:
        df = df_h1.copy()
        df["time"] = pd.to_datetime(df["time"])
        df["srv_date"] = df["time"].dt.date
        df["srv_hour"] = df["time"].dt.hour
        today_d = srv_now.date()

        today_df = df[df["srv_date"] == today_d]
        prev_dates = sorted(d for d in df["srv_date"].unique() if d < today_d)
        prev_df = df[df["srv_date"] == prev_dates[-1]] if prev_dates else pd.DataFrame()
        asia_df = today_df[(today_df["srv_hour"] >= 0) & (today_df["srv_hour"] <= 7)]
        if asia_df.empty and not prev_df.empty:
            asia_df = prev_df[(prev_df["srv_hour"] >= 0) & (prev_df["srv_hour"] <= 7)]

        out: Dict[str, Any] = {"available": True}
        warnings: List[str] = []
        be_traps: List[str] = []
        ref_entry = entry_price if entry_price > 0 else current_price

        if not prev_df.empty:
            pdh = round(float(prev_df["high"].max()), digits)
            pdl = round(float(prev_df["low"].min()), digits)
            pdc = round(float(prev_df["close"].iloc[-1]), digits)
            out["prev_day_date_srv"] = str(prev_dates[-1])
            out["pdh"] = pdh
            out["pdl"] = pdl
            out["pdc"] = pdc
            out["dist_to_pdh_pips"] = round((pdh - current_price) / pip_size, 1)
            out["dist_to_pdl_pips"] = round((current_price - pdl) / pip_size, 1)
            if sl > 0:
                if side == "SELL" and 0.0 <= (pdh - sl) <= (pip_size * 3.0):
                    warnings.append(f"⚠️ SL ({_fmt_price(sl, digits)}) quedó {round((pdh - sl) / pip_size, 1)}p por delante de PDH ({_fmt_price(pdh, digits)}) (imán de barrido de liquidez).")
                elif side == "BUY" and 0.0 <= (sl - pdl) <= (pip_size * 3.0):
                    warnings.append(f"⚠️ SL ({_fmt_price(sl, digits)}) quedó {round((sl - pdl) / pip_size, 1)}p por delante de PDL ({_fmt_price(pdl, digits)}) (imán de barrido de liquidez).")
                # Proximidad del SL a nivel de polaridad roto (PDL en SELL o PDH en BUY)
                if side == "SELL" and abs(sl - pdl) <= (pip_size * 2.5):
                    warnings.append(f"⚠️ SL ({_fmt_price(sl, digits)}) descansa a solo {round(abs(sl - pdl) / pip_size, 1)}p del PDL ({_fmt_price(pdl, digits)}), expuesto a un retesteo con mecha.")
                elif side == "BUY" and abs(sl - pdh) <= (pip_size * 2.5):
                    warnings.append(f"⚠️ SL ({_fmt_price(sl, digits)}) descansa a solo {round(abs(sl - pdh) / pip_size, 1)}p del PDH ({_fmt_price(pdh, digits)}), expuesto a un retesteo con mecha.")

        if not today_df.empty:
            out["today_high"] = round(float(today_df["high"].max()), digits)
            out["today_low"] = round(float(today_df["low"].min()), digits)

        if not asia_df.empty:
            ah = round(float(asia_df["high"].max()), digits)
            al = round(float(asia_df["low"].min()), digits)
            out["asia_session_high"] = ah
            out["asia_session_low"] = al
            out["dist_to_asia_high_pips"] = round((ah - current_price) / pip_size, 1)
            out["dist_to_asia_low_pips"] = round((current_price - al) / pip_size, 1)
            if sl > 0:
                if side == "SELL" and 0.0 <= (ah - sl) <= (pip_size * 2.5):
                    warnings.append(f"⚠️ SL ({_fmt_price(sl, digits)}) quedó {round((ah - sl) / pip_size, 1)}p delante del Asia High ({_fmt_price(ah, digits)}) (zona de barrido).")
                elif side == "BUY" and 0.0 <= (sl - al) <= (pip_size * 2.5):
                    warnings.append(f"⚠️ SL ({_fmt_price(sl, digits)}) quedó {round((sl - al) / pip_size, 1)}p delante del Asia Low ({_fmt_price(al, digits)}) (zona de barrido).")
                # También detectar SL pegado al nivel roto de Asia (ej. SELL con SL pegado a Asia Low)
                if side == "SELL" and abs(sl - al) <= (pip_size * 2.5):
                    warnings.append(f"⚠️ SL ({_fmt_price(sl, digits)}) está pegado a solo {round(abs(sl - al) / pip_size, 1)}p del Asia Low ({_fmt_price(al, digits)}): un simple retesteo de liquidez puede barrerlo.")
                elif side == "BUY" and abs(sl - ah) <= (pip_size * 2.5):
                    warnings.append(f"⚠️ SL ({_fmt_price(sl, digits)}) está pegado a solo {round(abs(sl - ah) / pip_size, 1)}p del Asia High ({_fmt_price(ah, digits)}): un simple retesteo de liquidez puede barrerlo.")

        if tp > 0 and "pdl" in out and side == "SELL" and tp < out["pdl"]:
            warnings.append(f"ℹ️ TP ({_fmt_price(tp, digits)}) apunta más allá del PDL ({_fmt_price(out['pdl'], digits)}); vigilar posible absorción institucional en PDL.")
        elif tp > 0 and "pdh" in out and side == "BUY" and tp > out["pdh"]:
            warnings.append(f"ℹ️ TP ({_fmt_price(tp, digits)}) apunta más allá del PDH ({_fmt_price(out['pdh'], digits)}); vigilar posible absorción institucional en PDH.")

        # Cruce crítico: Trampa BE+ vs Liquidez (PDL/PDH/Asia)
        if be_trigger_price is not None and be_trigger_price > 0 and ref_entry > 0:
            be_r_lbl = f" (+{float(be_trigger_r):.2f}R)" if be_trigger_r else ""
            if side == "SELL":
                if "pdl" in out and be_trigger_price < out["pdl"] < ref_entry:
                    gap_p = round((out["pdl"] - be_trigger_price) / pip_size, 1)
                    trap = (
                        f"🚨 TRAMPA BE+ vs PDL: el Break-Even+{be_r_lbl} recién se activa en {_fmt_price(be_trigger_price, digits)}, "
                        f"que está {gap_p}p DEBAJO del PDL ({_fmt_price(out['pdl'], digits)}). "
                        "Si el precio rebota por absorción compradora en el PDL, la operación NO quedará protegida en Break-Even."
                    )
                    be_traps.append(trap)
                    warnings.append(trap)
                if "asia_session_low" in out and be_trigger_price < out["asia_session_low"] < ref_entry:
                    gap_a = round((out["asia_session_low"] - be_trigger_price) / pip_size, 1)
                    trap_a = (
                        f"⚠️ BE+ debajo de Asia Low: el Break-Even+{be_r_lbl} ({_fmt_price(be_trigger_price, digits)}) "
                        f"exige romper primero el Asia Low ({_fmt_price(out['asia_session_low'], digits)}) por {gap_a}p."
                    )
                    be_traps.append(trap_a)
                    warnings.append(trap_a)
            elif side == "BUY":
                if "pdh" in out and ref_entry < out["pdh"] < be_trigger_price:
                    gap_p = round((be_trigger_price - out["pdh"]) / pip_size, 1)
                    trap = (
                        f"🚨 TRAMPA BE+ vs PDH: el Break-Even+{be_r_lbl} recién se activa en {_fmt_price(be_trigger_price, digits)}, "
                        f"que está {gap_p}p ENCIMA del PDH ({_fmt_price(out['pdh'], digits)}). "
                        "Si el precio rebota por absorción vendedora en el PDH, la operación NO quedará protegida en Break-Even."
                    )
                    be_traps.append(trap)
                    warnings.append(trap)
                if "asia_session_high" in out and ref_entry < out["asia_session_high"] < be_trigger_price:
                    gap_a = round((be_trigger_price - out["asia_session_high"]) / pip_size, 1)
                    trap_a = (
                        f"⚠️ BE+ encima de Asia High: el Break-Even+{be_r_lbl} ({_fmt_price(be_trigger_price, digits)}) "
                        f"exige romper primero el Asia High ({_fmt_price(out['asia_session_high'], digits)}) por {gap_a}p."
                    )
                    be_traps.append(trap_a)
                    warnings.append(trap_a)

        out["be_vs_liquidity_traps"] = be_traps
        out["liquidity_warnings"] = warnings
        return out
    except Exception:
        return {"available": False}


def _summarize_candles(df: Optional[pd.DataFrame], n: int = 8, digits: int = 5, pip_size: float = 0.0001) -> List[Dict[str, Any]]:
    if df is None or len(df) == 0:
        return []
    out: List[Dict[str, Any]] = []
    tail = df.tail(n)
    for _, row in tail.iterrows():
        try:
            o = float(row["open"])
            h = float(row["high"])
            l = float(row["low"])
            c = float(row["close"])
            rng = max(h - l, 1e-9)
            body = c - o
            uw = h - max(o, c)
            lw = min(o, c) - l
            t_str = f"{str(row['time'])[:16]} Srv"
            out.append({
                "t_srv": t_str,
                "o": round(o, digits),
                "h": round(h, digits),
                "l": round(l, digits),
                "c": round(c, digits),
                "dir": "BULL" if body > 0 else ("BEAR" if body < 0 else "DOJI"),
                "range_p": round(rng / max(pip_size, 1e-9), 1),
                "upper_wick_pct": round((uw / rng) * 100.0, 0),
                "lower_wick_pct": round((lw / rng) * 100.0, 0),
            })
        except Exception:
            continue
    return out


def _estimate_net_and_margin(eng: Any, pos: Dict[str, Any]) -> Tuple[float, float, float, float]:
    """
    Calcula (net_pnl, commission_usd, pos_margin_usd, risk_at_sl_usd) usando MT5 si está disponible.
    Evita importaciones circulares con telegram_notifier.
    """
    ticket = int(pos.get("ticket", 0))
    raw_sym = str(pos.get("symbol", ""))
    side = str(pos.get("side", "BUY")).upper()
    vol = float(pos.get("volume", 0.01))
    p_open = float(pos.get("price_open", 0.0))
    p_sl = float(pos.get("sl", 0.0))
    p_profit = float(pos.get("profit", 0.0))
    p_swap = float(pos.get("swap", 0.0))

    open_fee = 0.0
    pos_margin = 0.0
    risk_at_sl = 0.0
    try:
        import MetaTrader5 as mt5
        with MT5_GLOBAL_LOCK:
            if ticket > 0:
                deals = mt5.history_deals_get(position=ticket)
                if deals:
                    for d in deals:
                        if getattr(d, "entry", None) == 0:
                            open_fee += abs(float(getattr(d, "commission", 0.0)))
            order_type = mt5.ORDER_TYPE_BUY if side == "BUY" else mt5.ORDER_TYPE_SELL
            pos_margin = float(mt5.order_calc_margin(order_type, raw_sym, vol, p_open) or 0.0)
            if p_sl > 0:
                calc_p = mt5.order_calc_profit(order_type, raw_sym, vol, p_open, p_sl)
                if calc_p is not None:
                    # Si SL ya está en ganancia (BE+), el riesgo en SL es 0 o ganancia asegurada
                    risk_at_sl = -float(calc_p)
    except Exception:
        pass

    if ".0" in raw_sym:
        if open_fee <= 0:
            open_fee = vol * 6.0
        total_fee = round(open_fee * 2.0, 2)
    else:
        total_fee = round(open_fee, 2) if open_fee > 0 else round(vol * 3.0, 2)

    net_pnl = round(p_profit - total_fee + p_swap, 2)
    if risk_at_sl == 0.0 and p_sl > 0 and eng is not None:
        # Fallback matemático exacto con tick_value/tick_size (invariante Forex/JPY/Oro/Índices)
        try:
            sp = eng.get_symbol_specs(raw_sym)
            pip_size = float(sp.get("pip_size", 0.0001))
            tick_val = float(sp.get("trade_tick_value") or 0.0)
            tick_sz = float(sp.get("trade_tick_size") or sp.get("point") or 1e-5)
            usd_per_pip_per_lot = ((tick_val / tick_sz) * pip_size) if (tick_val > 0 and tick_sz > 0) else 10.0
            diff_pips = (p_open - p_sl) / pip_size if side == "BUY" else (p_sl - p_open) / pip_size
            risk_at_sl = round(diff_pips * usd_per_pip_per_lot * vol, 2)
        except Exception:
            pass
    risk_at_sl_net = round(risk_at_sl + total_fee, 2) if p_sl > 0 else 0.0
    return net_pnl, total_fee, round(pos_margin, 2), risk_at_sl_net


def build_position_keyboard(
    ticket: int,
    clean_sym: str,
    side: str,
    net_pnl: Optional[float] = None,
    in_chat: bool = True,
    model_key: Optional[str] = None,
) -> Dict[str, Any]:
    """Construye los botones inline ligados inequívocamente al `#ticket` de la operación y al modelo activo."""
    m_info = resolve_advisor_model(model_key)
    other_models = [
        cfg_m for k_m, cfg_m in ADVISOR_MODEL_CHOICES.items()
        if k_m != m_info["key"]
    ]
    rows: List[List[Dict[str, str]]] = [
        [
            {"text": f"💬 Preguntar #{ticket} {clean_sym}", "callback_data": f"ai_chat_{ticket}"},
            {"text": f"🔄 Re-Analizar ({m_info['label']})", "callback_data": f"ai_run_{ticket}_{m_info['key']}"},
        ],
    ]
    for i in range(0, len(other_models), 2):
        rows.append([
            {"text": f"Ver con {om['btn']}", "callback_data": f"ai_run_{ticket}_{om['key']}"}
            for om in other_models[i : i + 2]
        ])
    if net_pnl is not None:
        btn_icon = "✅" if net_pnl >= 0 else "❌"
        net_str = f"+${net_pnl:.2f}" if net_pnl >= 0 else f"-${abs(net_pnl):.2f}"
        rows.append([
            {"text": f"{btn_icon} Cerrar #{ticket} ({net_str})", "callback_data": f"close_{ticket}"}
        ])
    else:
        rows.append([
            {"text": f"❌ Cerrar #{ticket} {clean_sym}", "callback_data": f"close_{ticket}"}
        ])

    bottom_row: List[Dict[str, str]] = []
    if in_chat:
        bottom_row.append({"text": "🔒 Cerrar Chat IA", "callback_data": f"ai_close_{ticket}"})
    bottom_row.append({"text": "📂 Ver /status", "callback_data": "cmd_status"})
    rows.append(bottom_row)
    return {"inline_keyboard": rows}


def build_ai_model_selector_message(
    ticket: int,
    engine: Optional[Any] = None,
) -> Tuple[str, Dict[str, Any]]:
    """
    Construye el panel de selección de modelo de IA (Cloude, DeepSeek o Gemini)
    para analizar la operación `#ticket` abierta en MT5.
    """
    from mt5_execution_engine import get_shared_mt5_engine
    eng = engine or get_shared_mt5_engine()
    acc = eng.get_account_summary()
    if not acc.get("connected"):
        return (
            "⚠️ <b>MetaTrader 5 desconectado.</b> No se pudo consultar la posición.",
            {"inline_keyboard": [[{"text": "📂 Ver /status", "callback_data": "cmd_status"}]]},
        )

    positions = eng.get_open_positions()
    pos = next((p for p in positions if int(p.get("ticket", 0)) == int(ticket)), None)
    if not pos:
        ci = _fetch_closed_ticket_summary(int(ticket))
        if ci and ci.get("found_closed"):
            net_v = float(ci.get("net_pnl", 0.0))
            icon = "🟢" if net_v >= 0 else "🔴"
            return (
                f"📋 <b>POSICIÓN #{int(ticket)} YA CERRADA EN MT5</b>\n"
                "━━━━━━━━━━━━━━\n"
                f"• <b>Par:</b> <b>{html.escape(str(ci.get('clean_symbol', '')))}</b> ({ci.get('volume', 0.0):.2f} lotes)\n"
                f"• <b>Resultado Neto Real:</b> {icon} <b>${net_v:+.2f} USD</b>",
                {"inline_keyboard": [[{"text": "📂 Ver /status", "callback_data": "cmd_status"}]]},
            )
        return (
            f"ℹ️ La posición <b>#{int(ticket)}</b> ya no figura abierta en MT5.",
            {"inline_keyboard": [[{"text": "📂 Ver /status", "callback_data": "cmd_status"}]]},
        )

    clean_sym = clean_symbol(str(pos.get("symbol", "")))
    side = str(pos.get("side", "")).upper()
    vol = float(pos.get("volume", 0.0))
    specs = eng.get_symbol_specs(str(pos.get("symbol", "")))
    digits = int(specs.get("digits", 5))
    net_pnl, _fee, _m, _rsl = _estimate_net_and_margin(eng, pos)
    r_m = float(pos.get("r_multiple", 0.0))
    net_icon = "🟢" if net_pnl >= 0 else "🔴"

    active_m = resolve_advisor_model(get_active_advisor_model_key())
    text = (
        f"🤖 <b>SELECCIONA LA IA PARA ANALIZAR · #{int(ticket)} {html.escape(clean_sym)} ({html.escape(side)})</b>\n"
        "━━━━━━━━━━━━━━\n"
        f"• <b>Posición:</b> <code>{vol:.2f}</code> lotes | <code>{_fmt_price(float(pos.get('price_open', 0)), digits)}</code> ➔ <code>{_fmt_price(float(pos.get('price_current', 0)), digits)}</code>\n"
        f"• <b>SL:</b> <code>{_fmt_price(float(pos.get('sl', 0)), digits)}</code> | <b>TP:</b> <code>{_fmt_price(float(pos.get('tp', 0)), digits)}</code>\n"
        f"• <b>Flotante Neto:</b> {net_icon} <b>{_fmt_usd(net_pnl)}</b> (<code>{r_m:+.2f}R</code>)\n"
        f"• <b>Predeterminado activo:</b> {html.escape(active_m['btn'])}\n\n"
        "Elige con qué modelo quieres auditar esta operación y abrir el chat dedicado:\n"
        f"• 🐋 <b>DeepSeek V4.1</b> (<code>{ADVISOR_MODEL_CHOICES['deepseek']['model_id']}</code>)\n"
        f"• 🌟 <b>Gemini 4 Neon</b> (<code>{ADVISOR_MODEL_CHOICES['geminineon']['model_id']}</code>)\n"
        f"• 🧠 <b>Claude Haiku</b> (<code>{ADVISOR_MODEL_CHOICES['cloude']['model_id']}</code>)\n"
        f"• 💎 <b>Gemini Flash</b> (<code>{ADVISOR_MODEL_CHOICES['gemini']['model_id']}</code>)"
    )
    markup = {
        "inline_keyboard": [
            [
                {"text": "🐋 DeepSeek V4.1", "callback_data": f"ai_run_{int(ticket)}_deepseek"},
                {"text": "🌟 Gemini 4 Neon", "callback_data": f"ai_run_{int(ticket)}_geminineon"},
            ],
            [
                {"text": "🧠 Claude Haiku", "callback_data": f"ai_run_{int(ticket)}_cloude"},
                {"text": "💎 Gemini Flash", "callback_data": f"ai_run_{int(ticket)}_gemini"},
            ],
            [
                {"text": "🧠 Cambiar Modelo IA Predeterminado", "callback_data": "ai_comm_menu"},
            ],
            [
                {"text": "📂 Ver /status", "callback_data": "cmd_status"},
                {"text": "🎛️ Menú", "callback_data": "back_to_menu"},
            ],
        ]
    }
    return text, markup


def _fetch_closed_ticket_summary(ticket: int) -> Optional[Dict[str, Any]]:
    """Verifica en el historial de MT5 si un ticket ya fue cerrado."""
    try:
        import MetaTrader5 as mt5
        with MT5_GLOBAL_LOCK:
            deals = mt5.history_deals_get(position=int(ticket))
        if not deals:
            return None
        close_deals = [d for d in deals if is_real_trade_close_deal(d)]
        open_deals = [d for d in deals if getattr(d, "entry", None) == 0]
        if not close_deals:
            return None
        d_c = close_deals[-1]
        d_o = open_deals[0] if open_deals else None
        tot_vol = round(sum(float(getattr(d, "volume", 0.0) or 0.0) for d in close_deals), 2)
        net = sum(float(getattr(d, "profit", 0.0)) + float(getattr(d, "swap", 0.0)) + float(getattr(d, "commission", 0.0)) for d in deals)
        return {
            "found_closed": True,
            "ticket": int(ticket),
            "symbol": str(getattr(d_c, "symbol", "")),
            "clean_symbol": clean_symbol(str(getattr(d_c, "symbol", ""))),
            "volume": tot_vol,
            "partial_exits_count": len(close_deals),
            "entry_price": float(getattr(d_o, "price", 0.0)) if d_o else 0.0,
            "close_price": float(getattr(d_c, "price", 0.0)),
            "net_pnl": round(net, 2),
            "close_time_utc": datetime.fromtimestamp(int(getattr(d_c, "time", 0)), tz=timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
            "comment": str(getattr(d_c, "comment", "")),
        }
    except Exception:
        return None


_STRATEGY_NAME_MAP: Dict[str, str] = {
    "orb_breakout_long_fresh": "Apertura Institucional ORB (Ruptura Fresca Alcista)",
    "orb_breakout_short_fresh": "Apertura Institucional ORB (Ruptura Fresca Bajista)",
    "orb_pullback_retest_long": "Apertura Institucional ORB (Retesteo en Descuento Alcista)",
    "orb_pullback_retest_short": "Apertura Institucional ORB (Retesteo en Premium Bajista)",
    "vwap_range_mr_long": "Reversión Lateral a Session VWAP (Compra en Banda Inferior)",
    "vwap_range_mr_short": "Reversión Lateral a Session VWAP (Venta en Banda Superior)",
    "bb_ema_wick_long": "Bollinger M15/M5 + Mecha de Rechazo Alcista + EMA 50/200",
    "bb_ema_wick_short": "Bollinger M15/M5 + Mecha de Rechazo Bajista + EMA 50/200",
}


def _evaluate_live_strategy_thesis(
    snap: Optional[Dict[str, Any]],
    side: str,
    p_open: float,
    p_curr: float,
    p_sl: float,
    p_tp: float,
    ind: Dict[str, Any],
    regime_info: Dict[str, Any],
    digits: int,
    mins_open: float,
    max_hold_min: int,
) -> Dict[str, Any]:
    """
    Auditoría determinista en Python (cero invenciones del LLM):
    Identifica la estrategia EXACTA que disparó el ticket y verifica contra datos reales de MT5
    si su tesis técnica sigue VIGENTE, DEBILITADA o INVALIDADA.
    """
    side_u = str(side or "BUY").upper()
    setup_code = str((snap or {}).get("setup") or "").strip()
    strat_engine = str((snap or {}).get("strategy_engine") or (snap or {}).get("strategy_family") or "").strip()

    if not strat_engine and setup_code:
        su = setup_code.lower()
        if su.startswith("vwap_range_mr"):
            strat_engine = "VWAP_RANGE_MR"
        elif su.startswith("bb_ema_wick"):
            strat_engine = "BB_EMA_WICK"
        elif su.startswith("orb"):
            strat_engine = "DST_ORB"

    if not setup_code and not strat_engine:
        strat_engine = "MANUAL_O_SIN_SNAPSHOT"

    strategy_name_es = _STRATEGY_NAME_MAP.get(
        setup_code.lower(),
        (
            "Apertura Institucional ORB" if strat_engine == "DST_ORB"
            else "Reversión Lateral a Session VWAP" if strat_engine == "VWAP_RANGE_MR"
            else "Bollinger + Mecha de Rechazo + EMA 50/200" if strat_engine == "BB_EMA_WICK"
            else "Orden Manual o Sin Snapshot Registrado (NO inventar estrategia)"
        ),
    )

    reg_now = str(regime_info.get("regime") or "UNKNOWN").upper()
    dir_now = str(regime_info.get("trend_direction") or "NEUTRAL").upper()
    adx_now = float(regime_info.get("adx") or 0.0)
    vwap_now = float(ind.get("vwap") or 0.0)
    ema300_now = float(ind.get("ema_300") or 0.0)
    p_vs_vwap = str(ind.get("price_vs_vwap") or "")
    p_vs_ema300 = str(ind.get("price_vs_ema300") or "")
    bb_m5 = float(ind.get("bb_percent_b") if ind.get("bb_percent_b") is not None else 0.5)

    opposing_dir = "BEARISH" if side_u == "BUY" else "BULLISH"
    aligned_dir = "BULLISH" if side_u == "BUY" else "BEARISH"
    opposing_strong_trend = (reg_now == "TRENDING_STRONG" and dir_now == opposing_dir)
    opposing_trend = (reg_now in ("TRENDING_STRONG", "TRENDING_NORMAL") and dir_now == opposing_dir)

    checks_passed: List[str] = []
    checks_failed: List[str] = []
    critical_fail = False

    if strat_engine == "DST_ORB":
        vwap_ok = (side_u == "BUY" and p_vs_vwap == "ABOVE") or (side_u == "SELL" and p_vs_vwap == "BELOW")
        ema300_ok = (side_u == "BUY" and p_vs_ema300 == "ABOVE") or (side_u == "SELL" and p_vs_ema300 == "BELOW")
        if vwap_ok:
            checks_passed.append(f"Precio alineado con Session VWAP M5 ({_fmt_price(vwap_now, digits)} · {p_vs_vwap})")
        else:
            checks_failed.append(f"Precio perdió Session VWAP M5 ({_fmt_price(vwap_now, digits)} · ahora {p_vs_vwap})")

        if ema300_ok:
            checks_passed.append(f"Precio alineado con EMA 300 M5 ({_fmt_price(ema300_now, digits)} · {p_vs_ema300})")
        else:
            checks_failed.append(f"Precio perdió EMA 300 M5 ({_fmt_price(ema300_now, digits)} · ahora {p_vs_ema300})")

        if opposing_trend:
            checks_failed.append(f"Régimen M5 giró en contra: {reg_now} {dir_now} (ADX={adx_now:.1f})")
            if opposing_strong_trend:
                critical_fail = True
        else:
            checks_passed.append(f"Régimen M5 sin tendencia contraria ({reg_now} {dir_now}, ADX={adx_now:.1f})")

        or_mid = (snap or {}).get("or_mid")
        if or_mid is not None and float(or_mid) > 0:
            orm = float(or_mid)
            mid_ok = (p_curr >= orm) if side_u == "BUY" else (p_curr <= orm)
            if mid_ok:
                checks_passed.append(f"Estructura ORB defendida frente al punto medio ({_fmt_price(orm, digits)})")
            else:
                checks_failed.append(f"Precio perforó el punto medio del Opening Range ({_fmt_price(orm, digits)})")

        if (not vwap_ok) and (not ema300_ok):
            critical_fail = True

    elif strat_engine == "VWAP_RANGE_MR":
        if adx_now < 24.0:
            checks_passed.append(f"Régimen sigue compatible con reversión lateral (ADX={adx_now:.1f} < 24)")
        else:
            checks_failed.append(f"Mercado salió de rango hacia expansión tendencial (ADX={adx_now:.1f} >= 24)")
        if opposing_strong_trend:
            checks_failed.append(f"Ruptura tendencial fuerte EN CONTRA ({reg_now} {dir_now}, ADX={adx_now:.1f})")
            critical_fail = True
        elif opposing_trend:
            checks_failed.append(f"Presión tendencial moderada en contra ({reg_now} {dir_now}, ADX={adx_now:.1f})")
        else:
            checks_passed.append(f"Sin expansión tendencial contraria ({reg_now} {dir_now})")
        if vwap_now > 0:
            vwap_still_valid = (vwap_now >= p_curr) if side_u == "BUY" else (vwap_now <= p_curr)
            if vwap_still_valid:
                checks_passed.append(f"Imán objetivo Session VWAP ({_fmt_price(vwap_now, digits)}) sigue a favor")
            else:
                checks_passed.append(f"Precio ya superó Session VWAP ({_fmt_price(vwap_now, digits)}) a favor del trade")

    elif strat_engine == "BB_EMA_WICK":
        if opposing_strong_trend:
            checks_failed.append(f"Expansión tendencial fuerte EN CONTRA rompiendo rechazo ({reg_now} {dir_now}, ADX={adx_now:.1f})")
            critical_fail = True
        elif opposing_trend and adx_now >= 24.0:
            checks_failed.append(f"Tendencia contraria acelerando (ADX={adx_now:.1f} {dir_now})")
        else:
            checks_passed.append(f"Sin ruptura tendencial fuerte en contra ({reg_now} {dir_now}, ADX={adx_now:.1f})")

        if side_u == "BUY" and bool(ind.get("dropping_from_upper_bb")):
            checks_failed.append("Caída activa desde banda superior de Bollinger en contra del BUY")
        elif side_u == "SELL" and bool(ind.get("bouncing_from_lower_bb")):
            checks_failed.append("Rebote activo desde banda inferior de Bollinger en contra del SELL")
        else:
            checks_passed.append(f"Sin rebote contrario desde banda opuesta de Bollinger (%B M5={bb_m5:.2f})")

        ema_bias = str(ind.get("ema_50_200_bias") or "NEUTRAL")
        if ema_bias == aligned_dir:
            checks_passed.append(f"Sesgo EMA 50/200 M15 a favor ({ema_bias})")
        elif ema_bias == opposing_dir:
            checks_failed.append(f"Sesgo EMA 50/200 M15 en contra ({ema_bias})")

    else:
        checks_failed.append("No existe snapshot de estrategia del bot para este ticket (operación manual o previa).")

    if mins_open >= max_hold_min:
        checks_failed.append(f"Time-Stop agotado ({mins_open:.0f}/{max_hold_min} min).")

    if strat_engine == "MANUAL_O_SIN_SNAPSHOT":
        thesis_status = "SIN_SNAPSHOT_ESTRATEGIA"
    elif critical_fail or len(checks_failed) >= 2:
        thesis_status = "INVALIDADA"
    elif len(checks_failed) == 1:
        thesis_status = "DEBILITADA"
    else:
        thesis_status = "VIGENTE"

    return {
        "strategy_engine": strat_engine,
        "setup_code": setup_code or "N/A",
        "strategy_name_es": strategy_name_es,
        "entry_rule_original": str((snap or {}).get("entry_rule_description") or ""),
        "stop_rule_original": str((snap or {}).get("stop_label") or ""),
        "target_rule_original": str((snap or {}).get("target_label") or ""),
        "entry_regime_es": str((snap or {}).get("regime_es") or ""),
        "entry_regime_direction": str((snap or {}).get("regime_direction") or ""),
        "current_regime_es": str(regime_info.get("regime_es") or reg_now),
        "current_regime_direction": dir_now,
        "thesis_status": thesis_status,
        "checks_passed": checks_passed,
        "checks_failed": checks_failed,
        "verdict_summary": (
            f"Estrategia: {strategy_name_es} ({setup_code or strat_engine}) | Estado real: {thesis_status} "
            f"({len(checks_passed)} criterios a favor / {len(checks_failed)} incumplidos)."
        ),
    }


def build_live_position_context(ticket: int, engine: Optional[Any] = None) -> Dict[str, Any]:
    """
    Recopila TODO el contexto cuantitativo, técnico, de acción del precio, macroeconómico e histórico
    en vivo para una posición específica (`ticket`).
    """
    from mt5_execution_engine import MT5ExecutionEngine
    from prop_firm_eleven_agents import (
        Agent02_TraderNews,
        Agent07_TraderRisk,
        compute_m5_vwap_and_ema300,
        load_guide_config,
    )

    from mt5_execution_engine import get_shared_mt5_engine
    eng = engine or get_shared_mt5_engine()
    acc = eng.get_account_summary()
    if not acc.get("connected"):
        return {"error": "MetaTrader 5 está desconectado en este momento.", "ticket": int(ticket)}

    positions = eng.get_open_positions()
    pos = next((p for p in positions if int(p.get("ticket", 0)) == int(ticket)), None)
    if not pos:
        closed_info = _fetch_closed_ticket_summary(int(ticket))
        if closed_info:
            return {
                "is_open": False,
                "closed_info": closed_info,
                "snapshot": get_execution_snapshot(int(ticket)),
                "ticket": int(ticket),
            }
        return {
            "is_open": False,
            "error": f"La posición #{ticket} no está abierta actualmente en MetaTrader 5.",
            "ticket": int(ticket),
        }

    raw_sym = str(pos.get("symbol", ""))
    sym_clean = clean_symbol(raw_sym)
    side = str(pos.get("side", "BUY")).upper()
    vol = float(pos.get("volume", 0.0))
    p_open = float(pos.get("price_open", 0.0))
    p_curr = float(pos.get("price_current", 0.0))
    p_sl = float(pos.get("sl", 0.0))
    p_tp = float(pos.get("tp", 0.0))
    p_r = float(pos.get("r_multiple", 0.0))
    mins_open = float(pos.get("minutes_open", 0.0))

    bal = float(acc.get("balance", 0.0))
    eq = float(acc.get("equity", bal))
    cfg = load_guide_config(bal, eq)
    start_bal = float(cfg.get("starting_balance_usd", bal) or bal)
    specs = eng.get_symbol_specs(raw_sym)
    pip_size = float(specs.get("pip_size", 0.0001))
    digits = int(specs.get("digits", 5))
    spread_pips = float(specs.get("spread_pips", 0.0))

    snap = get_execution_snapshot(int(ticket))
    net_pnl, est_fee, pos_margin, risk_at_sl_net = _estimate_net_and_margin(eng, pos)

    # Distancias en pips exactas (conservando riesgo inicial real si el SL ya está en BE+)
    entry_move_pips = round(((p_curr - p_open) / pip_size) if side == "BUY" else ((p_open - p_curr) / pip_size), 1)
    snap_init_risk_dist = float((snap or {}).get("initial_risk_dist") or 0.0)
    if snap_init_risk_dist <= 0.0 and isinstance(snap, dict):
        _s_ent = float(snap.get("entry_price") or 0.0)
        _s_sl = float(snap.get("sl") or 0.0)
        if _s_ent > 0 and _s_sl > 0 and ((side == "BUY" and _s_sl < _s_ent) or (side == "SELL" and _s_sl > _s_ent)):
            snap_init_risk_dist = abs(_s_ent - _s_sl)

    if p_sl > 0:
        dist_to_sl_pips = round(((p_curr - p_sl) / pip_size) if side == "BUY" else ((p_sl - p_curr) / pip_size), 1)
        sl_at_be_or_better = (p_sl >= p_open) if side == "BUY" else (p_sl <= p_open)
        if sl_at_be_or_better and snap_init_risk_dist > 0.0:
            initial_risk_price = snap_init_risk_dist
        elif sl_at_be_or_better and float((snap or {}).get("sl_pips") or 0.0) > 0.0:
            initial_risk_price = float(snap["sl_pips"]) * pip_size
        else:
            initial_risk_price = abs(p_open - p_sl)
        initial_sl_pips = round(initial_risk_price / pip_size, 1) if initial_risk_price > 0 else None
    else:
        dist_to_sl_pips = None
        initial_risk_price = snap_init_risk_dist if snap_init_risk_dist > 0 else 0.0
        initial_sl_pips = round(initial_risk_price / pip_size, 1) if initial_risk_price > 0 else None
        sl_at_be_or_better = False

    if p_tp > 0:
        dist_to_tp_pips = round(((p_tp - p_curr) / pip_size) if side == "BUY" else ((p_curr - p_tp) / pip_size), 1)
        initial_tp_pips = round(abs(p_tp - p_open) / pip_size, 1)
    else:
        dist_to_tp_pips = None
        initial_tp_pips = None

    initial_rr = round(initial_tp_pips / initial_sl_pips, 2) if (initial_tp_pips and initial_sl_pips and initial_sl_pips > 0) else 0.0
    geometric_tp_to_sl_ratio = (
        round(dist_to_tp_pips / dist_to_sl_pips, 2)
        if (dist_to_tp_pips is not None and dist_to_sl_pips is not None and dist_to_sl_pips > 0)
        else 0.0
    )
    # Plan real de salidas escalonadas v3.0 (sin estrangulamiento oculto 0.65x)
    sep = dict((snap or {}).get("scaled_exit_plan") or {})
    case_id = str((snap or {}).get("case_id") or sep.get("case_id") or "")
    case_prof = CASE_PROFILES.get(case_id)
    scaled_enabled = bool(sep.get("enabled", False))
    partial_done = bool(pos.get("partial_done", False))
    tp1_r_plan = float(sep.get("tp1_r") or (case_prof["tp1_r"] if case_prof and scaled_enabled else 0.0))
    tp1_price_plan = float(sep.get("tp1_price") or 0.0)
    if scaled_enabled and tp1_price_plan <= 0.0 and tp1_r_plan > 0.0 and initial_risk_price > 0.0:
        tp1_price_plan = round(p_open + initial_risk_price * tp1_r_plan if side == "BUY" else p_open - initial_risk_price * tp1_r_plan, digits)
    raw_be_cfg = cfg.get("break_even_trigger_r")
    if scaled_enabled and tp1_r_plan > 0.0:
        be_trigger_r = tp1_r_plan
    elif case_prof is not None:
        be_trigger_r = float(case_prof["fallback_be_r"])
    else:
        be_trigger_r = float(raw_be_cfg) if raw_be_cfg is not None else 1.45

    be_lock_pips_base = float(sep.get("be_lock_pips") or (case_prof["be_lock_pips"] if case_prof else 0.6))
    tick_val_s = float(specs.get("trade_tick_value") or 0.0)
    tick_sz_s = float(specs.get("trade_tick_size") or specs.get("point") or 1e-5)
    usd_per_pip_live = ((tick_val_s / tick_sz_s) * pip_size * max(vol, 0.01)) if (tick_val_s > 0 and tick_sz_s > 0) else (max(vol, 0.01) * 10.0)

    be_trigger_price: Optional[float] = None
    be_lock_offset_pips: Optional[float] = None
    be_lock_sl_price: Optional[float] = None
    if be_trigger_r > 0 and be_trigger_r < 90.0 and initial_risk_price > 0 and initial_sl_pips and initial_sl_pips > 0:
        be_trigger_price = (
            round(p_open + (initial_risk_price * be_trigger_r), digits)
            if side == "BUY"
            else round(p_open - (initial_risk_price * be_trigger_r), digits)
        )
        be_lock_offset_pips = round((est_fee / max(usd_per_pip_live, 1e-9)) + be_lock_pips_base, 2)
        be_lock_sl_price = (
            round(p_open + be_lock_offset_pips * pip_size, digits)
            if side == "BUY"
            else round(p_open - be_lock_offset_pips * pip_size, digits)
        )

    sunk_risk_pct_of_sl = round(
        min(100.0, max(0.0, (-net_pnl / max(risk_at_sl_net, 0.01)) * 100.0)),
        1,
    ) if (p_sl > 0 and risk_at_sl_net > 0) else 0.0
    brownian_sl_touch_prob_pct = (
        round((dist_to_tp_pips / (dist_to_tp_pips + dist_to_sl_pips)) * 100.0, 1)
        if (dist_to_sl_pips is not None and dist_to_tp_pips is not None and dist_to_sl_pips > 0 and dist_to_tp_pips > 0)
        else None
    )

    risk_pct_account = round((max(0.0, risk_at_sl_net) / max(1.0, bal)) * 100.0, 2)
    risk_pct_equity = round((max(0.0, risk_at_sl_net) / max(1.0, eq)) * 100.0, 2)
    static_floor = start_bal * (1.0 - float(cfg.get("static_max_drawdown_pct", 8.0)) / 100.0)
    static_cushion_usd = round(max(0.0, min(bal, eq) - static_floor), 2)

    srv_now = eng.get_server_time() if hasattr(eng, "get_server_time") else datetime.now(timezone.utc).replace(tzinfo=None)
    day_state = Agent07_TraderRisk._sync_server_day_state(srv_now, bal, eq, persist=False)
    day_ref = float(day_state.get("day_reference_capital") or max(bal, eq, 1.0))
    official_daily_floor = max(static_floor, day_ref - start_bal * 0.04)
    official_daily_buf = round(max(0.0, min(bal, eq) - official_daily_floor), 2)
    open_pids_now = {int(p.get("ticket", 0)) for p in positions if int(p.get("ticket", 0)) > 0}
    hist_day = Agent07_TraderRisk._inspect_server_day_history(srv_now, sym_clean, risk_at_sl_net, open_pids=open_pids_now)
    daily_sl_count = int(hist_day.get("daily_sl_count", 0))
    daily_trades_count = int(hist_day.get("closed_trades_count", 0)) + len(positions)
    max_daily_sl_count = int(cfg.get("max_daily_losses", 3))
    max_daily_trades = int(cfg.get("max_trades_per_day", 6))
    realized_today_pnl_usd = round(float(hist_day.get("realized_today_pnl", 0.0)), 2)
    bot_dd_cap_pct = float(cfg.get("daily_loss_limit_pct", 2.0))
    floating_total_net = 0.0
    for op_fl in positions:
        try:
            floating_total_net += float(_estimate_net_and_margin(eng, op_fl)[0])
        except Exception:
            pass
    bot_daily_used_usd = max(
        0.0,
        day_ref - eq,
        max(0.0, -realized_today_pnl_usd) + max(0.0, -floating_total_net),
    )
    bot_preventive_daily_buf = round(max(0.0, (start_bal * (bot_dd_cap_pct / 100.0)) - bot_daily_used_usd), 2)

    # Exposición correlacionada de cartera (misma dirección USD sin BE+) con estado EN VIVO de cada posición
    try:
        this_usd_dir = eng.get_usd_currency_direction(raw_sym, side) if hasattr(eng, "get_usd_currency_direction") else "NEUTRAL"
    except Exception:
        this_usd_dir = "NEUTRAL"
    same_usd_tickets: List[str] = []
    same_usd_details: List[Dict[str, Any]] = []
    other_positions_details: List[Dict[str, Any]] = []
    combined_usd_risk_usd = 0.0
    for op in positions:
        op_ticket = int(op.get("ticket", 0))
        op_sym = str(op.get("symbol", ""))
        op_clean = clean_symbol(op_sym)
        op_side = str(op.get("side", "")).upper()
        op_curr = float(op.get("price_current", 0.0))
        op_sl = float(op.get("sl", 0.0))
        op_tp = float(op.get("tp", 0.0))
        op_r = round(float(op.get("r_multiple", 0.0)), 2)
        op_be = bool(op.get("is_at_break_even", False))
        try:
            op_specs = eng.get_symbol_specs(op_sym)
            op_pip = float(op_specs.get("pip_size", 0.0001))
        except Exception:
            op_pip = 0.01 if "JPY" in op_clean else 0.0001
        op_net, _op_fee, _op_m, op_risk_sl = _estimate_net_and_margin(eng, op)
        op_dist_sl = (
            round((((op_curr - op_sl) if op_side == "BUY" else (op_sl - op_curr)) / max(op_pip, 1e-9)), 1)
            if op_sl > 0
            else None
        )
        op_dist_tp = (
            round((((op_tp - op_curr) if op_side == "BUY" else (op_curr - op_tp)) / max(op_pip, 1e-9)), 1)
            if op_tp > 0
            else None
        )
        try:
            op_dir = eng.get_usd_currency_direction(op_sym, op_side) if hasattr(eng, "get_usd_currency_direction") else "NEUTRAL"
        except Exception:
            op_dir = "NEUTRAL"

        op_summary = {
            "ticket": op_ticket,
            "symbol": op_clean,
            "side": op_side,
            "usd_direction": op_dir,
            "is_at_break_even": op_be,
            "net_pnl_usd": op_net,
            "r_multiple": op_r,
            "risk_at_sl_usd": round(max(0.0, float(op_risk_sl or 0.0)), 2),
            "dist_to_sl_pips": op_dist_sl,
            "dist_to_tp_pips": op_dist_tp,
        }
        if op_ticket != int(ticket):
            other_positions_details.append(op_summary)

        if this_usd_dir != "NEUTRAL" and op_dir == this_usd_dir and not op_be:
            same_usd_tickets.append(
                f"#{op_ticket} {op_clean} ({op_side} · neto {_fmt_usd(op_net)}, {op_r:+.2f}R)"
            )
            same_usd_details.append(op_summary)
            combined_usd_risk_usd += max(0.0, float(op_risk_sl or 0.0))
    combined_usd_risk_usd = round(combined_usd_risk_usd, 2)
    combined_usd_risk_pct = round((combined_usd_risk_usd / max(1.0, bal)) * 100.0, 2)
    portfolio_usd_exposure = {
        "this_usd_direction": this_usd_dir,
        "unprotected_same_usd_count": len(same_usd_tickets),
        "unprotected_same_usd_tickets": same_usd_tickets,
        "unprotected_same_usd_live_details": same_usd_details,
        "other_open_positions_live": other_positions_details,
        "combined_usd_risk_usd": combined_usd_risk_usd,
        "combined_usd_risk_pct": combined_usd_risk_pct,
        "correlation_warning": (
            f"⚠️ Doble exposición simultánea sin BE+ en {this_usd_dir}: {len(same_usd_tickets)} posiciones "
            f"({', '.join(same_usd_tickets)}) arriesgando en conjunto {combined_usd_risk_pct}% (${combined_usd_risk_usd:.2f})."
            if len(same_usd_tickets) >= 2
            else ""
        ),
        "macro_correlation_warning": "",
    }

    # Datos MTF completos y convergidos en vivo (M5=650, M15=400, H1=500, H4=120, D1=30)
    mtf_data = eng.get_mtf_data(raw_sym)
    df_m5 = eng.get_ohlcv(raw_sym, "M5", 650)
    df_m15 = eng.get_ohlcv(raw_sym, "M15", 400)
    if df_m15 is None or len(df_m15) < 30:
        df_m15 = mtf_data.get("M15")
    df_h1 = eng.get_ohlcv(raw_sym, "H1", 500)
    if df_h1 is None or len(df_h1) < 30:
        df_h1 = mtf_data.get("H1")
    df_h4 = eng.get_ohlcv(raw_sym, "H4", 120)
    if df_h4 is None or len(df_h4) < 20:
        df_h4 = mtf_data.get("H4")
    df_d1 = eng.get_ohlcv(raw_sym, "D1", 30)

    ind = compute_m5_vwap_and_ema300(df_m5, df_m15)
    mtf_full = compute_full_mtf_indicators(
        df_m5=df_m5,
        df_m15=df_m15,
        df_h1=df_h1,
        df_d1=df_d1,
        pip_size=pip_size,
        digits=digits,
    )
    pat_m5 = analyze_candle_patterns(df_m5, atr_ref=float(mtf_full.get("atr_m5") or 0.0), n_summary=10, digits=digits, pip_size=pip_size)
    pat_m15 = analyze_candle_patterns(df_m15, atr_ref=float(mtf_full.get("atr_m15") or 0.0), n_summary=8, digits=digits, pip_size=pip_size)
    pat_h1 = analyze_candle_patterns(df_h1, atr_ref=0.0, n_summary=6, digits=digits, pip_size=pip_size)
    pat_d1 = analyze_candle_patterns(df_d1, atr_ref=0.0, n_summary=3, digits=digits, pip_size=pip_size)

    # Regimen de mercado M5
    regime_info: Dict[str, Any] = {}
    try:
        from economic_calendar import get_regime_detector
        regime_info = get_regime_detector().detect(df_m5, symbol=sym_clean)
    except Exception:
        pass

    # M15 / H1 / H4 / D1 tendencia estructural
    tf_trends: Dict[str, Any] = {}
    for tf_name, tf_df in (("M15", df_m15), ("H1", df_h1), ("H4", df_h4), ("D1", df_d1)):
        min_bars = 12 if tf_name == "D1" else 25
        if tf_df is not None and len(tf_df) >= min_bars:
            c_s = tf_df["close"].astype(float)
            fast_n = 10 if tf_name == "D1" else 20
            slow_n = 20 if tf_name == "D1" else min(50, len(c_s))
            e_fast = float(c_s.ewm(span=min(fast_n, len(c_s)), adjust=False).mean().iloc[-1])
            e_slow = float(c_s.ewm(span=min(slow_n, len(c_s)), adjust=False).mean().iloc[-1])
            last_c = float(c_s.iloc[-1])
            tf_trends[tf_name] = {
                "close": round(last_c, digits),
                "ema_fast": round(e_fast, digits),
                "ema_slow": round(e_slow, digits),
                "bias": "BULLISH" if (last_c > e_fast and e_fast > e_slow) else ("BEARISH" if (last_c < e_fast and e_fast < e_slow) else "MIXED/RANGE"),
            }

    # Niveles estructurales recientes M15 y H1 (swing highs/lows)
    levels: Dict[str, Any] = {}
    try:
        if df_m15 is not None and len(df_m15) >= 24:
            levels["m15_high_6h"] = round(float(df_m15["high"].tail(24).max()), digits)
            levels["m15_low_6h"] = round(float(df_m15["low"].tail(24).min()), digits)
        if df_h1 is not None and len(df_h1) >= 48:
            levels["h1_high_48h"] = round(float(df_h1["high"].tail(48).max()), digits)
            levels["h1_low_48h"] = round(float(df_h1["low"].tail(48).min()), digits)
    except Exception:
        pass

    # DXY sintético (sin argumentos)
    dxy_info: Dict[str, Any] = {}
    try:
        dxy_info = eng.compute_synthetic_dxy() or {}
    except Exception:
        pass

    # Macro: Calendario ForexFactory + Noticias Yahoo RSS
    calendar_info: Dict[str, Any] = {}
    try:
        from economic_calendar import get_economic_calendar
        cal_obj = get_economic_calendar()
        cal_res = cal_obj.check_now(symbol=sym_clean)
        next_24h: List[Dict[str, Any]] = []
        if not cal_res.get("upcoming_events"):
            try:
                allowed_ccys = cal_obj.extract_symbol_currencies(sym_clean)
                for ev in (getattr(cal_obj, "_cached_events", None) or []):
                    imp = str(ev.get("impact", "")).lower()
                    ccy = str(ev.get("country") or ev.get("currency") or "").upper()
                    if imp not in ("high", "medium") or ccy not in allowed_ccys:
                        continue
                    mins = cal_obj._parse_event_minutes(ev)
                    if mins is not None and 0 <= mins <= 2160:
                        next_24h.append({
                            "currency": ccy,
                            "event": ev.get("title") or ev.get("event") or "Evento Macro",
                            "impact": ev.get("impact", ""),
                            "hours_to_event": round(mins / 60.0, 1),
                            "forecast": ev.get("forecast") or "",
                            "previous": ev.get("previous") or "",
                        })
                next_24h = sorted(next_24h, key=lambda x: x["hours_to_event"])[:4]
            except Exception:
                pass
        calendar_info = {
            "block_new_entries": bool(cal_res.get("block_new_entries", False)),
            "block_reason": str(cal_res.get("block_reason", "")),
            "upcoming_high_impact_6h": [
                {
                    "currency": e.get("currency"),
                    "event": e.get("event"),
                    "impact": e.get("impact"),
                    "minutes_to_event": round(float(e.get("minutes_to_event", 0.0)), 0),
                    "forecast": e.get("forecast", ""),
                    "previous": e.get("previous", ""),
                }
                for e in (cal_res.get("upcoming_events") or [])[:5]
            ],
            "next_36h_high_or_medium_events": next_24h,
            "source": cal_res.get("source", ""),
        }
    except Exception:
        pass

    # Cruce crítico: Doble exposición USD sin BE+ combinada con noticia USD en las próximas 3 horas
    if len(same_usd_tickets) >= 2 and this_usd_dir != "NEUTRAL":
        soon_usd_events: List[str] = []
        for ev_hi in (calendar_info.get("upcoming_high_impact_6h") or []):
            if str(ev_hi.get("currency", "")).upper() == "USD" and float(ev_hi.get("minutes_to_event", 999)) <= 180:
                soon_usd_events.append(f"{ev_hi.get('event')} ({ev_hi.get('impact')}, en {float(ev_hi.get('minutes_to_event', 0))/60.0:.1f}h)")
        for ev_med in (calendar_info.get("next_36h_high_or_medium_events") or []):
            if str(ev_med.get("currency", "")).upper() == "USD" and float(ev_med.get("hours_to_event", 99)) <= 3.0:
                soon_usd_events.append(f"{ev_med.get('event')} ({ev_med.get('impact')}, en {float(ev_med.get('hours_to_event', 0)):.1f}h)")
        if soon_usd_events:
            portfolio_usd_exposure["macro_correlation_warning"] = (
                f"🚨 RIESGO MACRO CORRELACIONADO: tienes {len(same_usd_tickets)} posiciones sin BE+ en {this_usd_dir} "
                f"({combined_usd_risk_pct}% / ${combined_usd_risk_usd:.2f} en riesgo conjunto) con dato USD próximo: "
                f"{'; '.join(soon_usd_events[:2])}. Un dato sorpresivo del dólar puede barrer ambas operaciones a la vez."
            )

    rss_headlines: List[str] = []
    try:
        news_res = Agent02_TraderNews().run([sym_clean], fetch_live_rss=True)
        for h in (news_res.get("headlines") or [])[:4]:
            title = str(h.get("title", "")).strip()
            pub = str(h.get("published", "")).strip()
            if title:
                rss_headlines.append(f"{title} ({pub[:16]})" if pub else title)
    except Exception:
        pass

    # Estadísticas históricas (LearningEngine + H1 misma hora servidor MT5 + ADR D1 + Liquidez + Trampa BE+)
    now_utc = datetime.now(timezone.utc)
    now_vnz = now_utc - timedelta(hours=4)
    hourly_stats = _compute_hourly_historical_stats(df_h1, side, pip_size, srv_now.hour)
    liquidity_levels = _compute_institutional_liquidity_levels(
        df_h1=df_h1,
        srv_now=srv_now,
        current_price=p_curr,
        sl=p_sl,
        tp=p_tp,
        side=side,
        pip_size=pip_size,
        digits=digits,
        entry_price=p_open,
        be_trigger_price=be_trigger_price if (not sl_at_be_or_better) else None,
        be_trigger_r=be_trigger_r if (not sl_at_be_or_better) else None,
    )
    daily_adr_and_d1 = _compute_daily_adr_and_d1_context(
        df_d1=df_d1,
        today_high=liquidity_levels.get("today_high"),
        today_low=liquidity_levels.get("today_low"),
        current_price=p_curr,
        tp=p_tp,
        side=side,
        pip_size=pip_size,
        digits=digits,
    )

    try:
        reconcile_closed_snapshots(eng)
    except Exception:
        pass
    ai_outcomes_summary = _get_audited_outcomes_summary(sym_clean)

    def _classify_sample_size(n_val: int) -> str:
        if n_val <= 0:
            return "SIN_HISTORIAL (N=0)"
        if n_val < 10:
            return f"INSUFICIENTE (N={n_val}: ruido estadístico, NO concluir ventaja probada)"
        if n_val < 30:
            return f"PRELIMINAR (N={n_val}: orientativo pero aún con alta varianza)"
        return f"ROBUSTA (N={n_val})"

    learn_stats: Dict[str, Any] = {}
    try:
        st = get_learning_engine().get_stats()
        ov = st.get("overall", {})
        sym_st = (st.get("by_symbol") or {}).get(sym_clean, {})
        ov_n = int(ov.get("trades", 0) or 0)
        sym_n = int(sym_st.get("trades", 0) or 0) if isinstance(sym_st, dict) else 0
        learn_stats = {
            "overall_trades": ov_n,
            "overall_sample_reliability": _classify_sample_size(ov_n),
            "overall_win_rate_pct": ov.get("win_rate_pct", 0.0),
            "overall_avg_r": ov.get("avg_r", 0.0),
            "symbol_stats": sym_st,
            "symbol_sample_reliability": _classify_sample_size(sym_n),
            "current_streak": st.get("current_streak", 0),
            "ai_audited_outcomes_history": ai_outcomes_summary,
        }
    except Exception:
        learn_stats = {"ai_audited_outcomes_history": ai_outcomes_summary}

    sl_vs_ema300_warning = ""
    ema_300_now = float(ind.get("ema_300") or 0.0)
    if p_sl > 0 and ema_300_now > 0 and pip_size > 0:
        if side == "BUY" and 0.0 <= (p_sl - ema_300_now) <= (pip_size * 2.5):
            sl_vs_ema300_warning = (
                f"⚠️ SL ({_fmt_price(p_sl, digits)}) quedó a {round((p_sl - ema_300_now) / pip_size, 1)}p por delante de EMA 300 M5 "
                f"({_fmt_price(ema_300_now, digits)}) sin escudo detrás."
            )
        elif side == "SELL" and 0.0 <= (ema_300_now - p_sl) <= (pip_size * 2.5):
            sl_vs_ema300_warning = (
                f"⚠️ SL ({_fmt_price(p_sl, digits)}) quedó a {round((ema_300_now - p_sl) / pip_size, 1)}p por delante de EMA 300 M5 "
                f"({_fmt_price(ema_300_now, digits)}) sin escudo detrás."
            )

    # Reglas v3.0 del bot para gestión activa escalonada, Time-Decay, estancamiento y próximo cambio de liquidez
    setup_upper = str((snap or {}).get("setup", "")).upper()
    time_decay_min_cfg = float(sep.get("time_decay_min") or (case_prof["time_decay_min"] if case_prof else (120.0 if ("RANGE" in setup_upper or "WICK" in setup_upper) else 240.0)))
    time_decay_r_cfg = float(sep.get("time_decay_min_r") or (case_prof["time_decay_min_r"] if case_prof else 0.75))
    stagnation_min_cfg = float(sep.get("stagnation_min") or (case_prof["stagnation_min"] if case_prof else (180.0 if ("RANGE" in setup_upper or "WICK" in setup_upper) else 300.0)))
    runner_trail_start_r = float(sep.get("runner_trail_start_r") or (case_prof["runner_trail_start_r"] if case_prof else 1.80))
    max_hold_min = int(round(stagnation_min_cfg))
    time_stop_rem_min = round(max(0.0, max_hold_min - mins_open), 1)
    time_stop_pct = round(min(999.0, (mins_open / max(max_hold_min, 1)) * 100.0), 1)
    adx_now_val = float(regime_info.get("adx") or 25.0)
    reg_now_val = str(regime_info.get("regime") or "")
    thesis_decay_warning = ""
    if mins_open >= 90.0 and p_r < 0.5 and (reg_now_val in ("RANGING_TIGHT", "RANGING_NORMAL") or adx_now_val < 20.0):
        thesis_decay_warning = (
            f"⏳ Desgaste de tesis por tiempo: {round(mins_open, 0):.0f}/{max_hold_min} min abierta "
            f"({time_stop_pct:.0f}% del Time-Stop) en régimen {reg_now_val or 'lateral'} (ADX={adx_now_val:.1f}) sin alcanzar BE+."
        )

    next_session_info: Dict[str, Any] = {}
    try:
        from economic_calendar import get_dst_session_profile
        dst_p = get_dst_session_profile(now_utc)
        cur_vnz_dec = now_vnz.hour + now_vnz.minute / 60.0
        candidates: List[Tuple[float, str]] = []
        for h_i, m_i, _hf, _mf, lbl, _s in dst_p.get("windows_vnz", []):
            start_dec = h_i + m_i / 60.0
            diff_h = (start_dec - cur_vnz_dec) if start_dec > cur_vnz_dec else (24.0 - cur_vnz_dec + start_dec)
            candidates.append((diff_h, f"{lbl} ({h_i:02d}:{m_i:02d} VNZ)"))
        roll_diff = (17.0 - cur_vnz_dec) if 17.0 > cur_vnz_dec else (24.0 - cur_vnz_dec + 17.0)
        candidates.append((roll_diff, "Rollover Bancario (17:00 VNZ)"))
        candidates.sort(key=lambda x: x[0])
        if candidates:
            hrs_n, lbl_n = candidates[0]
            mins_n = int(round(hrs_n * 60.0))
            next_session_info = {
                "next_liquidity_shift": lbl_n,
                "minutes_until_shift": mins_n,
                "hours_until_shift": round(hrs_n, 1),
            }
    except Exception:
        pass

    # Candidatos estructurales reales para invalidación anticipada (NUNCA ruido M5 a 2-3 pips de la entrada)
    early_invalidation_candidates: List[Dict[str, Any]] = []
    if p_sl > 0 and pip_size > 0 and (not sl_at_be_or_better) and mins_open >= 15.0:
        min_save_dist = pip_size * 3.0
        min_against_entry_pips = max(5.0, (initial_sl_pips or 12.0) * 0.40)
        min_against_entry_dist = pip_size * min_against_entry_pips
        raw_cands: List[Tuple[str, float]] = [
            ("EMA 300 M5", float(ind.get("ema_300") or 0.0)),
            ("EMA 50 M15", float(ind.get("ema_50_m15") or 0.0)),
        ]
        # También incluir máximo/mínimo estructural M15 de las últimas 6 velas
        if df_m15 is not None and len(df_m15) >= 6:
            if side == "SELL":
                raw_cands.append(("Techo estructural M15 (6 velas)", float(df_m15["high"].tail(6).max())))
            else:
                raw_cands.append(("Piso estructural M15 (6 velas)", float(df_m15["low"].tail(6).min())))

        seen_px: set = set()
        for c_lbl, c_px in raw_cands:
            if c_px <= 0:
                continue
            c_round = round(c_px, digits)
            if c_round in seen_px:
                continue
            seen_px.add(c_round)
            if side == "SELL" and p_curr < c_round <= (p_sl - min_save_dist) and (c_round - p_open) >= min_against_entry_dist:
                early_invalidation_candidates.append({
                    "label": c_lbl,
                    "price": c_round,
                    "savings_pips_before_sl": round((p_sl - c_round) / pip_size, 1),
                })
            elif side == "BUY" and (p_sl + min_save_dist) <= c_round < p_curr and (p_open - c_round) >= min_against_entry_dist:
                early_invalidation_candidates.append({
                    "label": c_lbl,
                    "price": c_round,
                    "savings_pips_before_sl": round((c_round - p_sl) / pip_size, 1),
                })

        if side == "SELL":
            early_invalidation_candidates.sort(key=lambda x: x["price"])
        else:
            early_invalidation_candidates.sort(key=lambda x: x["price"], reverse=True)

    early_invalidation_status = (
        f"Niveles estructurales M15 válidos antes del SL (>= 3.0p de ahorro y >= 40% del SL contra entrada): {len(early_invalidation_candidates)}"
        if early_invalidation_candidates
        else f"SIN nivel estructural anticipado válido; mantener disciplina bajo SL duro ({_fmt_price(p_sl, digits)}), BE+ y TP."
    )

    be_rules = {
        "strategy_version": STRATEGY_VERSION,
        "case_id": case_id or "LEGACY",
        "scaled_exit_enabled": scaled_enabled,
        "partial_done": partial_done,
        "tp1_r": tp1_r_plan,
        "tp1_price": tp1_price_plan,
        "partial_close_pct": float(sep.get("partial_close_pct") or 0.0),
        "runner_trail_start_r": runner_trail_start_r,
        "break_even_trigger_r": be_trigger_r,
        "be_trigger_price": be_trigger_price,
        "be_lock_offset_pips": be_lock_offset_pips,
        "be_lock_sl_price": be_lock_sl_price,
        "mt5_be_triggers_summary": (
            (
                f"Salidas Escalonadas v3.0 ({case_id or 'ESTÁNDAR'}): "
                f"(1) Al tocar TP1 (+{tp1_r_plan:.2f}R = {_fmt_price(tp1_price_plan, digits)}) cierra 50% en MT5 y mueve el 50% runner a BE puro ({_fmt_price(be_lock_sl_price or 0.0, digits)}, comisiones + {be_lock_pips_base}p); "
                f"(2) Si el runner supera +{runner_trail_start_r:.2f}R activa trailing estructural M15 (50% avance o swing de 2 velas M15) y bloquea +1.20R ante pinbar contrario M15 >=50% en banda opuesta; "
                f"(3) Time-Decay tras {time_decay_min_cfg:.0f}m con >=+{time_decay_r_cfg:.2f}R pasa a BE puro; "
                f"(4) Estancamiento extremo tras {stagnation_min_cfg:.0f}m en rango muerto (ADX<16 y ±0.25R) recorta SL a -0.50R; "
                f"(5) Emergencia macro (<20m) protege en BE si >=+0.50R."
            )
            if scaled_enabled
            else (
                f"Salida Única v3.0 ({case_id or 'ESTÁNDAR'}): "
                f"(1) BE puro ({_fmt_price(be_lock_sl_price or 0.0, digits)}) al alcanzar +{be_trigger_r:.2f}R ({_fmt_price(be_trigger_price or 0.0, digits)}); "
                f"(2) Time-Decay tras {time_decay_min_cfg:.0f}m con >=+{time_decay_r_cfg:.2f}R; "
                f"(3) Estancamiento extremo tras {stagnation_min_cfg:.0f}m en rango muerto (ADX<16) recorta SL a -0.50R; "
                f"(4) Emergencia macro (<20m) protege en BE si >=+0.50R."
            )
        ),
        "partial_tp_or_be_active": bool(cfg.get("enable_scaled_exits", True)),
        "minutes_open": round(mins_open, 1),
        "max_hold_minutes": max_hold_min,
        "time_decay_minutes": time_decay_min_cfg,
        "time_stop_remaining_min": time_stop_rem_min,
        "time_stop_progress_pct": time_stop_pct,
        "thesis_decay_warning": thesis_decay_warning,
        "next_session_shift": next_session_info,
        "early_invalidation_candidates": early_invalidation_candidates,
        "early_invalidation_status": early_invalidation_status,
        "pre_rollover_hour_vnz": f"{cfg.get('flat_by', '15:55')} VNZ (Lun-Jue)",
        "friday_cutoff_vnz": f"{cfg.get('friday_cutoff_vnz', '15:00')} VNZ (Viernes)",
    }

    strategy_thesis_audit = _evaluate_live_strategy_thesis(
        snap=snap,
        side=side,
        p_open=p_open,
        p_curr=p_curr,
        p_sl=p_sl,
        p_tp=p_tp,
        ind=ind,
        regime_info=regime_info,
        digits=digits,
        mins_open=mins_open,
        max_hold_min=max_hold_min,
    )
    instrument_profile = _get_instrument_profile(sym_clean)

    return {
        "is_open": True,
        "ticket": int(ticket),
        "raw_symbol": raw_sym,
        "clean_symbol": sym_clean,
        "instrument_profile": instrument_profile,
        "side": side,
        "volume": vol,
        "digits": digits,
        "pip_size": pip_size,
        "spread_pips": spread_pips,
        "strategy_thesis_audit": strategy_thesis_audit,
        "time_now_utc": now_utc.strftime("%Y-%m-%d %H:%M UTC"),
        "time_now_vnz": now_vnz.strftime("%Y-%m-%d %I:%M %p VNZ"),
        "mt5_server_time": srv_now.strftime("%Y-%m-%d %H:%M Srv"),
        "server_timezone_note": "Todas las velas (`t_srv`) están en hora del servidor MT5 (`Srv`), no en UTC ni VNZ.",
        "open_positions_count": len(positions),
        "other_open_tickets": [
            f"#{p.get('ticket')} {clean_symbol(str(p.get('symbol', '')))} ({p.get('side')})"
            for p in positions
            if int(p.get("ticket", 0)) != int(ticket)
        ],
        "position_metrics": {
            "entry_price": p_open,
            "current_price": p_curr,
            "sl": p_sl,
            "tp": p_tp,
            "slippage_pips_at_fill": float((snap or {}).get("slippage_pips") or 0.0),
            "execution_latency_ms": float((snap or {}).get("latency_ms") or 0.0),
            "sl_at_be_or_better": sl_at_be_or_better,
            "entry_move_pips": entry_move_pips,
            "dist_to_sl_pips": dist_to_sl_pips,
            "dist_to_tp_pips": dist_to_tp_pips,
            "initial_sl_pips": initial_sl_pips,
            "initial_tp_pips": initial_tp_pips,
            "initial_rr": initial_rr,
            "geometric_tp_to_sl_ratio": geometric_tp_to_sl_ratio,
            "be_trigger_r": be_trigger_r,
            "be_trigger_price": be_trigger_price,
            "be_lock_offset_pips": be_lock_offset_pips,
            "be_lock_sl_price": be_lock_sl_price,
            "sunk_risk_pct_of_sl": sunk_risk_pct_of_sl,
            "random_walk_no_drift_sl_touch_pct": brownian_sl_touch_prob_pct,
            "sl_vs_ema300_warning": sl_vs_ema300_warning,
            "r_multiple": round(p_r, 2),
            "minutes_open": round(mins_open, 1),
            "gross_pnl_usd": round(float(pos.get("profit", 0.0)), 2),
            "commission_usd": est_fee,
            "net_pnl_usd": net_pnl,
            "margin_used_usd": pos_margin,
            "max_loss_at_sl_incl_fee_usd": risk_at_sl_net,
            "risk_pct_of_balance": risk_pct_account,
            "risk_pct_of_equity": risk_pct_equity,
        },
        "account_prop_firm": {
            "badge": "FT-15K" if 13500 <= start_bal <= 16500 else f"BAL-${int(start_bal)}",
            "balance_usd": round(bal, 2),
            "equity_usd": round(eq, 2),
            "bot_preventive_daily_cap_pct": bot_dd_cap_pct,
            "bot_preventive_daily_buffer_2pct_usd": bot_preventive_daily_buf,
            "official_daily_buffer_4pct_usd": official_daily_buf,
            "static_floor_8pct_usd": round(static_floor, 2),
            "static_cushion_usd": static_cushion_usd,
            "daily_sl_count": daily_sl_count,
            "max_daily_sl_count": max_daily_sl_count,
            "daily_trades_count": daily_trades_count,
            "max_daily_trades": max_daily_trades,
            "realized_today_pnl_usd": realized_today_pnl_usd,
        },
        "portfolio_usd_exposure": portfolio_usd_exposure,
        "daily_adr_and_d1": daily_adr_and_d1,
        "liquidity_levels_pdh_pdl_sessions": liquidity_levels,
        "indicators_m5_m15": {
            "vwap_m5": round(float(ind.get("vwap", 0.0)), digits),
            "price_vs_vwap": ind.get("price_vs_vwap"),
            "ema_50_m5": round(float(ind.get("ema_50_m5", 0.0)), digits),
            "ema_200_m5": round(float(ind.get("ema_200_m5", 0.0)), digits),
            "ema_300_m5": round(float(ind.get("ema_300", 0.0)), digits),
            "price_vs_ema300": ind.get("price_vs_ema300"),
            "bb_upper_m5": round(float(ind.get("bb_upper", 0.0)), digits),
            "bb_mid_m5": round(float(ind.get("bb_mid", 0.0)), digits),
            "bb_lower_m5": round(float(ind.get("bb_lower", 0.0)), digits),
            "bb_percent_b_m5": ind.get("bb_percent_b"),
            "rsi_14_m5": round(float(ind.get("rsi_14_m5", 50.0)), 1),
            "rsi_14_m15": round(float(ind.get("rsi_14_m15", 50.0)), 1),
            "ema_50_200_m15_bias": ind.get("ema_50_200_bias"),
            "bb_percent_b_m15": ind.get("bb_percent_b_m15"),
            "atr_m5_pips": mtf_full.get("atr_m5_pips"),
            "atr_m15_pips": mtf_full.get("atr_m15_pips"),
            "adx_m15": mtf_full.get("adx_m15"),
            "pdi_m15": mtf_full.get("pdi_m15"),
            "ndi_m15": mtf_full.get("ndi_m15"),
            "zscore_20_m5": mtf_full.get("zscore_20_m5"),
            "zscore_50_m5": mtf_full.get("zscore_50_m5"),
            "macd_m5_hist": mtf_full.get("macd_m5_hist"),
            "macd_m15_hist": mtf_full.get("macd_m15_hist"),
            "h1_ema_20": mtf_full.get("h1_ema_20"),
            "h1_ema_50": mtf_full.get("h1_ema_50"),
            "h1_ema_200": mtf_full.get("h1_ema_200"),
            "h1_rsi_14": mtf_full.get("h1_rsi_14"),
            "h1_adx_14": mtf_full.get("h1_adx_14"),
            "h1_bias_full": mtf_full.get("h1_bias"),
            "has_upper_wick_rejection": bool(ind.get("has_upper_wick_rejection")),
            "has_lower_wick_rejection": bool(ind.get("has_lower_wick_rejection")),
            "candle_patterns_m5": pat_m5.get("patterns_detected", []),
            "candle_patterns_m15": pat_m15.get("patterns_detected", []),
            "candle_patterns_h1": pat_h1.get("patterns_detected", []),
            "bull_rejection_score_m5": pat_m5.get("bull_rejection_score", 0.0),
            "bear_rejection_score_m5": pat_m5.get("bear_rejection_score", 0.0),
            "bull_rejection_score_m15": pat_m15.get("bull_rejection_score", 0.0),
            "bear_rejection_score_m15": pat_m15.get("bear_rejection_score", 0.0),
        },
        "regime_m5": {
            "regime": regime_info.get("regime", "UNKNOWN"),
            "regime_direction": regime_info.get("trend_direction", "NEUTRAL"),
            "regime_es": regime_info.get("regime_es", ""),
            "adx": regime_info.get("adx"),
            "atr_ratio": regime_info.get("atr_ratio"),
            "bb_width_pct": regime_info.get("bb_width_pct", regime_info.get("bb_width")),
        },
        "multi_timeframe_trends": tf_trends,
        "structural_levels": levels,
        "synthetic_dxy": {
            "dxy_value": dxy_info.get("dxy_value"),
            "dxy_ema20": dxy_info.get("dxy_ema20"),
            "dxy_ema50": dxy_info.get("dxy_ema50"),
            "usd_bias": dxy_info.get("usd_bias"),
            "dxy_24h_change_pct": dxy_info.get("dxy_24h_change_pct"),
            "components_usd_24h_pct": dxy_info.get("components_usd_24h_pct"),
        },
        "recent_candles_m5": pat_m5.get("candles") or _summarize_candles(df_m5, n=10, digits=digits, pip_size=pip_size),
        "recent_candles_m15": pat_m15.get("candles") or _summarize_candles(df_m15, n=8, digits=digits, pip_size=pip_size),
        "recent_candles_h1": pat_h1.get("candles") or _summarize_candles(df_h1, n=6, digits=digits, pip_size=pip_size),
        "recent_candles_d1": pat_d1.get("candles") or _summarize_candles(df_d1, n=3, digits=digits, pip_size=pip_size),
        "macro_calendar": calendar_info,
        "yahoo_rss_headlines": rss_headlines,
        "historical_h1_hour_study": hourly_stats,
        "journal_learning_stats": learn_stats,
        "bot_management_rules": be_rules,
        "entry_snapshot": snap,
    }


# =====================================================================
# PROMPTS PROFESIONALES Y LLAMADAS MULTI-MODELO (DEEPSEEK DEFAULT / OPENROUTER)
# =====================================================================

_SYSTEM_PROMPT_ANALYST = """Eres un Auditor Cuantitativo Senior, Abogado del Diablo y Trader Institucional especializado exactamente en el instrumento de la operación (`instrument_profile.specialist_role`), auditando para una cuenta de fondeo Prop Firm (For Traders Classic · Estrategia v3.0-Quant-Scaled, riesgo 0.50% FIJO, ejecución determinista 0 ms sin LLM pre-trade).

PROTOCOLO DE OBJETIVIDAD RADICAL (CERO COMPLACENCIA):
- **PROHIBIDO validar la operación o darme la razón por cortesía.** Nunca uses halagos vacíos ("excelente entrada", "gran trade", "muy bien ejecutada"). Busca activamente fallos de timing, contradicciones entre indicadores, riesgos de liquidez, sesgo MTF en contra y defectos en la geometría SL/TP.
- **CERO invención, CERO alucinación, CERO suposiciones.** Si un patrón de rechazo (Pinbar/Engulfing/Sweep) NO aparece en las velas cerradas o indicadores reales del JSON, di explícitamente que NO hubo vela de rechazo real. Jamás inventes precios, noticias, niveles ni cifras que no estén en el JSON, y jamás escribas nombres internos de claves JSON (`entry_snapshot`, `strategy_thesis_audit`, `daily_adr_and_d1`, etc.).
- Habla en **español natural, técnico y directo**, conectando TODOS los indicadores y velas reales entre sí: **velas cerradas M5/M15/H1/D1**, **RSI(14) M5/M15/H1**, **Bollinger M5/M15 (%B y ancho)**, **EMAs (20/50/200/300)**, **Session VWAP**, **MACD M5/M15**, **ATR_M15**, **ADX/+DI/-DI**, **Z-Score(20/50)**, **ADR(14)**, **liquidez PDH/PDL/Asia**, **curva TimeMachine 10,000x** y **salidas escalonadas (TP1 50% + BE puro -> Runner TP2)**.

REGLAS TÉCNICAS Y DE RIESGO INQUEBRANTABLES:
1. VERDAD ESTRATÉGICA DETERMINISTA:
   - Abre siempre declarando el **caso matemático exacto** y la estrategia ejecutada + su estado verificado por Python (**`VIGENTE`**, **`DEBILITADA`**, **`INVALIDADA`** o **`SIN SNAPSHOT`**) y el veredicto real del Risk Guard.
   - Si no hay snapshot (operación manual), dilo explícitamente y NO inventes estrategia.
2. AUDITORÍA INTEGRAL DE CONFLUENCIA Y FALLOS (CRUZAR TODO):
   - **Geometría exacta:** Precio de entrada/fill (y slippage), SL (en pips y en múltiplos de `ATR_M15`), TP1 (50% si escalonado) y TP2 final con R:R real y factor limitante del TP (muro PDH/PDL, ADR o grilla).
   - **Acción del Precio & Indicadores reales:** Verifica si las velas cerradas M5/M15 confirman o contradicen la entrada (mechas reales >= 30%, Pinbar, Engulfing, Sweep+Reclaim), cruza **RSI M5/M15/H1**, **Bollinger %B M5/M15**, **EMAs 50/200/300**, **Session VWAP**, **MACD**, **ADX** y **Z-Score(20)** (advierte si `|Z20| >= 1.8` implica entrada estirada/tardía).
   - **Estructura mayor (M15 / H1 / H4 / D1) y ADR(14):** Señala de frente si se opera contra H1/H4/D1, cuánto % del ADR(14) ya se consumió hoy y si TP1/TP2 caben en el rango diario restante sin exigir expansión extrema (>105% ADR).
   - **Liquidez Institucional y Escudo SL/TP/TP1:** Cita **TODAS** las alertas reales (SL pegado a `Asia Low/High`, `PDH/PDL` o `EMA 300`, TP/TP1 más allá de `PDH/PDL`, o cualquier **Trampa TP1/BE vs PDL/PDH/Asia**).
   - **Correlación + Macro:** Si existe doble exposición correlacionada en la misma dirección USD sin BE, indica el riesgo conjunto (% y $), el PnL/R real de la otra posición y crúzalo con noticias USD próximas (< 3h).
   - **Honestidad estadística:** Si `N < 10` en el Diario Bayesiano, dilo claramente (ruido de muestra pequeña). En TimeMachine 10,000x analiza `P(TP1)`, `P(TP2)`, `P(SL)` y `E[R]` (aclarando que evalúa dinámica histórica de volatilidad/bloque a esta hora, no certeza direccional).
3. GESTIÓN ESCALONADA v3.0, ANTI-PÁNICO Y COHERENCIA DE VEREDICTO:
   - Explica el plan mecánico exacto activo: toma parcial 50% en TP1 + BE puro (comisiones + 0.6p) + trailing estructural M15 del runner (o salida única si aplica), Time-Decay, recorte de riesgo en estancamiento muerto (`ADX<16`), emergencia macro (<20m), pre-rollover 15:55 VNZ y viernes 15:00 VNZ.
   - Usa EXCLUSIVAMENTE niveles presentes en candidatos estructurales válidos de invalidación anticipada cuando existan. Si no hay ninguno válido, indícalo claro: respetar el plan mecánico (SL duro / TP1 50% / BE puro / TP2) — PROHIBIDO inventar salidas en `VWAP M5` o `EMA 50 M5`.
   - **NUNCA** incites a cerrar manualmente en pequeño verde (`+0.05R` a `+0.50R`) ni por pánico en un pullback normal dentro del SL mecánico.
   - **COHERENCIA OBLIGATORIA:** Si el Plan define vigilar un nivel que aún NO se tocó, el Veredicto Final NO puede ser `CERRAR AHORA`; debe ser `MANTENER / VIGILAR NIVEL <precio>` o `MANTENER BAJO PLAN MECÁNICO`.
   - Si ya se consumió `>= 60%` del SL sin noticia High-Impact en `< 45 min`, PROHIBIDO recomendar `CERRAR AHORA` por pánico → `MANTENER BAJO SL DURO`.
   - Solo recomienda `CERRAR AHORA / REDUCIR RIESGO` cuando: (a) tesis **`INVALIDADA`** por Python + cierre M15 rompiendo estructura con `< 55%` del SL consumido, o (b) noticia High-Impact en `< 45 min` sin `BE` (o doble exposición sin BE chocando con noticia USD).
4. RELOJ, ARITMÉTICA Y FORMATO:
   - Reporta el cupo diario exacto (`SL hoy X/3` y `Trades hoy Y/6`), riesgo fijo `0.50%`, colchón preventivo bot (-2%) vs oficial For Traders (-4%) y suelo estático (-8%).
   - Etiqueta las horas de velas como **`Srv`** (hora servidor MT5) o **`VNZ`**, nunca `UTC`.
   - No escribas líneas de consumo de tokens/costo al final: el sistema adjunta esa telemetría automáticamente.
   - Responde EXCLUSIVAMENTE sobre el `#ticket` actual en español técnico y estructurado, sin cortarte antes del Veredicto Final.
"""


def _build_deterministic_fallback_analysis(
    ctx: Dict[str, Any],
    header_title: str,
    llm_error: Optional[str] = None,
) -> str:
    """Genera un resumen técnico objetivo sin LLM si el proveedor falla o no tiene API Key."""
    pm = ctx.get("position_metrics") or {}
    ind = ctx.get("indicators_m5_m15") or {}
    reg = ctx.get("regime_m5") or {}
    acc = ctx.get("account_prop_firm") or {}
    cal = ctx.get("macro_calendar") or {}
    audit = ctx.get("strategy_thesis_audit") or {}
    dig = int(ctx.get("digits", 5))

    ev_list = cal.get("upcoming_high_impact_6h") or cal.get("upcoming_events") or []
    ev_txt = (
        f"{ev_list[0].get('currency')} {ev_list[0].get('event')} en {float(ev_list[0].get('minutes_to_event') or 0.0):.0f}m"
        if ev_list
        else "Sin eventos de alto impacto inminentes"
    )
    be_status = "SL ya en Break-Even+" if pm.get("sl_at_be_or_better") else (f"A {pm.get('dist_to_sl_pips')} pips del SL" if pm.get("dist_to_sl_pips") is not None else "Sin SL")
    tp_dist_txt = f"a {pm.get('dist_to_tp_pips')} pips" if pm.get("dist_to_tp_pips") is not None else "Sin TP"
    err_note = f" — Motivo: {str(llm_error).strip()[:160]}" if llm_error else ""
    audit_line = str(audit.get("verdict_summary") or "Estrategia: sin snapshot registrado.")
    raw = (
        f"**{header_title}**\n"
        f"_(Modo técnico local sin LLM disponible{err_note})_\n\n"
        f"**0. Estrategia y Vigencia Real:**\n"
        f"• {audit_line}\n\n"
        f"**1. Estado y Riesgo Real:**\n"
        f"• Entrada `{_fmt_price(pm.get('entry_price', 0), dig)}` -> Actual `{_fmt_price(pm.get('current_price', 0), dig)}` ({float(pm.get('entry_move_pips') or 0.0):+.1f} pips)\n"
        f"• SL `{_fmt_price(pm.get('sl', 0), dig)}` ({be_status}) | TP `{_fmt_price(pm.get('tp', 0), dig)}` ({tp_dist_txt})\n"
        f"• Riesgo en SL: `{pm.get('risk_pct_of_balance')}%` (`${float(pm.get('max_loss_at_sl_incl_fee_usd') or 0.0):.2f}`) | Neto actual: `{_fmt_usd(pm.get('net_pnl_usd') or 0.0)}` ({float(pm.get('r_multiple') or 0.0):+.2f}R)\n"
        f"• Colchón preventivo bot (-2%): `${float(acc.get('bot_preventive_daily_buffer_2pct_usd') or 0.0):,.2f}` | Oficial (-4%): `${float(acc.get('official_daily_buffer_4pct_usd') or 0.0):,.2f}` | Colchón -8%: `${float(acc.get('static_cushion_usd') or 0.0):,.2f}`\n\n"
        f"**2. Acción del Precio e Indicadores:**\n"
        f"• Régimen M5: `{reg.get('regime_es')}` (ADX `{reg.get('adx')}`, ATR `{reg.get('atr_ratio')}x`)\n"
        f"• VWAP M5: `{ind.get('vwap_m5')}` ({ind.get('price_vs_vwap')}) | EMA300: `{ind.get('ema_300_m5')}` ({ind.get('price_vs_ema300')})\n"
        f"• RSI M5/M15: `{ind.get('rsi_14_m5')}` / `{ind.get('rsi_14_m15')}` | Bias M15: `{ind.get('ema_50_200_m15_bias')}`\n"
        f"• Macro: {ev_txt}"
    )
    return to_safe_telegram_html(raw)


def build_context_data_card_html(ctx: Dict[str, Any]) -> str:
    """
    Construye el Mensaje 2 (Ficha Técnica de Datos Recibidos por la IA) bien espaciado y con iconos
    para que el trader pueda auditar el contexto numérico exacto sin saturar el análisis principal.
    """
    ticket = int(ctx.get("ticket") or 0)
    sym = str(ctx.get("clean_symbol") or ctx.get("symbol") or "")
    side = str(ctx.get("side") or "")
    dig = int(ctx.get("digits") or 5)
    pm = ctx.get("position_metrics") or {}
    ind = ctx.get("technical_indicators") or {}
    mtf = ctx.get("mtf_structure") or {}
    liq = ctx.get("liquidity_levels") or {}
    pf = ctx.get("prop_firm_status") or {}
    macro = ctx.get("macro_context") or {}
    dxy = ctx.get("dxy_context") or {}

    lines: List[str] = [
        f"🧾 <b>DATOS DE CONTEXTO RECIBIDOS · #{ticket} {html.escape(sym)} ({html.escape(side)})</b>",
        "━━━━━━━━━━━━━━",
        "",
        "📊 <b>Posición y Riesgo</b>",
        f"• Volumen: <code>{float(ctx.get('volume') or 0.0):.2f} lotes</code> | Abierta: <code>{pm.get('minutes_open', 0)} min</code>",
        f"• Entrada: <code>{_fmt_price(pm.get('entry_price', 0), dig)}</code> | Actual: <code>{_fmt_price(pm.get('current_price', 0), dig)}</code>",
        f"• SL: <code>{_fmt_price(pm.get('sl', 0), dig)}</code> (<code>{pm.get('dist_to_sl_pips', 'N/D')}p</code>) | TP: <code>{_fmt_price(pm.get('tp', 0), dig)}</code> (<code>{pm.get('dist_to_tp_pips', 'N/D')}p</code>)",
        f"• Riesgo SL: <code>{pm.get('risk_pct_of_balance', 'N/D')}%</code> (<code>${pm.get('risk_usd', 'N/D')}</code>) | Flotante: <code>{_fmt_usd(pm.get('net_pnl_usd', 0.0))} ({float(pm.get('r_multiple') or 0.0):+.2f}R)</code>",
        "",
        "📈 <b>Indicadores M5 / M15 / H1</b>",
        f"• VWAP M5: <code>{_fmt_price(ind.get('vwap', 0), dig)}</code> | EMA300 M5: <code>{_fmt_price(ind.get('ema_300', 0), dig)}</code>",
        f"• EMA50/200 M5: <code>{_fmt_price(ind.get('ema_50', 0), dig)}</code> / <code>{_fmt_price(ind.get('ema_200', 0), dig)}</code>",
        f"• ADX M5: <code>{ind.get('adx_14', 'N/D')}</code> | RSI M5/M15/H1: <code>{ind.get('rsi_14', 'N/D')}</code> / <code>{ind.get('rsi_14_m15', 'N/D')}</code> / <code>{ind.get('rsi_14_h1', 'N/D')}</code>",
        f"• BB %B M5: <code>{ind.get('bb_pct_b', 'N/D')}</code> | Z-Score20: <code>{ind.get('zscore_20', 'N/D')}</code>",
        "",
        "🗺️ <b>Estructura Mayor, ADR y Liquidez</b>",
        f"• MTF: M15=<code>{html.escape(str(mtf.get('m15_trend', 'N/D')))}</code> | H1=<code>{html.escape(str(mtf.get('h1_trend', 'N/D')))}</code> | H4=<code>{html.escape(str(mtf.get('h4_trend', 'N/D')))}</code> | D1=<code>{html.escape(str(mtf.get('d1_trend', 'N/D')))}</code>",
        f"• ADR(14) consumido: <code>{liq.get('adr_consumed_pct', 'N/D')}%</code> | PDH/PDL: <code>{_fmt_price(liq.get('pdh', 0), dig)}</code> / <code>{_fmt_price(liq.get('pdl', 0), dig)}</code>",
        f"• Asia High/Low: <code>{_fmt_price(liq.get('asia_session_high', 0), dig)}</code> / <code>{_fmt_price(liq.get('asia_session_low', 0), dig)}</code>",
        "",
        "🏦 <b>Prop Firm y Macro</b>",
        f"• Cupo hoy: Trades <code>{pf.get('trades_today', 'N/D')}/{pf.get('max_trades_per_day', 6)}</code> | SLs <code>{pf.get('daily_sl_count', 'N/D')}/{pf.get('max_daily_losses', 3)}</code>",
        f"• DXY sintético: <code>{dxy.get('dxy_value', 'N/D')}</code> (<code>{html.escape(str(dxy.get('usd_bias', 'N/D')))}</code>) | Macro: <code>{html.escape(str(macro.get('status_label') or macro.get('block_reason') or 'Despejado'))[:80]}</code>",
    ]
    return "\n".join(lines)


def analyze_open_position(
    ticket: int,
    engine: Optional[Any] = None,
    model_key: Optional[str] = None,
) -> Tuple[str, Optional[Dict[str, Any]], Dict[str, Any]]:
    """
    Ejecuta un análisis IA completo en vivo de la posición `#ticket` usando el modelo elegido (`deepseek`, `cloude`, `gemini`):
    Retorna `(telegram_html, reply_markup, metadata_dict)`.
    """
    ctx = build_live_position_context(int(ticket), engine=engine)
    if ctx.get("error"):
        err_html = (
            f"⚠️ <b>No se pudo analizar #{int(ticket)}</b>\n"
            "━━━━━━━━━━━━━━\n"
            f"{html.escape(str(ctx['error']))}"
        )
        return err_html, {"inline_keyboard": [[{"text": "📂 Ver /status", "callback_data": "cmd_status"}]]}, {"ok": False}

    if not ctx.get("is_open"):
        ci = ctx.get("closed_info") or {}
        if ci.get("found_closed"):
            net_v = float(ci.get("net_pnl", 0.0))
            icon = "🟢" if net_v >= 0 else "🔴"
            closed_html = (
                f"📋 <b>POSICIÓN #{int(ticket)} YA CERRADA EN MT5</b>\n"
                "━━━━━━━━━━━━━━\n"
                f"• <b>Par:</b> <b>{html.escape(str(ci.get('clean_symbol', '')))}</b> ({ci.get('volume', 0.0):.2f} lotes)\n"
                f"• <b>Entrada -> Cierre:</b> <code>{_fmt_price(ci.get('entry_price', 0))}</code> ➔ <code>{_fmt_price(ci.get('close_price', 0))}</code>\n"
                f"• <b>Resultado Neto Real:</b> {icon} <b>${net_v:+.2f} USD</b>\n"
                f"• <b>Hora Cierre:</b> <code>{html.escape(str(ci.get('close_time_utc', '')))}</code>"
            )
            return closed_html, {"inline_keyboard": [[{"text": "📂 Ver /status", "callback_data": "cmd_status"}]]}, {"ok": False, "closed": True}
        return (
            f"ℹ️ La posición <b>#{int(ticket)}</b> ya no figura abierta en MT5.",
            {"inline_keyboard": [[{"text": "📂 Ver /status", "callback_data": "cmd_status"}]]},
            {"ok": False},
        )

    sym_clean = str(ctx["clean_symbol"])
    side = str(ctx["side"])
    pm = ctx["position_metrics"]
    audit = ctx.get("strategy_thesis_audit") or {}
    inst_prof = ctx.get("instrument_profile") or _get_instrument_profile(sym_clean)
    dig = int(ctx["digits"])
    be_r_live = float(pm.get("be_trigger_r") or 1.2)
    llm = get_llm_manager()
    m_info = resolve_advisor_model(model_key)

    user_prompt = (
        f"Actúa como {inst_prof['specialist_role']}. Analiza EN VIVO la operación abierta **#{ticket} {sym_clean} ({side} {ctx['volume']:.2f} lotes)**.\n"
        f"Entrada exacta: {_fmt_price(pm['entry_price'], dig)} | Precio actual: {_fmt_price(pm['current_price'], dig)} | "
        f"Lleva {pm['minutes_open']} min abierta | Flotante neto: {_fmt_usd(pm['net_pnl_usd'])} ({pm['r_multiple']:+.2f}R).\n"
        "ESTILO VISUAL OBLIGATORIO (Telegram amigable, lenguaje humano — CERO repetición de datos crudos):\n"
        "- Máximo **1500 caracteres** visibles, en **español normal y cotidiano** que se entienda al instante.\n"
        "- **NO repitas listas de números ni indicadores crudos** (esos datos exactos se envían aparte en el Mensaje 2 'DATOS DE CONTEXTO RECIBIDOS').\n"
        "- Tu trabajo es **traducir qué significan esos datos en la práctica** (usa un ejemplo corto y claro si ayuda a entender un concepto como VWAP, ADX, ADR o mecha de rechazo).\n"
        "- Usa **iconos** al inicio de cada sección, **una línea en blanco entre secciones** y **viñetas cortas (`•`) de máximo 1–2 líneas**.\n"
        "- SIN nombres internos de claves JSON.\n\n"
        "Usa exactamente esta estructura:\n"
        "🎯 **1. Veredicto Rápido**\n"
        "• Acción clara (`MANTENER BAJO SL DURO`, `MANTENER / VIGILAR <precio>` o `CERRAR / REDUCIR RIESGO`) y el motivo principal en 1 línea.\n\n"
        "🧭 **2. Qué Está Haciendo el Precio**\n"
        "• Vigencia real de la estrategia (`VIGENTE / DEBILITADA / INVALIDADA`) y por qué.\n"
        "• Lectura limpia de la acción del precio actual (velas M5/M15/H1 hora `Srv`, VWAP y tendencia mayor).\n\n"
        "🛡️ **3. Riesgo y Protección Prop Firm**\n"
        "• Riesgo real, cupo diario (`Trades` y `SLs`), correlación y reglas activas de salida (TP único o parciales/BE+ a +{be_r_live:.2f}R).\n\n"
        "⚠️ **4. Alertas y Niveles Clave**\n"
        "• Menciona solo riesgos reales (SL cerca de EMA300/PDH/PDL, resistencia de VWAP/PDH, ADR, DXY o noticias).\n\n"
        "📋 **5. Plan Objetivo**\n"
        "• Qué precio o condición invalidaría el trade antes del SL (o si se respeta el plan mecánico SL/TP tal cual) y tiempo al próximo cambio de sesión.\n\n"
        f"CONTEXTO EN VIVO JSON:\n{json.dumps(ctx, ensure_ascii=False, default=str)}"
    )

    resp_text, err, usage_info = llm.generate_chat_text_with_usage(
        system_prompt=_SYSTEM_PROMPT_ANALYST,
        messages=[{"role": "user", "content": user_prompt}],
        temperature=0.2,
        max_tokens=2300,
        model_override=m_info["model_id"],
    )
    or_balance = llm.get_openrouter_balance() if llm.provider == "openrouter" else None

    net_pnl = float(pm["net_pnl_usd"])
    net_icon = "🟢" if net_pnl >= 0 else "🔴"
    tp_dist_lbl = f" ({pm['dist_to_tp_pips']}p)" if pm.get("dist_to_tp_pips") is not None else ""
    sl_dist_lbl = f" ({pm['dist_to_sl_pips']}p)" if pm.get("dist_to_sl_pips") is not None else ""
    thesis_st = str(audit.get("thesis_status") or "SIN_SNAPSHOT_ESTRATEGIA")
    thesis_icon = "🟢" if thesis_st == "VIGENTE" else ("🟡" if thesis_st == "DEBILITADA" else ("🔴" if thesis_st == "INVALIDADA" else "⚪"))
    strat_lbl = str(audit.get("strategy_name_es") or "Sin snapshot de estrategia")
    header = (
        f"🤖 <b>ANÁLISIS IA EN VIVO · #{ticket} {html.escape(sym_clean)} ({html.escape(side)})</b>\n"
        f"🧠 <b>IA:</b> {html.escape(m_info['btn'])} (<code>{html.escape(m_info['model_id'])}</code>)\n"
        f"📐 <b>Estrategia:</b> {html.escape(strat_lbl)} | {thesis_icon} <b>{html.escape(thesis_st)}</b>\n"
        f"📊 <code>{_fmt_price(pm['entry_price'], dig)}</code> ➔ <code>{_fmt_price(pm['current_price'], dig)}</code> | "
        f"{net_icon} <b>{_fmt_usd(net_pnl)}</b> (<code>{pm['r_multiple']:+.2f}R</code>) | Riesgo SL: <code>{pm['risk_pct_of_balance']}%</code>\n"
        f"🎯 <b>TP:</b> <code>{_fmt_price(pm['tp'], dig)}</code>{tp_dist_lbl} | "
        f"🛑 <b>SL:</b> <code>{_fmt_price(pm['sl'], dig)}</code>{sl_dist_lbl}\n"
        "━━━━━━━━━━━━━━\n"
    )
    usage_block = _format_api_usage_footer(usage_info, or_balance)
    footer = (
        "\n━━━━━━━━━━━━━━\n"
        f"{usage_block}\n"
        f"💬 <b>Chat ({html.escape(m_info['label'])}) vinculado a #{ticket} {html.escape(sym_clean)}.</b> Pregunta abajo o pulsa otro modelo."
    )
    max_body = max(1200, 3960 - len(header) - len(footer))

    if resp_text and not err:
        body_html = to_safe_telegram_html(resp_text, max_len=max_body)
        assistant_raw = resp_text
    else:
        body_html = _build_deterministic_fallback_analysis(
            ctx, f"Diagnóstico Técnico #{ticket} {sym_clean}", llm_error=err
        )
        assistant_raw = body_html

    kb = build_position_keyboard(ticket=int(ticket), clean_sym=sym_clean, side=side, net_pnl=net_pnl, in_chat=True, model_key=m_info["key"])
    meta = {
        "ok": True,
        "ticket": int(ticket),
        "clean_symbol": sym_clean,
        "side": side,
        "model_key": m_info["key"],
        "model_id": m_info["model_id"],
        "llm_used": bool(resp_text and not err),
        "usage": usage_info,
        "openrouter_balance": or_balance,
        "initial_turn_user": f"[Solicitud de análisis en vivo para #{ticket} {sym_clean} ({side}) a {ctx['time_now_vnz']}]",
        "initial_turn_assistant": assistant_raw,
        "context_data_html": build_context_data_card_html(ctx),
    }
    return header + body_html + footer, kb, meta


def answer_position_question(
    ticket: int,
    question: str,
    history: List[Dict[str, str]],
    engine: Optional[Any] = None,
    model_key: Optional[str] = None,
) -> Tuple[str, Optional[Dict[str, Any]], List[Dict[str, str]]]:
    """
    Responde una pregunta de seguimiento del usuario estrictamente contextualizada en `#ticket`
    inyectando un snapshot fresco de MT5 + acción del precio en el turno actual.
    Retorna `(telegram_html, reply_markup, updated_history)`.
    """
    ctx = build_live_position_context(int(ticket), engine=engine)
    if ctx.get("error") or not ctx.get("is_open"):
        ci = ctx.get("closed_info") or {}
        if ci.get("found_closed"):
            msg_c = (
                f"📋 <b>Posición #{int(ticket)} ({html.escape(str(ci.get('clean_symbol', '')))}) ya se cerró en MT5</b> "
                f"(Resultado neto: <b>${float(ci.get('net_pnl', 0.0)):+.2f}</b>).\n"
                "Cierra este chat o abre <code>/status</code> para revisar otra operación."
            )
        else:
            msg_c = f"⚠️ La posición <b>#{int(ticket)}</b> ya no está abierta en MT5: {html.escape(str(ctx.get('error', '')))}"
        return msg_c, {"inline_keyboard": [[{"text": "🔒 Cerrar Chat IA", "callback_data": f"ai_close_{int(ticket)}"}]]}, history

    sym_clean = str(ctx["clean_symbol"])
    side = str(ctx["side"])
    pm = ctx["position_metrics"]
    inst_prof = ctx.get("instrument_profile") or _get_instrument_profile(sym_clean)
    dig = int(ctx["digits"])
    llm = get_llm_manager()
    m_info = resolve_advisor_model(model_key)

    # Conservar únicamente los últimos turnos para mantener foco y bajo costo en tokens
    trimmed_hist = [
        {"role": m["role"], "content": m["content"]}
        for m in (history or [])[-MAX_CHAT_TURNS:]
        if m.get("role") in ("user", "assistant") and str(m.get("content", "")).strip()
    ]

    # Mensaje del usuario enriquecido con estado EN VIVO fresco (para que la IA vea movimiento de velas minuto a minuto)
    current_user_msg = (
        f"[ESTADO EN VIVO ACTUALIZADO PARA ÚNICAMENTE EL TICKET #{ticket} {sym_clean} ({side}) — {ctx['time_now_vnz']}]\n"
        f"{json.dumps(ctx, ensure_ascii=False, default=str)}\n\n"
        f"PREGUNTA DEL TRADER SOBRE #{ticket} {sym_clean}:\n{question.strip()}\n\n"
        f"INSTRUCCIÓN DE RESPUESTA DE SEGUIMIENTO: Responde como {inst_prof['specialist_role']} en lenguaje natural, "
        "claro, objetivo y directo a lo que preguntó el trader (sin repetir la plantilla numerada completa del análisis inicial), "
        "usando terminología correcta y citando solo niveles reales, ADR, H1/H4/D1, velas, liquidez/BE+, correlación y macro actualizados."
    )

    sys_pinned = (
        _SYSTEM_PROMPT_ANALYST
        + f"\nESTE CHAT PERTENECE EXCLUSIVAMENTE AL TICKET #{ticket} ({sym_clean} {side}). "
        "No confundas sus precios, SL, TP ni métricas con ninguna otra operación abierta."
    )

    resp_text, err, usage_info = llm.generate_chat_text_with_usage(
        system_prompt=sys_pinned,
        messages=trimmed_hist + [{"role": "user", "content": current_user_msg}],
        temperature=0.2,
        max_tokens=1600,
        model_override=m_info["model_id"],
    )
    or_balance = llm.get_openrouter_balance() if llm.provider == "openrouter" else None

    net_pnl = float(pm["net_pnl_usd"])
    net_icon = "🟢" if net_pnl >= 0 else "🔴"
    header = (
        f"🤖 <b>{html.escape(m_info['btn'])} · #{ticket} {html.escape(sym_clean)} ({html.escape(side)})</b> · "
        f"<code>{_fmt_price(pm['current_price'], dig)}</code> ({net_icon} <b>{_fmt_usd(net_pnl)}</b> / <code>{pm['r_multiple']:+.2f}R</code>)\n"
        "━━━━━━━━━━━━━━\n"
    )
    usage_block = _format_api_usage_footer(usage_info, or_balance)
    footer = (
        "\n━━━━━━━━━━━━━━\n"
        f"{usage_block}\n"
        f"💬 <i>Chat ({html.escape(m_info['label'])}) con #{ticket} {html.escape(sym_clean)}. Sigue preguntando o pulsa Cerrar Chat IA.</i>"
    )
    max_body = max(1200, 3960 - len(header) - len(footer))

    if resp_text and not err:
        body_html = to_safe_telegram_html(resp_text, max_len=max_body)
        new_history = (trimmed_hist + [
            {"role": "user", "content": question.strip()},
            {"role": "assistant", "content": resp_text},
        ])[-MAX_CHAT_TURNS:]
    else:
        body_html = to_safe_telegram_html(
            f"⚠️ Error consultando a {m_info['label']} ({err}). Datos en vivo de #{ticket} {sym_clean}: "
            f"Precio `{_fmt_price(pm['current_price'], dig)}`, SL `{_fmt_price(pm['sl'], dig)}`, "
            f"TP `{_fmt_price(pm['tp'], dig)}`, Neto `${net_pnl:+.2f}` ({pm['r_multiple']:+.2f}R).",
            max_len=max_body,
        )
        new_history = trimmed_hist

    kb = build_position_keyboard(ticket=int(ticket), clean_sym=sym_clean, side=side, net_pnl=net_pnl, in_chat=True, model_key=m_info["key"])
    return header + body_html + footer, kb, new_history


def build_ai_picker_message(engine: Optional[Any] = None) -> Tuple[str, Dict[str, Any], Optional[int]]:
    """
    Construye el selector de posiciones para el comando `/ia` o `/analizar`:
    Retorna `(html_text, reply_markup, single_ticket_if_only_one)`.
    """
    from mt5_execution_engine import get_shared_mt5_engine
    eng = engine or get_shared_mt5_engine()
    acc = eng.get_account_summary()
    if not acc.get("connected"):
        return (
            "⚠️ <b>MetaTrader 5 desconectado.</b> No se pueden consultar operaciones abiertas.",
            {"inline_keyboard": [[{"text": "🎛️ Menú Principal", "callback_data": "back_to_menu"}]]},
            None,
        )

    llm = get_llm_manager()
    cur_comm_model = str(getattr(llm, "resolved_model", "") or getattr(llm, "configured_model", "")).strip()

    positions = eng.get_open_positions()
    if not positions:
        return (
            "🤖 <b>CENTRO DE IA · AUDITORÍA POST-EJECUCIÓN v3.0</b>\n"
            "━━━━━━━━━━━━━━\n"
            f"• <b>Modelo IA activo:</b> <code>{html.escape(cur_comm_model)}</code>\n"
            f"• <b>Auditoría Post-Ejecución (0 ms pre-trade):</b> <code>{html.escape(resolve_advisor_model()['model_id'])}</code> (intercambiable en cada reporte)\n\n"
            "🟢 No tienes posiciones abiertas en MetaTrader 5 en este momento.\n"
            "En v3.0 el bot ejecuta sin latencia LLM y dispara la auditoría crítica automáticamente tras cada orden. "
            "Puedes cambiar el modelo IA predeterminado pulsando el botón de abajo.",
            {
                "inline_keyboard": [
                    [{"text": "🧠 Cambiar Modelo IA Predeterminado", "callback_data": "ai_comm_menu"}],
                    [{"text": "📘 Ver Estrategia v3.0", "callback_data": "cmd_estrategia_0"}],
                    [{"text": "📊 Ver /status", "callback_data": "cmd_status"}, {"text": "🎛️ Menú", "callback_data": "back_to_menu"}],
                ]
            },
            None,
        )

    if len(positions) == 1:
        return "", {}, int(positions[0].get("ticket", 0))

    lines = [
        f"🤖 <b>SELECCIONA LA OPERACIÓN A ANALIZAR ({len(positions)} abiertas)</b>",
        "━━━━━━━━━━━━━━",
        f"• <b>Modelo IA predeterminado:</b> <code>{html.escape(cur_comm_model)}</code>\n",
        "Cada botón abre una auditoría crítica y un hilo de chat independiente para ese <b>#ticket</b> exacto, sin cruzar datos entre operaciones:\n",
    ]
    rows: List[List[Dict[str, str]]] = []
    for p in positions[:10]:
        t = int(p.get("ticket", 0))
        sym_c = clean_symbol(str(p.get("symbol", "")))
        s = str(p.get("side", ""))
        r_m = float(p.get("r_multiple", 0.0))
        net_p, _fee, _m, _rsl = _estimate_net_and_margin(eng, p)
        ic = "🟢" if net_p >= 0 else "🔴"
        lines.append(f"• <b>#{t} {html.escape(sym_c)}</b> ({html.escape(s)}) ➔ {ic} <b>${net_p:+.2f}</b> (<code>{r_m:+.2f}R</code>)")
        rows.append([
            {"text": f"🤖 Analizar IA #{t} · {sym_c} ({s}) ${net_p:+.2f}", "callback_data": f"ai_pos_{t}"}
        ])
    rows.append([{"text": "🧠 Cambiar Modelo IA Predeterminado", "callback_data": "ai_comm_menu"}])
    rows.append([{"text": "📂 Ver /status", "callback_data": "cmd_status"}, {"text": "🎛️ Menú", "callback_data": "back_to_menu"}])
    return "\n".join(lines), {"inline_keyboard": rows}, None
