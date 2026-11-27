"""
index_alpha_strategies.py — Estrategias Cuantitativas Acoplables para Índices US
================================================================================
Módulo autocontenido validado sobre 60,000 velas M5 reales (FTTrading-Server):

1. US100_IB30_RETEST (Dalton Market Profile 30-min Initial Balance Breakout + Retest):
   - Activo: US100 (USTEC / NAS100 / NDX).
   - Caja IB30: 6 velas M5 cerradas de 09:30 a 09:55 America/New_York.
   - Ventana de gatillo: 10:00 a 12:30 NY (velas M5 cerradas).
   - Reglas: Ruptura previa confirmada (> 0.15 * IB_range fuera del borde) + retesteo
     en zona <= 0.25 * ATR_M15 del borde con cierre constructivo alineado con Session VWAP.
   - Veto causal de shock 08:30 NY (CPI/NFP/PPI/Retail): si la vela de 08:30 NY tuvo rango
     extremo (>= 2.5x mediana previa o >= 2.2x ATR_M15), descarta el día (PF 1.52 normales vs 0.48 shock).
   - SL estructural: max((dist_extremo_vela) + 0.35*ATR_M15, 0.90*ATR_M15), techo 2.0*ATR_M15.
   - TP: 1.8R, BE diferido 1.2R.

2. US_MOC_LAST30_FADE (US Late-Day / MOC Reversal · 0DTE Dealer Unwind):
   - Activos: US500 (primario, spread 0.40) y US100 (secundario; mutex de clúster US = máx 1 activo).
   - Ventana de gatillo: vela M5 cerrada de las 15:25 America/New_York (ejecución 15:30–15:38 NY).
   - Reglas: Extensión direccional fuerte del día |Close_1525 - PDC| >= 0.35 * ADR_14,
     alineada en signo con el retorno de los primeros 30m (09:30–09:55 NY).
   - Dirección: Reversión (SELL si r_day > 0, BUY si r_day < 0) hacia el cierre cash.
   - SL protector: max(1.5 * ATR_M15, 0.25 * ADR_14) | TP techo: 2.5R.
   - Salida principal: Cierre incondicional a mercado a las 15:55 America/New_York vía Agente 09.
"""

from __future__ import annotations

import datetime as dt
import json
import math
import re
from pathlib import Path
from typing import Any, Dict, Optional, Set, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

NY_TZ = ZoneInfo("America/New_York")
BERLIN_TZ = ZoneInfo("Europe/Berlin")

_US100_TOKENS = ("US100", "USTEC", "NAS100", "NDX")
_US500_TOKENS = ("US500", "SPX500", "SPX", "US500CASH")
_GER30_TOKENS = ("GER30", "GER40", "DE40", "DAX")
GER30_SHADOW_LOG_PATH = Path(__file__).resolve().parent / "trader" / "state" / "ger30_shadow_log.jsonl"
_GER30_SHADOW_LOGGED_DATES: Set[Tuple[str, str]] = set()


def _clean_idx_sym(symbol: str) -> str:
    return re.sub(
        r"(?:micro|\.(?:0|conv|raw|r|m|ecn|pro|i|ft|std|a|b|micro))+$",
        "",
        str(symbol or "").strip().upper(),
    )


def is_us100_symbol(symbol: str) -> bool:
    s = _clean_idx_sym(symbol)
    return any(tok in s for tok in _US100_TOKENS)


def is_us500_symbol(symbol: str) -> bool:
    s = _clean_idx_sym(symbol)
    return any(tok in s for tok in _US500_TOKENS)


def resolve_server_offset_hours(
    df_m5: pd.DataFrame,
    srv_now: Optional[dt.datetime] = None,
    ref_utc: Optional[dt.datetime] = None,
) -> int:
    """
    Calcula el offset entero (horas) que tienen los timestamps de `df_m5['time']` respecto a UTC real.
    Nota crítica MT5: `MT5ExecutionEngine.get_ohlcv()` etiqueta los epochs del servidor MT5 con `utc=True`
    (ej. 17:35 MT5 llega como `17:35+00:00` cuando UTC real es `16:35+00:00`, offset=+1).
    Por ello comparamos SIEMPRE el timestamp nominal de la última barra (sin tz) contra UTC real:
    - Live `get_ohlcv()` en FTTrading-Server (UTC+1): 17:35 vs 16:35 -> devuelve +1 (resta 1h).
    - DataFrame ya normalizado a UTC real (backtest): 16:35 vs 16:35 -> devuelve 0 (resta 0h).
    - Fin de semana / mercado cerrado (>12h): respaldo exacto con `srv_now - ref_utc`.
    """
    now_u = (ref_utc or dt.datetime.now(dt.timezone.utc))
    if now_u.tzinfo is not None:
        now_u_naive = now_u.astimezone(dt.timezone.utc).replace(tzinfo=None)
    else:
        now_u_naive = now_u

    if df_m5 is not None and len(df_m5) > 0 and "time" in df_m5.columns:
        try:
            last_ts = pd.to_datetime(df_m5["time"].iloc[-1])
            last_naive = (
                last_ts.tz_convert(dt.timezone.utc).tz_localize(None)
                if last_ts.tzinfo is not None
                else last_ts
            ).to_pydatetime()
            diff_sec = (last_naive - now_u_naive).total_seconds()
            if abs(diff_sec) <= 12 * 3600:
                return int(round(diff_sec / 3600.0))
        except Exception:
            pass

    if srv_now is not None:
        try:
            srv_ts = pd.to_datetime(srv_now)
            srv_naive = (
                srv_ts.tz_convert(dt.timezone.utc).tz_localize(None)
                if srv_ts.tzinfo is not None
                else srv_ts
            ).to_pydatetime()
            diff_h = int(round((srv_naive - now_u_naive).total_seconds() / 3600.0))
            if -12 <= diff_h <= 12:
                return diff_h
        except Exception:
            pass

    return 0


def _convert_df_to_tz(
    df_m5: pd.DataFrame,
    tz: ZoneInfo,
    col_prefix: str,
    srv_now: Optional[dt.datetime] = None,
    ref_utc: Optional[dt.datetime] = None,
) -> Tuple[pd.DataFrame, dt.datetime]:
    """
    Normaliza `df_m5['time']` a la zona horaria destino (respetando DST automáticamente)
    corrigiendo siempre el offset del servidor MT5 incluso cuando `get_ohlcv()` marcó los epochs con `utc=True`.
    Retorna `(df_with_tz_cols, now_tz_aware)`.
    """
    df = df_m5.copy().reset_index(drop=True)
    raw_ts = pd.to_datetime(df["time"])
    srv_off_h = resolve_server_offset_hours(df, srv_now=srv_now, ref_utc=ref_utc)
    if raw_ts.dt.tz is not None:
        ts_utc = raw_ts.dt.tz_convert(dt.timezone.utc) - pd.Timedelta(hours=srv_off_h)
    else:
        ts_utc = raw_ts.dt.tz_localize(dt.timezone.utc) - pd.Timedelta(hours=srv_off_h)

    ts_loc = ts_utc.dt.tz_convert(tz)
    df[f"ts_{col_prefix}"] = ts_loc
    df[f"{col_prefix}_date"] = ts_loc.dt.date
    df[f"{col_prefix}_min"] = (ts_loc.dt.hour * 60 + ts_loc.dt.minute).astype(int)

    now_u = ref_utc or dt.datetime.now(dt.timezone.utc)
    if now_u.tzinfo is None:
        now_u = now_u.replace(tzinfo=dt.timezone.utc)
    now_loc = now_u.astimezone(tz)
    return df, now_loc


def _convert_df_to_ny(
    df_m5: pd.DataFrame,
    srv_now: Optional[dt.datetime] = None,
    ref_utc: Optional[dt.datetime] = None,
) -> Tuple[pd.DataFrame, dt.datetime]:
    """Normaliza `df_m5['time']` a `America/New_York` real."""
    return _convert_df_to_tz(df_m5, NY_TZ, "ny", srv_now=srv_now, ref_utc=ref_utc)


def _compute_cash_session_vwap(
    day_df: pd.DataFrame,
    min_col: str = "ny_min",
    open_min: int = 9 * 60 + 30,
) -> pd.Series:
    """Calcula Session VWAP reiniciado exactamente en la apertura cash (09:30 NY o 09:00 Berlín)."""
    cash_mask = day_df[min_col] >= open_min
    tp = (day_df["high"].astype(float) + day_df["low"].astype(float) + day_df["close"].astype(float)) / 3.0
    vol = day_df["tick_volume"].astype(float).clip(lower=1.0)
    grp = cash_mask.astype(int)
    return (tp * vol).groupby(grp).cumsum() / vol.groupby(grp).cumsum()


def _estimate_atr_m15(df_closed: pd.DataFrame, atr_m15_hint: Optional[float], min_floor: float) -> float:
    if atr_m15_hint is not None and float(atr_m15_hint) > 0:
        return max(float(atr_m15_hint), min_floor)
    if len(df_closed) < 16:
        return min_floor
    h = df_closed["high"].astype(float)
    l = df_closed["low"].astype(float)
    pc = df_closed["close"].astype(float).shift(1)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    atr_m5 = float(tr.ewm(alpha=1.0 / 14.0, adjust=False).mean().iloc[-1])
    return max(atr_m5 * math.sqrt(3.0), min_floor)


def detect_us100_ib30_retest_signal(
    df_m5: pd.DataFrame,
    specs: Dict[str, Any],
    srv_now: Optional[dt.datetime] = None,
    ref_utc: Optional[dt.datetime] = None,
    atr_m15_hint: Optional[float] = None,
    exclude_forming_bar: bool = True,
) -> Dict[str, Any]:
    """
    Detector en tiempo real de Dalton Market Profile IB30 Breakout + Retest en US100.
    Opera exclusivamente con velas M5 CERRADAS (cero look-ahead).
    """
    empty: Dict[str, Any] = {
        "triggered": False,
        "symbol": str(specs.get("symbol", "")),
        "strategy": "US100_IB30_RETEST",
        "setup": "us100_ib30_wait",
        "side": "NONE",
        "macro_0830_shock_veto": False,
        "reason": "",
    }
    if df_m5 is None or len(df_m5) < 40 or not is_us100_symbol(str(specs.get("symbol", ""))):
        return empty

    df, now_ny = _convert_df_to_ny(df_m5, srv_now=srv_now, ref_utc=ref_utc)
    if now_ny.weekday() >= 5:
        return empty

    # Excluir SIEMPRE la vela viva en formación (salvo tests unitarios con velas ya cerradas)
    df_closed = df.iloc[:-1].reset_index(drop=True) if exclude_forming_bar else df.reset_index(drop=True)
    if len(df_closed) < 15:
        return empty

    today_ny = now_ny.date()
    day_df = df_closed[df_closed["ny_date"] == today_ny].reset_index(drop=True)
    if len(day_df) < 8:
        empty["reason"] = "Esperando formación completa de velas del día NY."
        return empty

    point = float(specs.get("point", 0.01) or 0.01)
    pip_size = float(specs.get("pip_size", 1.0) or 1.0)
    def_spread = float(specs.get("spread_points", 70) or 70)
    min_stop_px = max((float(specs.get("stops_level", 0.0)) + def_spread * 2.0) * point, pip_size * 2.0)
    atr15 = _estimate_atr_m15(df_closed, atr_m15_hint, min_stop_px * 2.0)

    # 1. Veto causal por shock macro 08:30 NY (CPI/NFP/PPI/Retail): backtest PF 1.52 normales vs 0.48 shock
    bar_0830_today = day_df[day_df["ny_min"] == (8 * 60 + 30)]
    if len(bar_0830_today) > 0:
        rng_0830_today = float(bar_0830_today["high"].max() - bar_0830_today["low"].min())
        prior_0830 = df_closed[(df_closed["ny_date"] < today_ny) & (df_closed["ny_min"] == (8 * 60 + 30))]
        if len(prior_0830) >= 5:
            med_0830 = float((prior_0830["high"] - prior_0830["low"]).median())
            is_shock_0830 = med_0830 > 0 and (rng_0830_today >= 2.5 * med_0830)
        else:
            is_shock_0830 = rng_0830_today >= 2.2 * atr15
        if is_shock_0830:
            empty["setup"] = "us100_ib30_macro0830_veto"
            empty["macro_0830_shock_veto"] = True
            empty["reason"] = (
                f"Veto causal 08:30 NY shock ({rng_0830_today:.1f} pts vs ATR15={atr15:.1f}): "
                "IB30 deshabilitado hoy para evitar latigazo post-dato."
            )
            return empty

    # 2. Formar caja IB30 (09:30, 09:35, 09:40, 09:45, 09:50, 09:55 NY = 6 velas M5 cerradas)
    ib_mins = {9 * 60 + 30, 9 * 60 + 35, 9 * 60 + 40, 9 * 60 + 45, 9 * 60 + 50, 9 * 60 + 55}
    ib_bars = day_df[day_df["ny_min"].isin(ib_mins)]
    if len(ib_bars) < 6:
        empty["setup"] = "us100_ib30_forming"
        empty["reason"] = f"IB30 en formación ({len(ib_bars)}/6 velas M5 cerradas de 09:30-09:55 NY)."
        return empty

    ib_hi = float(ib_bars["high"].max())
    ib_lo = float(ib_bars["low"].min())
    ib_mid = (ib_hi + ib_lo) * 0.5
    ib_rng = max(ib_hi - ib_lo, 1e-9)

    # 3. Validar ventana de gatillo (10:00 a 12:30 NY en la última vela M5 cerrada)
    last_bar = day_df.iloc[-1]
    last_min = int(last_bar["ny_min"])
    if not ((10 * 60) <= last_min <= (12 * 60 + 30)):
        empty.update({
            "ib_high": ib_hi,
            "ib_low": ib_lo,
            "ib_mid": ib_mid,
            "ib_range": ib_rng,
            "reason": f"Fuera de ventana IB30 Retest (10:00-12:30 NY; última vela cerrada {last_min//60:02d}:{last_min%60:02d} NY).",
        })
        return empty

    # 4. Verificar si ya ocurrió ruptura previa confirmada (> 0.15 * IB_range) ANTES de la vela actual
    prior_after = day_df[(day_df["ny_min"] >= (10 * 60)) & (day_df["ny_min"] < last_min)]
    if prior_after.empty:
        empty.update({
            "ib_high": ib_hi,
            "ib_low": ib_lo,
            "ib_mid": ib_mid,
            "ib_range": ib_rng,
            "reason": "Esperando ruptura inicial de IB30 previa al retesteo.",
        })
        return empty

    broke_up = bool((prior_after["close"].astype(float) > (ib_hi + 0.15 * ib_rng)).any())
    broke_dn = bool((prior_after["close"].astype(float) < (ib_lo - 0.15 * ib_rng)).any())

    vwap_series = _compute_cash_session_vwap(day_df)
    vwap_now = float(vwap_series.iloc[-1])

    o_b = float(last_bar["open"])
    h_b = float(last_bar["high"])
    l_b = float(last_bar["low"])
    c_b = float(last_bar["close"])

    side = "NONE"
    sl_dist = 0.0
    if broke_up and (l_b <= ib_hi + 0.25 * atr15) and (c_b > ib_hi) and (c_b > o_b) and (c_b > vwap_now):
        side = "BUY"
        sl_dist = max((c_b - l_b) + 0.35 * atr15, 0.90 * atr15)
    elif broke_dn and (h_b >= ib_lo - 0.25 * atr15) and (c_b < ib_lo) and (c_b < o_b) and (c_b < vwap_now):
        side = "SELL"
        sl_dist = max((h_b - c_b) + 0.35 * atr15, 0.90 * atr15)

    if side == "NONE":
        empty.update({
            "ib_high": ib_hi,
            "ib_low": ib_lo,
            "ib_mid": ib_mid,
            "ib_range": ib_rng,
            "vwap": vwap_now,
            "reason": f"IB30 listo ({ib_lo:.2f}-{ib_hi:.2f}) | broke_up={broke_up}, broke_dn={broke_dn} | esperando vela de retesteo.",
        })
        return empty

    if sl_dist > 2.0 * atr15 or sl_dist <= min_stop_px:
        empty.update({
            "ib_high": ib_hi,
            "ib_low": ib_lo,
            "ib_mid": ib_mid,
            "ib_range": ib_rng,
            "reason": f"Retesteo IB30 descartado: SL estructural ({sl_dist:.2f}) excede límite 2.0×ATR15 ({2.0*atr15:.2f}).",
        })
        return empty

    sl_anchor = (c_b - sl_dist) if side == "BUY" else (c_b + sl_dist)
    return {
        "triggered": True,
        "symbol": str(specs.get("symbol", "")),
        "strategy": "US100_IB30_RETEST",
        "case_id": "US100_IB30_RETEST",
        "setup": "us100_ib30_retest_long" if side == "BUY" else "us100_ib30_retest_short",
        "side": side,
        "ib_high": ib_hi,
        "ib_low": ib_lo,
        "ib_mid": ib_mid,
        "ib_range": ib_rng,
        "vwap": vwap_now,
        "alpha_sl_anchor": sl_anchor,
        "alpha_sl_dist": sl_dist,
        "alpha_tp_r": 1.8,
        "macro_0830_shock_veto": False,
        "signal_bar_ny": f"{last_min//60:02d}:{last_min%60:02d}",
        "reason": (
            f"Dalton IB30 Breakout + Retest {side} confirmado ({last_min//60:02d}:{last_min%60:02d} NY) | "
            f"IB30={ib_lo:.2f}-{ib_hi:.2f} | VWAP={vwap_now:.2f} | SL={sl_dist/pip_size:.1f}p"
        ),
    }


def detect_us_moc_last30_fade_signal(
    df_m5: pd.DataFrame,
    specs: Dict[str, Any],
    srv_now: Optional[dt.datetime] = None,
    ref_utc: Optional[dt.datetime] = None,
    atr_m15_hint: Optional[float] = None,
    adr_14_hint: Optional[float] = None,
    exclude_forming_bar: bool = True,
) -> Dict[str, Any]:
    """
    Detector en tiempo real de US Late-Day / MOC Last-30m Reversal (0DTE Dealer Unwind, 15:25-15:55 NY)
    para US500 (primario) y US100 (secundario).
    Dispara únicamente al cierre de la vela M5 de las 15:25 NY (ventana 15:30-15:38 NY).
    """
    sym_str = str(specs.get("symbol", ""))
    empty: Dict[str, Any] = {
        "triggered": False,
        "symbol": sym_str,
        "strategy": "US_MOC_LAST30_FADE",
        "setup": "us_moc_wait",
        "side": "NONE",
        "reason": "",
    }
    if df_m5 is None or len(df_m5) < 40 or not (is_us500_symbol(sym_str) or is_us100_symbol(sym_str)):
        return empty

    df, now_ny = _convert_df_to_ny(df_m5, srv_now=srv_now, ref_utc=ref_utc)
    # Solo lunes a jueves (viernes queda bloqueado por corte de fin de semana)
    if now_ny.weekday() >= 4:
        empty["reason"] = "MOC Last-30m deshabilitado en viernes/fin de semana."
        return empty

    now_ny_min = now_ny.hour * 60 + now_ny.minute
    if not ((15 * 60 + 29) <= now_ny_min <= (15 * 60 + 38)):
        empty["reason"] = f"Fuera de ventana de disparo MOC (15:30-15:38 NY; actual {now_ny.strftime('%H:%M')} NY)."
        return empty

    df_closed = df.iloc[:-1].reset_index(drop=True) if exclude_forming_bar else df.reset_index(drop=True)
    today_ny = now_ny.date()
    day_df = df_closed[df_closed["ny_date"] == today_ny].reset_index(drop=True)
    prev_df = df_closed[df_closed["ny_date"] < today_ny]
    if day_df.empty or prev_df.empty:
        return empty

    # Exigir estrictamente la vela cerrada de las 15:25 NY (evita entradas tardías a las 15:40+)
    last_bar = day_df.iloc[-1]
    last_min = int(last_bar["ny_min"])
    if last_min != (15 * 60 + 25):
        empty["reason"] = f"Esperando cierre exacto de vela 15:25 NY (última cerrada: {last_min//60:02d}:{last_min%60:02d} NY)."
        return empty

    # PDC = cierre cash de la sesión previa (última vela < 16:00 NY del día previo)
    prev_last_date = prev_df["ny_date"].max()
    prev_cash = prev_df[(prev_df["ny_date"] == prev_last_date) & (prev_df["ny_min"] >= (9 * 60 + 30)) & (prev_df["ny_min"] < (16 * 60))]
    if prev_cash.empty:
        prev_cash = prev_df[prev_df["ny_date"] == prev_last_date]
    pdc = float(prev_cash["close"].iloc[-1])

    # Retorno primeros 30 minutos cash (09:30 a 09:55 NY)
    first30 = day_df[(day_df["ny_min"] >= (9 * 60 + 30)) & (day_df["ny_min"] < (10 * 60))]
    if len(first30) < 4:
        empty["reason"] = "Datos insuficientes de primeros 30m cash (09:30-09:55 NY)."
        return empty
    r_first30 = float(first30["close"].iloc[-1]) - float(first30["open"].iloc[0])

    point = float(specs.get("point", 0.01) or 0.01)
    pip_size = float(specs.get("pip_size", 1.0) or 1.0)
    def_spread = float(specs.get("spread_points", 50) or 50)
    min_stop_px = max((float(specs.get("stops_level", 0.0)) + def_spread * 2.0) * point, pip_size * 2.0)
    atr15 = _estimate_atr_m15(df_closed, atr_m15_hint, min_stop_px * 2.0)

    if adr_14_hint is not None and float(adr_14_hint) > 0:
        adr14 = float(adr_14_hint)
    else:
        prior_cash = prev_df[(prev_df["ny_min"] >= (9 * 60 + 30)) & (prev_df["ny_min"] < (16 * 60))]
        if not prior_cash.empty:
            daily_rng = prior_cash.groupby("ny_date")["high"].max() - prior_cash.groupby("ny_date")["low"].min()
            adr14 = float(daily_rng.tail(14).mean()) if len(daily_rng) > 0 else (atr15 * 10.0)
        else:
            adr14 = atr15 * 10.0
    adr14 = max(adr14, min_stop_px * 8.0)

    c_1525 = float(last_bar["close"])
    r_day = c_1525 - pdc

    if abs(r_day) < (0.35 * adr14) or (r_day * r_first30) <= 0.0:
        empty["reason"] = (
            f"Sin extensión suficiente para MOC Fade: |r_day|={abs(r_day):.2f} vs 0.35*ADR={0.35*adr14:.2f}, "
            f"r_day={r_day:+.2f}, r_first30={r_first30:+.2f}."
        )
        return empty

    # FADE contra el exceso direccional del día hacia el cierre 15:55 NY
    side = "SELL" if r_day > 0 else "BUY"
    sl_dist = max(1.5 * atr15, 0.25 * adr14, min_stop_px * 3.0)
    sl_anchor = (c_1525 - sl_dist) if side == "BUY" else (c_1525 + sl_dist)

    return {
        "triggered": True,
        "symbol": sym_str,
        "strategy": "US_MOC_LAST30_FADE",
        "case_id": "US_MOC_LAST30_FADE",
        "setup": "us_moc_last30_fade_long" if side == "BUY" else "us_moc_last30_fade_short",
        "side": side,
        "pdc": pdc,
        "adr_14": adr14,
        "r_day": r_day,
        "r_first30": r_first30,
        "alpha_sl_anchor": sl_anchor,
        "alpha_sl_dist": sl_dist,
        "alpha_tp_r": 2.5,
        "moc_exit_ny_hhmm": "15:55",
        "reason": (
            f"US MOC Last-30m Reversal {side} (15:25 NY) | r_day={r_day:+.2f} ({abs(r_day)/adr14*100:.0f}% ADR) "
            f"vs PDC={pdc:.2f} | SL={sl_dist/pip_size:.1f}p | Salida por reloj 15:55 NY"
        ),
    }


def is_ger30_symbol(symbol: str) -> bool:
    s = _clean_idx_sym(symbol)
    return any(tok in s for tok in _GER30_TOKENS)


def _convert_df_to_berlin(
    df_m5: pd.DataFrame,
    srv_now: Optional[dt.datetime] = None,
    ref_utc: Optional[dt.datetime] = None,
) -> Tuple[pd.DataFrame, dt.datetime]:
    """Normaliza `df_m5['time']` a `Europe/Berlin` real (CET/CEST con ajuste DST automático)."""
    return _convert_df_to_tz(df_m5, BERLIN_TZ, "berlin", srv_now=srv_now, ref_utc=ref_utc)


def detect_ger30_xetra_ib30_rev_signal(
    df_m5: pd.DataFrame,
    specs: Dict[str, Any],
    h4_bias: str = "MIXED",
    srv_now: Optional[dt.datetime] = None,
    ref_utc: Optional[dt.datetime] = None,
    atr_m15_hint: Optional[float] = None,
    exclude_forming_bar: bool = True,
) -> Dict[str, Any]:
    """
    Detector causal para GER30 Xetra IB30 H4-Overextension Reversal (`GER30_XETRA_IB30_REV`).
    Solo dispara en reversión contra sesgo H4 cerrado (`H4_AGAINST`: BUY con H4 BEARISH o SELL con H4 BULLISH).
    Validado OOS (99,999 velas M5): H4_AGAINST N=68 | WR=50.0% | PF=1.43 | +14.64R vs H4_ALIGNED PF=1.03.
    """
    sym_str = str(specs.get("symbol", ""))
    h4_b = str(h4_bias or "MIXED").strip().upper()
    empty: Dict[str, Any] = {
        "triggered": False,
        "symbol": sym_str,
        "strategy": "GER30_XETRA_IB30_REV",
        "case_id": "GER30_XETRA_IB30_REV",
        "setup": "ger30_xetra_ib30_wait",
        "side": "NONE",
        "h4_bias": h4_b,
        "h4_filter_passed": False,
        "reason": "",
    }
    if df_m5 is None or len(df_m5) < 40 or not is_ger30_symbol(sym_str):
        return empty

    df, now_ber = _convert_df_to_berlin(df_m5, srv_now=srv_now, ref_utc=ref_utc)
    if now_ber.weekday() >= 5:
        return empty

    df_closed = df.iloc[:-1].reset_index(drop=True) if exclude_forming_bar else df.reset_index(drop=True)
    if len(df_closed) < 15:
        return empty

    today_ber = now_ber.date()
    day_df = df_closed[df_closed["berlin_date"] == today_ber].reset_index(drop=True)
    if len(day_df) < 8:
        empty["reason"] = "Esperando formación completa de velas del día Berlín (Xetra)."
        return empty

    point = float(specs.get("point", 0.1) or 0.1)
    pip_size = float(specs.get("pip_size", 1.0) or 1.0)
    digits = int(specs.get("digits", 2) or 2)
    def_spread = float(specs.get("spread_points", 10) or 10)
    min_stop_px = max((float(specs.get("stops_level", 0.0)) + def_spread * 2.0) * point, pip_size * 2.0)
    atr15 = _estimate_atr_m15(df_closed, atr_m15_hint, min_stop_px * 2.0)

    # 1. Caja IB30 Xetra (09:00 a 09:25 Europe/Berlin = 6 velas M5 cerradas)
    ib_mins = {9 * 60 + m for m in (0, 5, 10, 15, 20, 25)}
    ib_bars = day_df[day_df["berlin_min"].isin(ib_mins)]
    if len(ib_bars) < 6:
        empty["setup"] = "ger30_xetra_ib30_forming"
        empty["reason"] = f"IB30 Xetra en formación ({len(ib_bars)}/6 velas M5 cerradas 09:00-09:25 Berlín)."
        return empty

    ib_hi = float(ib_bars["high"].max())
    ib_lo = float(ib_bars["low"].min())
    ib_mid = (ib_hi + ib_lo) * 0.5
    ib_rng = max(ib_hi - ib_lo, 1e-9)

    # 2. Ventana de gatillo (09:30 a 12:00 Europe/Berlin en última vela M5 cerrada)
    last_bar = day_df.iloc[-1]
    last_min = int(last_bar["berlin_min"])
    if not ((9 * 60 + 30) <= last_min <= (12 * 60)):
        empty.update({
            "ib_high": ib_hi,
            "ib_low": ib_lo,
            "ib_mid": ib_mid,
            "ib_range": ib_rng,
            "reason": f"Fuera de ventana Xetra IB30 (09:30-12:00 Berlín; última cerrada {last_min//60:02d}:{last_min%60:02d}).",
        })
        return empty

    # 3. Ruptura previa confirmada (> 0.15 * IB_range) + retesteo en última vela cerrada
    prior_after = day_df[(day_df["berlin_min"] >= (9 * 60 + 30)) & (day_df["berlin_min"] < last_min)]
    if prior_after.empty:
        empty.update({
            "ib_high": ib_hi,
            "ib_low": ib_lo,
            "ib_mid": ib_mid,
            "ib_range": ib_rng,
            "reason": "Esperando ruptura inicial Xetra IB30 previa al retesteo.",
        })
        return empty

    broke_up = bool((prior_after["close"].astype(float) > (ib_hi + 0.15 * ib_rng)).any())
    broke_dn = bool((prior_after["close"].astype(float) < (ib_lo - 0.15 * ib_rng)).any())

    vwap_series = _compute_cash_session_vwap(day_df, min_col="berlin_min", open_min=9 * 60)
    vwap_now = float(vwap_series.iloc[-1])

    o_b = float(last_bar["open"])
    h_b = float(last_bar["high"])
    l_b = float(last_bar["low"])
    c_b = float(last_bar["close"])

    side = "NONE"
    sl_dist = 0.0
    if broke_up and (l_b <= ib_hi + 0.25 * atr15) and (c_b > ib_hi) and (c_b > o_b) and (c_b > vwap_now):
        side = "BUY"
        sl_dist = max((c_b - l_b) + 0.35 * atr15, 0.90 * atr15)
    elif broke_dn and (h_b >= ib_lo - 0.25 * atr15) and (c_b < ib_lo) and (c_b < o_b) and (c_b < vwap_now):
        side = "SELL"
        sl_dist = max((h_b - c_b) + 0.35 * atr15, 0.90 * atr15)

    if side == "NONE":
        empty.update({
            "ib_high": ib_hi,
            "ib_low": ib_lo,
            "ib_mid": ib_mid,
            "ib_range": ib_rng,
            "vwap": vwap_now,
            "reason": f"IB30 Xetra listo ({ib_lo:.2f}-{ib_hi:.2f}) | broke_up={broke_up}, broke_dn={broke_dn} | esperando retesteo.",
        })
        return empty

    # 4. Filtro obligatorio H4_AGAINST (reversión intradía contra sobreextensión/sesgo H4 cerrado)
    h4_against_ok = (side == "BUY" and h4_b == "BEARISH") or (side == "SELL" and h4_b == "BULLISH")
    if not h4_against_ok:
        empty.update({
            "setup": "ger30_xetra_h4_aligned_veto",
            "raw_side": side,
            "ib_high": ib_hi,
            "ib_low": ib_lo,
            "ib_mid": ib_mid,
            "ib_range": ib_rng,
            "vwap": vwap_now,
            "reason": (
                f"Veto H4_AGAINST GER30: señal {side} descartada porque H4 cerrado={h4_b} "
                "(solo se permite BUY con H4=BEARISH o SELL con H4=BULLISH)."
            ),
        })
        return empty

    if sl_dist > 2.0 * atr15 or sl_dist <= min_stop_px:
        empty.update({
            "ib_high": ib_hi,
            "ib_low": ib_lo,
            "ib_mid": ib_mid,
            "ib_range": ib_rng,
            "vwap": vwap_now,
            "reason": f"Retesteo Xetra descartado: SL estructural ({sl_dist:.2f}) fuera de rango válido vs 2.0×ATR15 ({2.0*atr15:.2f}).",
        })
        return empty

    sl_anchor = round((c_b - sl_dist) if side == "BUY" else (c_b + sl_dist), digits)
    tp_ref = round((c_b + 1.5 * sl_dist) if side == "BUY" else (c_b - 1.5 * sl_dist), digits)
    return {
        "triggered": True,
        "symbol": sym_str,
        "strategy": "GER30_XETRA_IB30_REV",
        "case_id": "GER30_XETRA_IB30_REV",
        "setup": "ger30_xetra_ib30_rev_long" if side == "BUY" else "ger30_xetra_ib30_rev_short",
        "side": side,
        "h4_bias": h4_b,
        "h4_filter_passed": True,
        "ib_high": ib_hi,
        "ib_low": ib_lo,
        "ib_mid": ib_mid,
        "ib_range": ib_rng,
        "vwap": vwap_now,
        "atr_m15": atr15,
        "entry_ref": round(c_b, digits),
        "alpha_sl_anchor": sl_anchor,
        "alpha_sl_dist": sl_dist,
        "alpha_tp_r": 1.5,
        "tp_ref": tp_ref,
        "signal_bar_berlin": f"{last_min//60:02d}:{last_min%60:02d}",
        "berlin_date": today_ber.isoformat(),
        "reason": (
            f"GER30 Xetra IB30 Reversal {side} vs H4={h4_b} ({last_min//60:02d}:{last_min%60:02d} Berlín) | "
            f"IB30={ib_lo:.2f}-{ib_hi:.2f} | VWAP={vwap_now:.2f} | SL={sl_dist/pip_size:.1f}p (1:1.5)"
        ),
    }


def _already_logged_shadow_date(target_path: Path, berlin_date_str: str) -> bool:
    cache_key = (str(target_path.resolve()), berlin_date_str)
    if cache_key in _GER30_SHADOW_LOGGED_DATES:
        return True
    if not target_path.exists():
        return False
    try:
        with open(target_path, "r", encoding="utf-8") as fh:
            for line in fh:
                line_s = line.strip()
                if not line_s:
                    continue
                try:
                    rec = json.loads(line_s)
                    if str(rec.get("berlin_date") or "") == berlin_date_str:
                        _GER30_SHADOW_LOGGED_DATES.add(cache_key)
                        return True
                except Exception:
                    continue
    except Exception:
        return False
    return False


def probe_and_log_ger30_shadow(
    engine: Any,
    account_info: Optional[Dict[str, Any]],
    open_positions: Optional[Any] = None,
    ref_utc: Optional[dt.datetime] = None,
    log_path: Optional[Path] = None,
    symbol: str = "GER30",
) -> Dict[str, Any]:
    """
    Sonda pasiva 100% Shadow (CERO capital real / CERO order_send) para GER30 en ventana Xetra.
    Registra máximo 1 señal validada por fecha de Berlín en JSONL para auditoría OOS de 30 días.
    """
    from economic_calendar import get_xetra_cash_open_window_utc
    from htf_context_memory import compute_closed_h4_context, get_htf_cache

    xetra_win = get_xetra_cash_open_window_utc(ref_utc)
    if not xetra_win.get("in_xetra_ib30_window"):
        return {"probed": False, "logged": False, "reason": "outside_xetra_window"}

    berlin_date_str = str(xetra_win.get("berlin_date_str") or "")
    target_path = Path(log_path) if log_path is not None else GER30_SHADOW_LOG_PATH
    if _already_logged_shadow_date(target_path, berlin_date_str):
        return {"probed": False, "logged": False, "reason": "already_logged_today"}

    try:
        specs = engine.get_symbol_specs(symbol) if engine is not None else None
    except Exception:
        specs = None
    if not isinstance(specs, dict) or not specs.get("symbol"):
        return {"probed": False, "logged": False, "reason": "symbol_unavailable"}

    res_sym = str(specs["symbol"])
    try:
        df_m5 = engine.get_ohlcv(res_sym, "M5", count=260)
    except Exception:
        df_m5 = None
    if df_m5 is None or len(df_m5) < 40:
        return {"probed": False, "logged": False, "reason": "m5_unavailable"}

    srv_now = None
    try:
        if hasattr(engine, "get_server_time"):
            srv_now = engine.get_server_time()
    except Exception:
        srv_now = None

    df_h4 = None
    try:
        df_h4 = get_htf_cache().get_h4_cached(engine, res_sym, count=250)
    except Exception:
        df_h4 = None

    digits = int(specs.get("digits", 2) or 2)
    ref_close = float(df_m5["close"].iloc[-2]) if len(df_m5) >= 2 else float(df_m5["close"].iloc[-1])
    h4_ctx = compute_closed_h4_context(df_h4, ref_price=ref_close, digits=digits, exclude_forming_bar=True)

    sig = detect_ger30_xetra_ib30_rev_signal(
        df_m5,
        specs,
        h4_bias=str(h4_ctx.get("h4_bias") or "MIXED"),
        srv_now=srv_now,
        ref_utc=ref_utc,
        exclude_forming_bar=True,
    )
    if not sig.get("triggered"):
        return {"probed": True, "logged": False, "signal": sig, "h4_context": h4_ctx}

    acc = account_info or {}
    bal = float(acc.get("balance") or 0.0)
    eq = float(acc.get("equity") or bal)
    live_capital = min(bal, eq) if (bal > 0.0 and eq > 0.0) else (bal or eq or 15000.0)
    desired_risk_usd = round(live_capital * 0.005, 2)

    sl_dist = float(sig["alpha_sl_dist"])
    entry_ref = float(sig["entry_ref"])
    side = str(sig["side"])
    point = float(specs.get("point", 0.1) or 0.1)
    pip_size = float(specs.get("pip_size", 1.0) or 1.0)
    tick_size = float(specs.get("trade_tick_size", point) or point)
    tick_value = float(specs.get("trade_tick_value", 1.0) or 1.0)
    vol_min = float(specs.get("volume_min", 0.01) or 0.01)
    vol_max = float(specs.get("volume_max", 100.0) or 100.0)
    vol_step = float(specs.get("volume_step", 0.01) or 0.01)
    vol_decimals = len(f"{vol_step:.8f}".rstrip("0").split(".")[1]) if "." in f"{vol_step:.8f}".rstrip("0") else 0

    sl_loss_per_lot = max((sl_dist / tick_size) * tick_value, 1e-9)
    raw_lots = desired_risk_usd / sl_loss_per_lot
    steps = math.floor((raw_lots + 1e-9) / vol_step)
    sized_lots = round(steps * vol_step, vol_decimals)
    sized_lots = max(vol_min, min(vol_max, sized_lots))
    actual_risk_usd = round(sized_lots * sl_loss_per_lot, 2)

    margin_usd = 0.0
    try:
        if hasattr(engine, "calc_order_margin"):
            margin_usd = float(engine.calc_order_margin(res_sym, side, sized_lots, entry_ref) or 0.0)
    except Exception:
        margin_usd = 0.0

    current_used_margin_usd = float(acc.get("margin") or 0.0)
    margin_pct = round((margin_usd / live_capital) * 100.0, 2)
    projected_total_margin_pct = round(((current_used_margin_usd + margin_usd) / live_capital) * 100.0, 2)
    spread_points = float(specs.get("spread_points", 0) or 0.0)
    spread_pips = round((spread_points * point) / pip_size, 2) if pip_size > 0 else float(spread_points)

    now_u = ref_utc or dt.datetime.now(dt.timezone.utc)
    if now_u.tzinfo is None:
        now_u = now_u.replace(tzinfo=dt.timezone.utc)

    record: Dict[str, Any] = {
        "shadow_only": True,
        "timestamp_utc": now_u.astimezone(dt.timezone.utc).isoformat(),
        "berlin_date": berlin_date_str,
        "signal_bar_berlin": sig.get("signal_bar_berlin"),
        "symbol": res_sym,
        "strategy": "GER30_XETRA_IB30_REV",
        "side": side,
        "entry_ref": entry_ref,
        "sl_price": sig.get("alpha_sl_anchor"),
        "tp_price": sig.get("tp_ref"),
        "sl_pts": round(sl_dist / pip_size, 2) if pip_size > 0 else round(sl_dist, 2),
        "tp_r": 1.5,
        "spread_pips": spread_pips,
        "spread_healthy": spread_pips <= 2.0,
        "lots": sized_lots,
        "desired_risk_usd": desired_risk_usd,
        "actual_risk_usd": actual_risk_usd,
        "margin_usd": round(margin_usd, 2),
        "margin_pct": margin_pct,
        "projected_total_margin_pct": projected_total_margin_pct,
        "margin_cap_35_ok": projected_total_margin_pct <= 35.0,
        "open_positions_count": len(open_positions) if open_positions is not None else 0,
        "h4_bias": h4_ctx.get("h4_bias"),
        "h4_state": h4_ctx.get("h4_state"),
        "h4_adx_14": h4_ctx.get("h4_adx_14"),
        "h4_bb_pct_b": h4_ctx.get("h4_bb_pct_b"),
        "ib_high": round(float(sig.get("ib_high", 0.0)), digits),
        "ib_low": round(float(sig.get("ib_low", 0.0)), digits),
        "ib_range": round(float(sig.get("ib_range", 0.0)), digits),
        "vwap": round(float(sig.get("vwap", 0.0)), digits),
    }

    target_path.parent.mkdir(parents=True, exist_ok=True)
    with open(target_path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    _GER30_SHADOW_LOGGED_DATES.add((str(target_path.resolve()), berlin_date_str))
    return {"probed": True, "logged": True, "record": record}
