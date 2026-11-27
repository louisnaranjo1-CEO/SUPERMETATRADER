"""
backtest_engine.py — Motor de Backtesting Histórico Walk-Forward Real (MT5 Deriv)
Para SUPERMETATRADER (`d:\\SUPERMETATRADER`).

Evalúa cronológicamente vela a vela (sin look-ahead bias, descontando spread real de cada barra
y respetando lote mínimo 0.01 + colisión conservadora SL antes que TP) qué estrategias tienen
esperanza matemática POSITIVA neta en Forex (EURUSD, GBPUSD, USDJPY, USDCAD) para cuenta propia.
"""

from __future__ import annotations

from datetime import datetime, timezone
import math
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import MetaTrader5 as mt5
import numpy as np
import pandas as pd

from economic_calendar import get_dst_session_profile
from mt5_execution_engine import MT5ExecutionEngine

_NY_TZ = ZoneInfo("America/New_York")


# =====================================================================
# CARGA DE DATOS HISTÓRICOS REALES DE MT5 CON SPREAD POR BARRA
# =====================================================================

def fetch_mt5_history_with_spread(
    engine: MT5ExecutionEngine,
    symbol: str,
    timeframe: str = "M15",
    count: int = 10000,
) -> pd.DataFrame:
    """Descarga velas históricas reales de MT5 conservando `spread` entero en puntos y normalizando hora del servidor a UTC real."""
    engine.ensure_connected()
    tf_map = {
        "M1": mt5.TIMEFRAME_M1,
        "M5": mt5.TIMEFRAME_M5,
        "M15": mt5.TIMEFRAME_M15,
        "M30": mt5.TIMEFRAME_M30,
        "H1": mt5.TIMEFRAME_H1,
        "H4": mt5.TIMEFRAME_H4,
    }
    tf = tf_map.get(timeframe.upper(), mt5.TIMEFRAME_M15)
    resolved = engine.resolve_symbol(symbol)
    rates = mt5.copy_rates_from_pos(resolved, tf, 0, int(count))
    if rates is None or len(rates) == 0:
        return pd.DataFrame()
    df = pd.DataFrame(rates)
    srv_offset_h = 0
    try:
        if hasattr(engine, "get_server_time"):
            srv_dt = engine.get_server_time()
            utc_dt = datetime.now(timezone.utc).replace(tzinfo=None)
            diff_h = int(round((srv_dt - utc_dt).total_seconds() / 3600.0))
            if -12 <= diff_h <= 12:
                srv_offset_h = diff_h
    except Exception:
        srv_offset_h = 0
    df["time"] = pd.to_datetime(df["time"], unit="s", utc=True) - pd.Timedelta(hours=srv_offset_h)
    return df


# =====================================================================
# INDICADORES VECTORIZADOS (ZERO LOOK-AHEAD)
# =====================================================================

def _compute_atr(df: pd.DataFrame, period: int = 14) -> pd.Series:
    prev_close = df["close"].shift(1)
    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - prev_close).abs(),
            (df["low"] - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    return tr.rolling(period, min_periods=period).mean()


def _compute_adx(df: pd.DataFrame, period: int = 14) -> Tuple[pd.Series, pd.Series, pd.Series]:
    high = df["high"]
    low = df["low"]
    up_move = high.diff()
    down_move = -low.diff()

    plus_dm = up_move.where((up_move > down_move) & (up_move > 0), 0.0)
    minus_dm = down_move.where((down_move > up_move) & (down_move > 0), 0.0)
    atr = _compute_atr(df, period).replace(0.0, np.nan)

    plus_di = 100.0 * (plus_dm.ewm(alpha=1.0 / period, adjust=False).mean() / atr)
    minus_di = 100.0 * (minus_dm.ewm(alpha=1.0 / period, adjust=False).mean() / atr)
    dx = 100.0 * ((plus_di - minus_di).abs() / (plus_di + minus_di).replace(0.0, np.nan))
    adx = dx.ewm(alpha=1.0 / period, adjust=False).mean()
    return adx.fillna(0.0), plus_di.fillna(0.0), minus_di.fillna(0.0)


def _compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    delta = series.diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1.0 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / period, adjust=False).mean().replace(0.0, np.nan)
    rs = gain / loss
    return (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)


def _is_utc_hour_in_killzone(h_dec: float) -> bool:
    """
    Killzones Hora Venezuela (UTC-4) mapeadas a UTC (+4h):
    - Londres: 03:00-06:30 VNZ -> 07:00-10:30 UTC
    - Overlap NY/Lon: 08:00-11:30 VNZ -> 12:00-15:30 UTC
    - NY Tarde: 13:30-16:00 VNZ -> 17:30-20:00 UTC
    - Tokio: 20:00-23:30 VNZ -> 00:00-03:30 UTC
    """
    return (
        (7.0 <= h_dec < 10.5)
        or (12.0 <= h_dec < 15.5)
        or (17.5 <= h_dec < 20.0)
        or (0.0 <= h_dec < 3.5)
    )


def _extract_arrays(df: pd.DataFrame, point: float, default_spread_pts: float) -> Dict[str, np.ndarray]:
    n = len(df)
    return {
        "n": n,
        "times": df["time"].to_numpy(),
        "opens": df["open"].to_numpy(dtype=np.float64),
        "highs": df["high"].to_numpy(dtype=np.float64),
        "lows": df["low"].to_numpy(dtype=np.float64),
        "closes": df["close"].to_numpy(dtype=np.float64),
        "spreads": (
            df["spread"].to_numpy(dtype=np.float64) * point
            if "spread" in df.columns
            else np.full(n, default_spread_pts * point, dtype=np.float64)
        ),
    }


# =====================================================================
# SIMULADOR DE EJECUCIÓN CONSERVADORA BARRA A BARRA (O(K) SOBRE NUMPY)
# =====================================================================

def _simulate_single_trade(
    arr: Dict[str, np.ndarray],
    signal_idx: int,
    side: str,
    entry_price: float,
    sl: float,
    tp: float,
    point: float,
    default_spread_pts: float,
    order_mode: str = "MARKET",
    be_trigger_r: Optional[float] = 1.0,
    trailing_start_r: Optional[float] = 1.8,
    limit_expire_bars: int = 16,
    max_hold_bars: int = 64,
    slippage_price: float = 0.0,
) -> Optional[Dict[str, Any]]:
    """
    Simula una operación realista barra a barra desde `signal_idx + 1`:
    - Velas MT5 son precios BID.
    - Para BUY: entra al ASK (Bid + spread + slippage), sale/SL/TP al BID.
    - Para SELL: entra al BID - slippage, sale/SL/TP al ASK (Bid + spread).
    - Regla conservadora: si una misma barra toca SL y TP, asume SL primero.
    """
    is_buy = side == "BUY"
    risk_dist = abs(entry_price - sl)
    if risk_dist <= 1e-9:
        return None

    n = int(arr["n"])
    times = arr["times"]
    opens = arr["opens"]
    highs = arr["highs"]
    lows = arr["lows"]
    closes = arr["closes"]
    spreads = arr["spreads"]

    start_bar = signal_idx + 1
    if start_bar >= n:
        return None

    filled = order_mode.upper() == "MARKET"
    actual_entry = entry_price
    fill_bar = start_bar

    if filled:
        sp0 = max(default_spread_pts * point * 0.5, float(spreads[start_bar]))
        quoted_fill = (opens[start_bar] + sp0) if is_buy else opens[start_bar]
        slip = abs(float(slippage_price))
        tp_dist = abs(tp - entry_price) if is_buy else abs(entry_price - tp)
        if is_buy:
            sl = quoted_fill - risk_dist
            tp = quoted_fill + tp_dist
            actual_entry = min(quoted_fill + slip, tp - point)
        else:
            sl = quoted_fill + risk_dist
            tp = quoted_fill - tp_dist
            actual_entry = max(quoted_fill - slip, tp + point)
    else:
        limit_end = min(n, start_bar + limit_expire_bars)
        filled_bar = -1
        for k in range(start_bar, limit_end):
            sp = max(0.0, float(spreads[k]))
            if is_buy:
                if (lows[k] + sp) <= entry_price:
                    if highs[k] >= tp and opens[k] > entry_price:
                        return None
                    filled = True
                    filled_bar = k
                    actual_entry = entry_price
                    break
                if highs[k] >= tp:
                    return None
            else:
                if highs[k] >= entry_price:
                    if (lows[k] + sp) <= tp and opens[k] < entry_price:
                        return None
                    filled = True
                    filled_bar = k
                    actual_entry = entry_price
                    break
                if (lows[k] + sp) <= tp:
                    return None
        if not filled:
            return None
        fill_bar = filled_bar

    cur_sl = sl
    is_at_be = False
    end_bar = min(n, fill_bar + max_hold_bars)

    for k in range(fill_bar, end_bar):
        sp = max(0.0, float(spreads[k]))
        b_high = highs[k]
        b_low = lows[k]

        if is_buy:
            if b_low <= cur_sl:
                r_res = (cur_sl - actual_entry) / risk_dist
                return {"exit_bar": k, "exit_time": times[k], "r_multiple": r_res, "reason": "BE" if is_at_be and r_res >= 0 else ("TRAIL" if is_at_be else "SL"), "fill_bar": fill_bar}
            if b_high >= tp:
                r_res = (tp - actual_entry) / risk_dist
                return {"exit_bar": k, "exit_time": times[k], "r_multiple": r_res, "reason": "TP", "fill_bar": fill_bar}

            fav_r = (b_high - actual_entry) / risk_dist
            if be_trigger_r is not None and not is_at_be and fav_r >= be_trigger_r:
                cur_sl = max(cur_sl, actual_entry + sp * 0.5)
                is_at_be = True
            if trailing_start_r is not None and is_at_be and fav_r >= trailing_start_r:
                trail_sl = actual_entry + (b_high - actual_entry) * 0.5
                cur_sl = max(cur_sl, trail_sl)
        else:
            ask_high = b_high + sp
            ask_low = b_low + sp
            if ask_high >= cur_sl:
                r_res = (actual_entry - cur_sl) / risk_dist
                return {"exit_bar": k, "exit_time": times[k], "r_multiple": r_res, "reason": "BE" if is_at_be and r_res >= 0 else ("TRAIL" if is_at_be else "SL"), "fill_bar": fill_bar}
            if ask_low <= tp:
                r_res = (actual_entry - tp) / risk_dist
                return {"exit_bar": k, "exit_time": times[k], "r_multiple": r_res, "reason": "TP", "fill_bar": fill_bar}

            fav_r = (actual_entry - ask_low) / risk_dist
            if be_trigger_r is not None and not is_at_be and fav_r >= be_trigger_r:
                cur_sl = min(cur_sl, actual_entry - sp * 0.5)
                is_at_be = True
            if trailing_start_r is not None and is_at_be and fav_r >= trailing_start_r:
                trail_sl = actual_entry - (actual_entry - ask_low) * 0.5
                cur_sl = min(cur_sl, trail_sl)

    last_sp = max(0.0, float(spreads[end_bar - 1]))
    final_exit = closes[end_bar - 1] if is_buy else (closes[end_bar - 1] + last_sp)
    r_res = ((final_exit - actual_entry) / risk_dist) if is_buy else ((actual_entry - final_exit) / risk_dist)
    return {"exit_bar": end_bar - 1, "exit_time": times[end_bar - 1], "r_multiple": r_res, "reason": "TIME", "fill_bar": fill_bar}


# =====================================================================
# GENERADORES DE SEÑALES ESTRATÉGICAS (SIN LOOK-AHEAD, O(N) RÁPIDOS)
# =====================================================================

def _generate_trades_orb_m5(
    df_m5: pd.DataFrame,
    specs: Dict[str, Any],
    allow_t60_reset: bool = True,
    order_mode: str = "LIMIT",
    be_trigger_r: Optional[float] = 1.0,
    trailing_start_r: Optional[float] = 1.8,
    rr_target: float = 2.0,
    min_sl_pips: float = 8.0,
    open_hours_only: Optional[set] = None,
    dst_open_only: bool = False,
    slippage_pips: float = 0.0,
) -> List[Dict[str, Any]]:
    """Reproduce fielmente el modelo ORB M5 (soporta sesiones DST dinámicas y calibración de slippage)."""
    if len(df_m5) < 350:
        return []

    df = df_m5.copy().reset_index(drop=True)
    df["atr"] = _compute_atr(df, 14).bfill()
    df["ema300"] = df["close"].ewm(span=300, adjust=False).mean()
    df["date"] = df["time"].dt.date

    tp_bar = (df["high"] + df["low"] + df["close"]) / 3.0
    vol = df["tick_volume"].clip(lower=1.0)
    df["vwap"] = (tp_bar * vol).groupby(df["date"]).cumsum() / vol.groupby(df["date"]).cumsum()

    pip_size = float(specs["pip_size"])
    point = float(specs["point"])
    def_spread = float(specs["spread_points"])
    min_dist = max(pip_size * min_sl_pips, (float(specs["stops_level"]) + def_spread * 2.0 + 20.0) * point)
    slip_px = abs(float(slippage_pips)) * pip_size

    arr = _extract_arrays(df, point, def_spread)
    atrs = df["atr"].to_numpy(dtype=np.float64)
    vwaps = df["vwap"].to_numpy(dtype=np.float64)
    ema300s = df["ema300"].to_numpy(dtype=np.float64)
    dates = df["date"].to_numpy()
    hours = df["time"].dt.hour.to_numpy(dtype=np.int32)
    h_decs = (df["time"].dt.hour + df["time"].dt.minute / 60.0).to_numpy(dtype=np.float64)

    # Pre-indexar inicio de cada fecha + primer bloque de apertura disponible sin O(N^2)
    day_starts: Dict[Any, int] = {}
    day_anchor: Dict[Tuple[Any, int], int] = {}
    dst_open_by_date: Dict[Any, set] = {}
    dst_anchor_by_date: Dict[Any, Tuple[int, ...]] = {}
    for idx_i in range(len(df)):
        d = dates[idx_i]
        if d not in day_starts:
            day_starts[d] = idx_i
            if dst_open_only:
                noon_u = datetime(d.year, d.month, d.day, 12, 0, tzinfo=timezone.utc)
                d_prof = get_dst_session_profile(noon_u)
                dst_open_by_date[d] = set(d_prof["open_hours_utc"])
                dst_anchor_by_date[d] = tuple(d_prof["anchor_hours_utc"])
        h = int(hours[idx_i])
        if h in (13, 14, 7, 8, 6, 0) and (d, h) not in day_anchor:
            day_anchor[(d, h)] = idx_i

    trades: List[Dict[str, Any]] = []
    cooldown_until_idx = 310

    for i in range(310, len(df) - 30):
        if i < cooldown_until_idx:
            continue
        d = dates[i]
        if dst_open_only:
            if int(hours[i]) not in dst_open_by_date[d]:
                continue
        elif open_hours_only is not None:
            if int(hours[i]) not in open_hours_only:
                continue
        elif not _is_utc_hour_in_killzone(float(h_decs[i])):
            continue

        d_start = day_starts[d]
        if (i - d_start + 1) < 15:
            continue

        anchor_idx = d_start
        anchor_order = dst_anchor_by_date[d] if dst_open_only else (13, 14, 7, 8, 0)
        for th in anchor_order:
            cand = day_anchor.get((d, th))
            if cand is not None and (i - cand) >= 4:
                anchor_idx = cand
                break

        or_high = float(np.max(arr["highs"][anchor_idx : anchor_idx + 3]))
        or_low = float(np.min(arr["lows"][anchor_idx : anchor_idx + 3]))
        or_mid = (or_high + or_low) / 2.0
        or_range = max(or_high - or_low, 1e-9)

        last_close = float(arr["closes"][i])
        if allow_t60_reset and abs(last_close - or_mid) > (or_range * 3.5) and (i - d_start + 1) >= 12:
            ra = i - 11
            or_high = float(np.max(arr["highs"][ra : ra + 3]))
            or_low = float(np.min(arr["lows"][ra : ra + 3]))
            or_mid = (or_high + or_low) / 2.0
            or_range = max(or_high - or_low, 1e-9)
            after_start = ra + 3
        else:
            after_start = anchor_idx + 3

        if (i - after_start + 1) < 2:
            continue

        prev_c = float(arr["closes"][i - 1])
        is_fresh_long = (last_close > or_high) and (prev_c <= or_high)
        is_fresh_short = (last_close < or_low) and (prev_c >= or_low)
        if not (is_fresh_long or is_fresh_short):
            continue

        side = "BUY" if is_fresh_long else "SELL"
        if not allow_t60_reset:
            if side == "BUY" and not (last_close > vwaps[i] and last_close > ema300s[i]):
                continue
            if side == "SELL" and not (last_close < vwaps[i] and last_close < ema300s[i]):
                continue

        atr = float(atrs[i])
        eff_min = max(atr * 1.2, min_dist)

        if side == "BUY":
            sl = or_mid
            if (last_close - sl) < eff_min:
                sl = last_close - eff_min
            raw_risk = abs(last_close - sl)
            entry = (last_close - max(raw_risk * 0.35, eff_min * 0.30)) if order_mode == "LIMIT" else last_close
            r_dist = max(abs(entry - sl), eff_min * 0.6)
            sl = entry - r_dist
            tp = entry + r_dist * rr_target
        else:
            sl = or_mid
            if (sl - last_close) < eff_min:
                sl = last_close + eff_min
            raw_risk = abs(sl - last_close)
            entry = (last_close + max(raw_risk * 0.35, eff_min * 0.30)) if order_mode == "LIMIT" else last_close
            r_dist = max(abs(sl - entry), eff_min * 0.6)
            sl = entry + r_dist
            tp = entry - r_dist * rr_target

        res = _simulate_single_trade(
            arr=arr,
            signal_idx=i,
            side=side,
            entry_price=entry,
            sl=sl,
            tp=tp,
            point=point,
            default_spread_pts=def_spread,
            order_mode=order_mode,
            be_trigger_r=be_trigger_r,
            trailing_start_r=trailing_start_r,
            limit_expire_bars=24,
            max_hold_bars=36,
            slippage_price=slip_px if order_mode.upper() == "MARKET" else 0.0,
        )
        if res is not None:
            res["symbol"] = specs["symbol"]
            res["side"] = side
            res["signal_time"] = arr["times"][i]
            res["sl_pips"] = round(abs(entry - sl) / pip_size, 1)
            res["strategy"] = "DST_ORB" if dst_open_only else "ORB"
            trades.append(res)
            cooldown_until_idx = int(res["exit_bar"]) + 6

    return trades


def _generate_trades_vwap_range_mr(
    df_m5: pd.DataFrame,
    specs: Dict[str, Any],
    min_sl_pips: float = 12.0,
    adx_max: float = 20.0,
    bb_std: float = 1.8,
    rsi_low: float = 35.0,
    rsi_high: float = 65.0,
    max_bb_width_pct: float = 0.45,
    min_vwap_atr: float = 0.6,
    min_rr: float = 0.9,
    max_rr: float = 1.6,
    slippage_pips: float = 0.0,
) -> List[Dict[str, Any]]:
    """
    Motor Complementario Rango/Lateral (VWAP Mean Reversion, M5):
    Opera exclusivamente FUERA de las aperturas DST y FUERA del rollover Deriv (21-23 UTC),
    cuando el mercado está en rango limpio (ADX < 20, BB Width <= 0.45%, sin pico ATR)
    y confirma reversión tras tocar banda Bollinger 1.8σ + RSI(14) extremo con target al Session VWAP.
    """
    if len(df_m5) < 120:
        return []

    df = df_m5.copy().reset_index(drop=True)
    df["atr"] = _compute_atr(df, 14).bfill()
    df["atr_ma20"] = df["atr"].rolling(20, min_periods=10).mean().bfill()
    adx_s, _, _ = _compute_adx(df, 14)
    df["adx"] = adx_s
    df["rsi"] = _compute_rsi(df["close"], 14)
    sma20 = df["close"].rolling(20, min_periods=20).mean()
    std20 = df["close"].rolling(20, min_periods=20).std(ddof=0)
    df["bb_u"] = sma20 + bb_std * std20
    df["bb_l"] = sma20 - bb_std * std20
    df["bb_width_pct"] = ((4.0 * std20) / sma20.replace(0.0, np.nan)) * 100.0
    df["date"] = df["time"].dt.date

    tp_bar = (df["high"] + df["low"] + df["close"]) / 3.0
    vol = df["tick_volume"].clip(lower=1.0)
    df["vwap"] = (tp_bar * vol).groupby(df["date"]).cumsum() / vol.groupby(df["date"]).cumsum()

    pip_size = float(specs["pip_size"])
    point = float(specs["point"])
    def_spread = float(specs["spread_points"])
    min_dist = max(pip_size * min_sl_pips, (float(specs["stops_level"]) + def_spread * 2.0 + 20.0) * point)
    slip_px = abs(float(slippage_pips)) * pip_size

    arr = _extract_arrays(df, point, def_spread)
    atrs = df["atr"].to_numpy(dtype=np.float64)
    atr_ma20s = df["atr_ma20"].to_numpy(dtype=np.float64)
    adxs = df["adx"].to_numpy(dtype=np.float64)
    rsis = df["rsi"].to_numpy(dtype=np.float64)
    bb_us = df["bb_u"].to_numpy(dtype=np.float64)
    bb_ls = df["bb_l"].to_numpy(dtype=np.float64)
    bb_ws = df["bb_width_pct"].to_numpy(dtype=np.float64)
    vwaps = df["vwap"].to_numpy(dtype=np.float64)
    dates = df["date"].to_numpy()
    hours = df["time"].dt.hour.to_numpy(dtype=np.int32)

    day_starts: Dict[Any, int] = {}
    dst_blocked_by_date: Dict[Any, set] = {}
    for idx_i in range(len(df)):
        d = dates[idx_i]
        if d not in day_starts:
            day_starts[d] = idx_i
            noon_u = datetime(d.year, d.month, d.day, 12, 0, tzinfo=timezone.utc)
            d_prof = get_dst_session_profile(noon_u)
            dst_blocked_by_date[d] = (
                set(d_prof["open_hours_utc"])
                | set(d_prof["pre_open_block_hours_utc"])
                | {21, 22, 23}
            )

    trades: List[Dict[str, Any]] = []
    cooldown_until_idx = 60

    for i in range(60, len(df) - 30):
        if i < cooldown_until_idx:
            continue

        h = int(hours[i])
        d = dates[i]
        if h in dst_blocked_by_date[d]:
            continue
        if (i - day_starts[d] + 1) < 15:
            continue

        adx_val = float(adxs[i])
        bb_w = float(bb_ws[i])
        atr = float(atrs[i])
        atr_ma = float(atr_ma20s[i])
        if np.isnan(bb_w) or adx_val >= adx_max or bb_w > max_bb_width_pct or (atr_ma > 0 and atr >= atr_ma * 1.8):
            continue

        c_prev = float(arr["closes"][i - 1])
        h_prev = float(arr["highs"][i - 1])
        l_prev = float(arr["lows"][i - 1])
        rsi_prev = float(rsis[i - 1])
        bbu_prev = float(bb_us[i - 1])
        bbl_prev = float(bb_ls[i - 1])

        o_cur = float(arr["opens"][i])
        c_cur = float(arr["closes"][i])
        h_cur = float(arr["highs"][i])
        l_cur = float(arr["lows"][i])
        bbu_cur = float(bb_us[i])
        bbl_cur = float(bb_ls[i])
        vwap_cur = float(vwaps[i])

        if np.isnan(bbl_prev) or np.isnan(bbl_cur):
            continue

        long_sig = (
            (l_prev <= bbl_prev or c_prev <= bbl_prev)
            and (rsi_prev <= rsi_low)
            and (c_cur > o_cur)
            and (c_cur > bbl_cur)
            and ((vwap_cur - c_cur) >= (min_vwap_atr * atr))
        )
        short_sig = (
            (h_prev >= bbu_prev or c_prev >= bbu_prev)
            and (rsi_prev >= rsi_high)
            and (c_cur < o_cur)
            and (c_cur < bbu_cur)
            and ((c_cur - vwap_cur) >= (min_vwap_atr * atr))
        )
        if not (long_sig or short_sig):
            continue

        side = "BUY" if long_sig else "SELL"
        eff_min = max(atr * 1.2, min_dist)
        if side == "BUY":
            raw_sl = min(l_prev, l_cur) - 0.3 * atr
            r_dist = max(c_cur - raw_sl, eff_min)
            sl = c_cur - r_dist
        else:
            raw_sl = max(h_prev, h_cur) + 0.3 * atr
            r_dist = max(raw_sl - c_cur, eff_min)
            sl = c_cur + r_dist

        rr_to_vwap = abs(vwap_cur - c_cur) / max(r_dist, 1e-9)
        if rr_to_vwap < min_rr:
            continue
        eff_rr = min(rr_to_vwap, max_rr)
        tp = (c_cur + r_dist * eff_rr) if side == "BUY" else (c_cur - r_dist * eff_rr)

        res = _simulate_single_trade(
            arr=arr,
            signal_idx=i,
            side=side,
            entry_price=c_cur,
            sl=sl,
            tp=tp,
            point=point,
            default_spread_pts=def_spread,
            order_mode="MARKET",
            be_trigger_r=None,
            trailing_start_r=None,
            limit_expire_bars=12,
            max_hold_bars=36,
            slippage_price=slip_px,
        )
        if res is not None:
            res["symbol"] = specs["symbol"]
            res["side"] = side
            res["signal_time"] = arr["times"][i]
            res["sl_pips"] = round(r_dist / pip_size, 1)
            res["strategy"] = "VWAP_RANGE_MR"
            trades.append(res)
            cooldown_until_idx = int(res["exit_bar"]) + 4

    return trades


def _generate_trades_forex_mtf_pullback(
    df_m15: pd.DataFrame,
    df_h1: pd.DataFrame,
    specs: Dict[str, Any],
    order_mode: str = "MARKET",
    be_trigger_r: Optional[float] = None,
    trailing_start_r: Optional[float] = None,
    rr_target: float = 2.0,
    min_adx: float = 20.0,
    atr_sl_mult: float = 1.6,
) -> List[Dict[str, Any]]:
    """Estrategia Institucional Nativa de Forex (M15 + Tendencia H1 cerrada)."""
    if len(df_m15) < 300 or len(df_h1) < 80:
        return []

    m15 = df_m15.copy().reset_index(drop=True)
    h1 = df_h1.copy().reset_index(drop=True)

    h1["h1_ema50"] = h1["close"].ewm(span=50, adjust=False).mean()
    h1["h1_bull"] = (h1["close"] > h1["h1_ema50"]) & (h1["h1_ema50"] > h1["h1_ema50"].shift(3))
    h1["h1_bear"] = (h1["close"] < h1["h1_ema50"]) & (h1["h1_ema50"] < h1["h1_ema50"].shift(3))
    h1_closed = h1[["time", "h1_bull", "h1_bear"]].copy()
    h1_closed["time"] = h1_closed["time"] + pd.Timedelta(hours=1)

    m15 = pd.merge_asof(m15.sort_values("time"), h1_closed.sort_values("time"), on="time", direction="backward")
    m15["ema21"] = m15["close"].ewm(span=21, adjust=False).mean()
    m15["ema55"] = m15["close"].ewm(span=55, adjust=False).mean()
    m15["atr"] = _compute_atr(m15, 14).bfill()
    adx, pdi, ndi = _compute_adx(m15, 14)
    m15["adx"] = adx
    m15["pdi"] = pdi
    m15["ndi"] = ndi
    m15["rsi"] = _compute_rsi(m15["close"], 14)

    pip_size = float(specs["pip_size"])
    point = float(specs["point"])
    def_spread = float(specs["spread_points"])

    arr = _extract_arrays(m15, point, def_spread)
    atrs = m15["atr"].to_numpy(dtype=np.float64)
    ema21s = m15["ema21"].to_numpy(dtype=np.float64)
    ema55s = m15["ema55"].to_numpy(dtype=np.float64)
    adxs = m15["adx"].to_numpy(dtype=np.float64)
    pdis = m15["pdi"].to_numpy(dtype=np.float64)
    ndis = m15["ndi"].to_numpy(dtype=np.float64)
    rsis = m15["rsi"].to_numpy(dtype=np.float64)
    h1_bulls = m15["h1_bull"].fillna(False).to_numpy(dtype=bool)
    h1_bears = m15["h1_bear"].fillna(False).to_numpy(dtype=bool)
    h_decs = (m15["time"].dt.hour + m15["time"].dt.minute / 60.0).to_numpy(dtype=np.float64)

    trades: List[Dict[str, Any]] = []
    cooldown_until_idx = 220

    for i in range(220, len(m15) - 30):
        if i < cooldown_until_idx:
            continue
        h_dec = float(h_decs[i])
        if not (7.0 <= h_dec < 16.5):
            continue
        if adxs[i] < min_adx or atrs[i] <= 0:
            continue

        atr = float(atrs[i])
        c = float(arr["closes"][i])
        o = float(arr["opens"][i])
        e21 = float(ema21s[i])
        e55 = float(ema55s[i])
        rsi = float(rsis[i])

        bull_setup = (
            bool(h1_bulls[i])
            and e21 > e55
            and pdis[i] > ndis[i]
            and (arr["lows"][i] <= e21 + atr * 0.25 or arr["lows"][i - 1] <= ema21s[i - 1] + atr * 0.25)
            and c > o
            and c > e21
            and 40.0 <= rsi <= 68.0
        )
        bear_setup = (
            bool(h1_bears[i])
            and e21 < e55
            and ndis[i] > pdis[i]
            and (arr["highs"][i] >= e21 - atr * 0.25 or arr["highs"][i - 1] >= ema21s[i - 1] - atr * 0.25)
            and c < o
            and c < e21
            and 32.0 <= rsi <= 60.0
        )

        if not (bull_setup or bear_setup):
            continue

        side = "BUY" if bull_setup else "SELL"
        min_sl_dist = max(atr * atr_sl_mult, pip_size * 14.0)

        if side == "BUY":
            swing_sl = float(np.min(arr["lows"][i - 6 : i + 1])) - atr * 0.30
            sl = min(swing_sl, c - min_sl_dist)
            raw_dist = abs(c - sl)
            entry = (c - raw_dist * 0.25) if order_mode == "LIMIT" else c
            r_dist = max(abs(entry - sl), min_sl_dist * 0.75)
            sl = entry - r_dist
            tp = entry + r_dist * rr_target
        else:
            swing_sl = float(np.max(arr["highs"][i - 6 : i + 1])) + atr * 0.30
            sl = max(swing_sl, c + min_sl_dist)
            raw_dist = abs(sl - c)
            entry = (c + raw_dist * 0.25) if order_mode == "LIMIT" else c
            r_dist = max(abs(sl - entry), min_sl_dist * 0.75)
            sl = entry + r_dist
            tp = entry - r_dist * rr_target

        res = _simulate_single_trade(
            arr=arr,
            signal_idx=i,
            side=side,
            entry_price=entry,
            sl=sl,
            tp=tp,
            point=point,
            default_spread_pts=def_spread,
            order_mode=order_mode,
            be_trigger_r=be_trigger_r,
            trailing_start_r=trailing_start_r,
            limit_expire_bars=8,
            max_hold_bars=48,
        )
        if res is not None:
            res["symbol"] = specs["symbol"]
            res["side"] = side
            res["signal_time"] = arr["times"][i]
            res["sl_pips"] = round(abs(entry - sl) / pip_size, 1)
            trades.append(res)
            cooldown_until_idx = int(res["exit_bar"]) + 2

    return trades


def _generate_trades_session_open_orb_m15(
    df_m15: pd.DataFrame,
    specs: Dict[str, Any],
    valid_hours: Optional[set] = None,
    be_trigger_r: Optional[float] = None,
    trailing_start_r: Optional[float] = None,
    rr_target: float = 2.0,
    min_sl_pips: float = 12.0,
    max_hold_bars: int = 48,
) -> List[Dict[str, Any]]:
    """Estrategia ORB estricta de Apertura de Sesión sobre M15 (cubre ~5 meses reales)."""
    if len(df_m15) < 250:
        return []
    allowed = valid_hours or {1, 2, 7, 8, 13, 14}
    df = df_m15.copy().reset_index(drop=True)
    df["atr"] = _compute_atr(df, 14).bfill()
    df["ema200"] = df["close"].ewm(span=200, adjust=False).mean()
    df["date"] = df["time"].dt.date

    tp_bar = (df["high"] + df["low"] + df["close"]) / 3.0
    vol = df["tick_volume"].clip(lower=1.0)
    df["vwap"] = (tp_bar * vol).groupby(df["date"]).cumsum() / vol.groupby(df["date"]).cumsum()

    pip_size = float(specs["pip_size"])
    point = float(specs["point"])
    def_spread = float(specs["spread_points"])
    min_dist = max(pip_size * min_sl_pips, (float(specs["stops_level"]) + def_spread * 2.0 + 20.0) * point)

    arr = _extract_arrays(df, point, def_spread)
    atrs = df["atr"].to_numpy(dtype=np.float64)
    vwaps = df["vwap"].to_numpy(dtype=np.float64)
    ema200s = df["ema200"].to_numpy(dtype=np.float64)
    dates = df["date"].to_numpy()
    hours = df["time"].dt.hour.to_numpy(dtype=np.int32)

    day_anchor: Dict[Tuple[Any, int], int] = {}
    for idx_i in range(len(df)):
        h = int(hours[idx_i])
        if h in (0, 7, 13):
            key = (dates[idx_i], h)
            if key not in day_anchor:
                day_anchor[key] = idx_i

    trades: List[Dict[str, Any]] = []
    cooldown = 210
    for i in range(210, len(df) - 30):
        if i < cooldown:
            continue
        h = int(hours[i])
        if h not in allowed:
            continue
        sess_h = 7 if (7 <= h <= 10) else (13 if (13 <= h <= 16) else 0)
        anc = day_anchor.get((dates[i], sess_h))
        if anc is None or (i - anc) < 2:
            continue

        or_h = float(np.max(arr["highs"][anc : anc + 2]))
        or_l = float(np.min(arr["lows"][anc : anc + 2]))
        or_mid = (or_h + or_l) / 2.0
        c = float(arr["closes"][i])
        prev_c = float(arr["closes"][i - 1])

        long_sig = (c > or_h) and (prev_c <= or_h)
        short_sig = (c < or_l) and (prev_c >= or_l)
        if not (long_sig or short_sig):
            continue

        side = "BUY" if long_sig else "SELL"
        if side == "BUY" and not (c > vwaps[i] and c > ema200s[i]):
            continue
        if side == "SELL" and not (c < vwaps[i] and c < ema200s[i]):
            continue

        atr = float(atrs[i])
        eff_min = max(atr * 1.2, min_dist)
        if side == "BUY":
            sl = min(or_mid, c - eff_min)
            r_d = abs(c - sl)
            tp = c + r_d * rr_target
        else:
            sl = max(or_mid, c + eff_min)
            r_d = abs(sl - c)
            tp = c - r_d * rr_target
        if (r_d / pip_size) > 40.0:
            continue

        res = _simulate_single_trade(
            arr=arr,
            signal_idx=i,
            side=side,
            entry_price=c,
            sl=sl,
            tp=tp,
            point=point,
            default_spread_pts=def_spread,
            order_mode="MARKET",
            be_trigger_r=be_trigger_r,
            trailing_start_r=trailing_start_r,
            max_hold_bars=max_hold_bars,
        )
        if res is not None:
            res["symbol"] = specs["symbol"]
            res["side"] = side
            res["signal_time"] = arr["times"][i]
            res["sl_pips"] = round(r_d / pip_size, 1)
            trades.append(res)
            cooldown = int(res["exit_bar"]) + 1

    return trades


def apply_max_concurrent(trades: List[Dict[str, Any]], max_open: int = 2) -> List[Dict[str, Any]]:
    """Aplica tope realista de operaciones simultáneas (e.g. max_positions=2)."""
    ordered = sorted(trades, key=lambda x: x["signal_time"])
    active_exits: List[Any] = []
    kept: List[Dict[str, Any]] = []
    for t in ordered:
        st = pd.Timestamp(t["signal_time"])
        et = pd.Timestamp(t["exit_time"])
        active_exits = [x for x in active_exits if x > st]
        if len(active_exits) < max_open:
            kept.append(t)
            active_exits.append(et)
    return kept


def _generate_trades_asian_liquidity_sweep(
    df_m15: pd.DataFrame,
    specs: Dict[str, Any],
    be_trigger_r: Optional[float] = None,
    rr_target: float = 2.0,
) -> List[Dict[str, Any]]:
    """Estrategia Institucional Forex: Barrido de Liquidez del Rango Asiático (Asian Sweep)."""
    if len(df_m15) < 200:
        return []

    m15 = df_m15.copy().reset_index(drop=True)
    m15["atr"] = _compute_atr(m15, 14).bfill()
    m15["date"] = m15["time"].dt.date
    m15["hour"] = m15["time"].dt.hour

    pip_size = float(specs["pip_size"])
    point = float(specs["point"])
    def_spread = float(specs["spread_points"])
    arr = _extract_arrays(m15, point, def_spread)

    atrs = m15["atr"].to_numpy(dtype=np.float64)
    hours = m15["hour"].to_numpy(dtype=np.int32)
    dates = m15["date"].to_numpy()

    trades: List[Dict[str, Any]] = []

    for d, idx_list in m15.groupby("date", sort=False).groups.items():
        idxs = list(idx_list)
        asian_idxs = [k for k in idxs if hours[k] < 7]
        if len(asian_idxs) < 16:
            continue
        a_high = float(np.max(arr["highs"][asian_idxs]))
        a_low = float(np.min(arr["lows"][asian_idxs]))
        a_range_pips = (a_high - a_low) / pip_size
        if not (12.0 <= a_range_pips <= 55.0):
            continue

        for k in idxs:
            if not (7 <= hours[k] < 14) or k >= len(m15) - 30:
                continue
            atr = float(atrs[k])
            c = float(arr["closes"][k])
            o = float(arr["opens"][k])
            h = float(arr["highs"][k])
            l = float(arr["lows"][k])

            sweep_high = (h > a_high + pip_size * 2.0) and (c < a_high) and (c < o)
            sweep_low = (l < a_low - pip_size * 2.0) and (c > a_low) and (c > o)
            if not (sweep_high or sweep_low):
                continue

            if sweep_low:
                side = "BUY"
                sl = min(l - atr * 0.35, c - max(atr * 1.2, pip_size * 12.0))
                r_dist = abs(c - sl)
                tp = c + r_dist * rr_target
            else:
                side = "SELL"
                sl = max(h + atr * 0.35, c + max(atr * 1.2, pip_size * 12.0))
                r_dist = abs(sl - c)
                tp = c - r_dist * rr_target

            if r_dist / pip_size > 40.0:
                continue

            res = _simulate_single_trade(
                arr=arr,
                signal_idx=int(k),
                side=side,
                entry_price=c,
                sl=sl,
                tp=tp,
                point=point,
                default_spread_pts=def_spread,
                order_mode="MARKET",
                be_trigger_r=be_trigger_r,
                trailing_start_r=None,
                max_hold_bars=40,
            )
            if res is not None:
                res["symbol"] = specs["symbol"]
                res["side"] = side
                res["signal_time"] = arr["times"][k]
                res["sl_pips"] = round(r_dist / pip_size, 1)
                trades.append(res)
                break

    return trades


# =====================================================================
# EVALUADOR DE MÉTRICAS DE PORTAFOLIO & BENCHMARK COMPARATIVO
# =====================================================================

def apply_prop_firm_daily_guard(
    trades: List[Dict[str, Any]],
    max_trades_day: int = 4,
    max_losses_day: int = 3,
    daily_loss_limit_pct: float = 2.0,
    risk_pct: float = 0.5,
) -> List[Dict[str, Any]]:
    """Aplica candados diarios Prop Firm (máx trades/día, máx SLs/día y disyuntor -2.0% diario)."""
    ordered = sorted(trades, key=lambda x: pd.Timestamp(x["signal_time"]))
    kept: List[Dict[str, Any]] = []
    day_cnt: Dict[Any, int] = {}
    day_sl: Dict[Any, int] = {}
    day_r: Dict[Any, float] = {}
    max_neg_r = -(daily_loss_limit_pct / max(risk_pct, 0.1))
    for t in ordered:
        d = pd.Timestamp(t["signal_time"]).date()
        if day_cnt.get(d, 0) >= max_trades_day:
            continue
        if day_sl.get(d, 0) >= max_losses_day:
            continue
        if day_r.get(d, 0.0) <= max_neg_r:
            continue
        kept.append(t)
        day_cnt[d] = day_cnt.get(d, 0) + 1
        r_val = float(t["r_multiple"])
        day_r[d] = day_r.get(d, 0.0) + r_val
        if r_val < -0.05:
            day_sl[d] = day_sl.get(d, 0) + 1
    return kept


def evaluate_trade_list(
    trades: List[Dict[str, Any]],
    initial_balance: float = 15000.0,
    risk_pct: float = 0.5,
    commission_per_lot_rt_usd: Optional[float] = None,
) -> Dict[str, Any]:
    """Calcula métricas institucionales (Expectancy R, PF, Max DD%, Sharpe, Capital Final) descontando comisión real."""
    if not trades:
        return {
            "trades": 0,
            "win_rate_pct": 0.0,
            "be_rate_pct": 0.0,
            "profit_factor": 0.0,
            "expectancy_r": 0.0,
            "total_r": 0.0,
            "max_drawdown_pct": 0.0,
            "max_losing_streak": 0,
            "sharpe": 0.0,
            "final_balance_usd": round(initial_balance, 2),
            "return_pct": 0.0,
            "avg_sl_pips": 0.0,
        }

    comm_rt = (
        float(commission_per_lot_rt_usd)
        if commission_per_lot_rt_usd is not None
        else (3.0 if initial_balance >= 2500.0 else 0.0)
    )
    ordered = sorted(trades, key=lambda x: pd.Timestamp(x["signal_time"]))

    bal = float(initial_balance)
    peak = bal
    max_dd = 0.0
    cur_loss_streak = 0
    max_loss_streak = 0
    r_vals: List[float] = []

    for t in ordered:
        raw_r = float(t["r_multiple"])
        sym = str(t.get("symbol", "EURUSD"))
        is_micro = sym.upper().endswith("MICRO")
        core_sym = sym[:-5] if is_micro else sym
        sl_pips = max(float(t.get("sl_pips", 12.0)), 1.0)
        pip_val_001 = 0.10 if core_sym.upper().endswith("USD") else 0.065
        pip_val_min = (pip_val_001 * 0.10) if is_micro else pip_val_001
        min_lot_risk_usd = sl_pips * pip_val_min
        desired_risk = bal * (risk_pct / 100.0)
        actual_risk = min(bal * 0.075, max(desired_risk, min_lot_risk_usd)) if bal < 500.0 else desired_risk

        comm_r = 0.0
        if comm_rt > 0.0 and actual_risk > 0.0:
            pv_lot = 10.0 if core_sym.upper().endswith("USD") else (6.3 if "JPY" in core_sym.upper() else 7.0)
            lots = max(0.01, actual_risk / (sl_pips * pv_lot))
            comm_usd = lots * comm_rt
            comm_r = comm_usd / actual_risk

        r = raw_r - comm_r
        r_vals.append(r)

        pnl = actual_risk * r
        bal = max(0.0, bal + pnl)
        if bal > peak:
            peak = bal
        dd = ((peak - bal) / peak) * 100.0 if peak > 0 else 0.0
        if dd > max_dd:
            max_dd = dd

        if r < -0.05:
            cur_loss_streak += 1
            max_loss_streak = max(max_loss_streak, cur_loss_streak)
        elif r > 0.05:
            cur_loss_streak = 0

    wins = [r for r in r_vals if r > 0.05]
    bes = [r for r in r_vals if -0.05 <= r <= 0.05]
    gross_pos = sum(r for r in r_vals if r > 0)
    gross_neg = abs(sum(r for r in r_vals if r < 0))
    pf = round(gross_pos / gross_neg, 2) if gross_neg > 1e-9 else (99.0 if gross_pos > 0 else 0.0)
    exp_r = round(float(np.mean(r_vals)), 3)

    std_r = float(np.std(r_vals)) if len(r_vals) > 1 else 0.0
    sharpe = round((float(np.mean(r_vals)) / std_r) * math.sqrt(len(r_vals)), 2) if std_r > 1e-9 else 0.0
    avg_sl = round(float(np.mean([float(t.get("sl_pips", 0.0)) for t in ordered])), 1)

    return {
        "trades": len(ordered),
        "win_rate_pct": round((len(wins) / len(ordered)) * 100.0, 1),
        "be_rate_pct": round((len(bes) / len(ordered)) * 100.0, 1),
        "profit_factor": pf,
        "expectancy_r": exp_r,
        "total_r": round(sum(r_vals), 2),
        "max_drawdown_pct": round(max_dd, 1),
        "max_losing_streak": max_loss_streak,
        "sharpe": sharpe,
        "final_balance_usd": round(bal, 2),
        "return_pct": round(((bal - initial_balance) / initial_balance) * 100.0, 1),
        "avg_sl_pips": avg_sl,
    }


def run_strategy_benchmark(
    engine: Optional[MT5ExecutionEngine] = None,
    symbols: Optional[List[str]] = None,
    initial_balance: float = 15000.0,
    risk_pct: float = 0.5,
) -> Dict[str, Any]:
    """Compara objetivamente sobre datos reales de MT5 (con DST dinámico, motor dual, slippage y comisión $3/lote)."""
    eng = engine or MT5ExecutionEngine(auto_connect=True)
    syms = symbols or eng.get_watchlist()

    try:
        from learning_engine import get_learning_engine
        telem = get_learning_engine().get_execution_telemetry_summary()
    except Exception:
        telem = {
            "total_fills": 0,
            "recommended_backtest_slippage_pips": 0.0,
            "by_symbol": {},
            "calibration_note": "Sin telemetría en vivo todavía",
        }

    def _slip_for(symbol_name: str) -> float:
        by_sym = (telem.get("by_symbol") or {}).get(symbol_name, {})
        if int(by_sym.get("fills", 0) or 0) >= 3:
            return float(by_sym.get("avg_slippage_pips", 0.0) or 0.0)
        return float(telem.get("recommended_backtest_slippage_pips", 0.0) or 0.0)

    m5_data: Dict[str, Tuple[pd.DataFrame, Dict[str, Any]]] = {}
    m15_data: Dict[str, Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Any]]] = {}

    for sym in syms:
        specs = eng.get_symbol_specs(sym)
        df_m5 = fetch_mt5_history_with_spread(eng, sym, "M5", 10000)
        df_m15 = fetch_mt5_history_with_spread(eng, sym, "M15", 10000)
        df_h1 = fetch_mt5_history_with_spread(eng, sym, "H1", 5000)
        m5_data[sym] = (df_m5, specs)
        m15_data[sym] = (df_m15, df_h1, specs)

    buckets: Dict[str, List[Dict[str, Any]]] = {
        "1_LEGACY_ORB_T60_LIMIT_BE1R (M5)": [],
        "2_LEGACY_ORB_T60_LIMIT_NO_BE (M5)": [],
        "3_STRICT_ORB_OPEN_HOURS_MARKET_NO_BE (M5)": [],
        "4_STRICT_ORB_OPEN_HOURS_MARKET_BE15 (M5)": [],
        "4b_DST_SMART_ORB_M5 (MARKET BE1.2)": [],
        "4c_ENSEMBLE_DST_ORB_PLUS_VWAP_MR (M5)": [],
        "4d_PROP_FIRM_GUARDED_ENSEMBLE (M5 4/d 3SL)": [],
        "5_STRICT_ORB_OPEN_HOURS_MARKET_NO_BE (M15 5m)": [],
        "6_STRICT_ORB_ALL_KZ_MARKET_NO_BE (M5)": [],
        "7_FOREX_MTF_PULLBACK_LIMIT_NO_BE (M15 5m)": [],
        "8_ASIAN_SWEEP_LIQUIDITY_BE12 (M15 5m)": [],
    }

    for sym in syms:
        df_m5, specs = m5_data[sym]
        df_m15, df_h1, _ = m15_data[sym]
        slip_pips = _slip_for(sym)

        buckets["1_LEGACY_ORB_T60_LIMIT_BE1R (M5)"].extend(
            _generate_trades_orb_m5(df_m5, specs, allow_t60_reset=True, order_mode="LIMIT", be_trigger_r=1.0, trailing_start_r=1.8)
        )
        buckets["2_LEGACY_ORB_T60_LIMIT_NO_BE (M5)"].extend(
            _generate_trades_orb_m5(df_m5, specs, allow_t60_reset=True, order_mode="LIMIT", be_trigger_r=None, trailing_start_r=None)
        )
        buckets["3_STRICT_ORB_OPEN_HOURS_MARKET_NO_BE (M5)"].extend(
            _generate_trades_orb_m5(
                df_m5, specs, allow_t60_reset=False, order_mode="MARKET",
                be_trigger_r=None, trailing_start_r=None, min_sl_pips=12.0, open_hours_only={1, 2, 7, 13, 14}
            )
        )
        buckets["4_STRICT_ORB_OPEN_HOURS_MARKET_BE15 (M5)"].extend(
            _generate_trades_orb_m5(
                df_m5, specs, allow_t60_reset=False, order_mode="MARKET",
                be_trigger_r=1.5, trailing_start_r=1.8, min_sl_pips=12.0, open_hours_only={1, 2, 7, 13, 14}
            )
        )
        dst_orb_trades = _generate_trades_orb_m5(
            df_m5, specs, allow_t60_reset=False, order_mode="MARKET",
            be_trigger_r=1.2, trailing_start_r=None, min_sl_pips=12.0, dst_open_only=True, slippage_pips=slip_pips
        )
        vwap_mr_trades = _generate_trades_vwap_range_mr(
            df_m5, specs, min_sl_pips=12.0, rsi_low=38.0, rsi_high=62.0, min_rr=0.90, slippage_pips=slip_pips
        )
        buckets["4b_DST_SMART_ORB_M5 (MARKET BE1.2)"].extend(dst_orb_trades)
        buckets["4c_ENSEMBLE_DST_ORB_PLUS_VWAP_MR (M5)"].extend(dst_orb_trades + vwap_mr_trades)
        buckets["4d_PROP_FIRM_GUARDED_ENSEMBLE (M5 4/d 3SL)"].extend(dst_orb_trades + vwap_mr_trades)

        buckets["5_STRICT_ORB_OPEN_HOURS_MARKET_NO_BE (M15 5m)"].extend(
            _generate_trades_session_open_orb_m15(
                df_m15, specs, valid_hours={1, 2, 7, 8, 13, 14}, be_trigger_r=None, min_sl_pips=12.0
            )
        )
        buckets["6_STRICT_ORB_ALL_KZ_MARKET_NO_BE (M5)"].extend(
            _generate_trades_orb_m5(df_m5, specs, allow_t60_reset=False, order_mode="MARKET", be_trigger_r=None, trailing_start_r=None, min_sl_pips=12.0)
        )
        buckets["7_FOREX_MTF_PULLBACK_LIMIT_NO_BE (M15 5m)"].extend(
            _generate_trades_forex_mtf_pullback(df_m15, df_h1, specs, order_mode="LIMIT", be_trigger_r=None)
        )
        buckets["8_ASIAN_SWEEP_LIQUIDITY_BE12 (M15 5m)"].extend(
            _generate_trades_asian_liquidity_sweep(df_m15, specs, be_trigger_r=1.2)
        )

    capped_buckets: Dict[str, List[Dict[str, Any]]] = {}
    for k, v in buckets.items():
        c_list = apply_max_concurrent(v, max_open=2)
        if k.startswith("4d_"):
            c_list = apply_prop_firm_daily_guard(c_list, max_trades_day=4, max_losses_day=3, daily_loss_limit_pct=2.0, risk_pct=risk_pct)
        capped_buckets[k] = c_list

    summary = {k: evaluate_trade_list(v, initial_balance=initial_balance, risk_pct=risk_pct) for k, v in capped_buckets.items()}

    sample_m5 = next(iter(m5_data.values()))[0]
    sample_m15 = next(iter(m15_data.values()))[0]
    return {
        "symbols": syms,
        "m5_window": (str(sample_m5["time"].iloc[0]), str(sample_m5["time"].iloc[-1]), len(sample_m5)),
        "m15_window": (str(sample_m15["time"].iloc[0]), str(sample_m15["time"].iloc[-1]), len(sample_m15)),
        "telemetry": telem,
        "results": summary,
        "raw_buckets": capped_buckets,
    }


def print_benchmark_report(bench: Dict[str, Any], console: Optional[Any] = None) -> None:
    """Imprime la tabla comparativa del benchmark walk-forward sin truncar columnas."""
    from rich.console import Console
    from rich.table import Table
    from rich import box

    cons = console or Console(width=136)
    m5_w = bench["m5_window"]
    m15_w = bench["m15_window"]
    telem = bench.get("telemetry", {})
    cons.print(f"Ventana M5 : {m5_w[0]} -> {m5_w[1]} ({m5_w[2]:,} velas)")
    cons.print(f"Ventana M15: {m15_w[0]} -> {m15_w[1]} ({m15_w[2]:,} velas)")
    if telem:
        cons.print(
            f"Telemetría : {telem.get('calibration_note', 'N/A')} "
            f"(Slippage modelado en 4b/4c: {float(telem.get('recommended_backtest_slippage_pips', 0.0)):.2f}p)"
        )

    tbl = Table(title="BENCHMARK HISTÓRICO REAL (SPREAD DERIV + LOTE MÍN 0.01 + MAX 2 POSICIONES)", box=box.ROUNDED)
    tbl.add_column("Estrategia / Variante", style="bold cyan", no_wrap=True)
    tbl.add_column("Trades", justify="right", no_wrap=True)
    tbl.add_column("Win%", justify="right", no_wrap=True)
    tbl.add_column("BE%", justify="right", no_wrap=True)
    tbl.add_column("E[R]", justify="right", no_wrap=True)
    tbl.add_column("PF", justify="right", no_wrap=True)
    tbl.add_column("Total R", justify="right", no_wrap=True)
    tbl.add_column("Max DD%", justify="right", no_wrap=True)
    tbl.add_column("Racha-", justify="right", no_wrap=True)
    tbl.add_column("SL Avg", justify="right", no_wrap=True)
    tbl.add_column("Final $", justify="right", no_wrap=True)

    for name, m in bench["results"].items():
        color = "green" if m["expectancy_r"] > 0.05 else ("yellow" if m["expectancy_r"] >= 0 else "red")
        tbl.add_row(
            name,
            str(m["trades"]),
            f"{m['win_rate_pct']}%",
            f"{m['be_rate_pct']}%",
            f"[{color}]{m['expectancy_r']:+.3f}R[/]",
            f"[{color}]{m['profit_factor']:.2f}[/]",
            f"[{color}]{m['total_r']:+.1f}R[/]",
            f"{m['max_drawdown_pct']:.1f}%",
            str(m["max_losing_streak"]),
            f"{m['avg_sl_pips']}p",
            f"${m['final_balance_usd']:.2f}",
        )
    cons.print(tbl)


# =====================================================================
# VALIDACIÓN CUANTITATIVA PRE-NY ORB (09:15-09:25 NY) PARA US100
# =====================================================================

def _prepare_ny_m5_features(df_m5: pd.DataFrame) -> pd.DataFrame:
    """Agrega columnas de hora exacta America/New_York, ATR M15 equivalente, ADR_14, VWAP diario, EMA300 y RVOL."""
    df = df_m5.copy().reset_index(drop=True)
    ts_utc = pd.to_datetime(df["time"], utc=True)
    ts_ny = ts_utc.dt.tz_convert(_NY_TZ)
    df["time_ny"] = ts_ny
    df["ny_date"] = ts_ny.dt.date
    df["ny_min"] = ts_ny.dt.hour * 60 + ts_ny.dt.minute

    # ATR_M5 y aproximación causal estricta de ATR_M15 (sin look-ahead: 14*3=42 barras M5 escalado o resampling causal)
    df["atr_m5"] = _compute_atr(df, 14).bfill()
    # Resample M15 causal: usamos el último M15 cerrado previo (shift(1) tras resample)
    df_idx = df.set_index(ts_utc)
    m15 = pd.DataFrame({
        "high": df_idx["high"].resample("15min").max(),
        "low": df_idx["low"].resample("15min").min(),
        "close": df_idx["close"].resample("15min").last(),
    }).dropna()
    m15["atr_m15"] = _compute_atr(m15, 14).bfill().shift(1).bfill()
    df["atr_m15"] = m15["atr_m15"].reindex(ts_utc, method="ffill").to_numpy(dtype=np.float64)
    # Fallback donde atr_m15 sea NaN al inicio
    nan_mask = np.isnan(df["atr_m15"])
    if np.any(nan_mask):
        df.loc[nan_mask, "atr_m15"] = df.loc[nan_mask, "atr_m5"] * math.sqrt(3.0)

    # ADR_14 causal (solo días anteriores cerrados)
    daily_hi = df.groupby("ny_date")["high"].max()
    daily_lo = df.groupby("ny_date")["low"].min()
    daily_rng = (daily_hi - daily_lo).rolling(14, min_periods=5).mean().shift(1).bfill()
    df["adr_14"] = df["ny_date"].map(daily_rng).fillna(df["atr_m15"] * 12.0)

    # Session VWAP intradía (reinicia por fecha NY) y EMA300 + RVOL(40)
    tp_bar = (df["high"] + df["low"] + df["close"]) / 3.0
    vol = df["tick_volume"].astype(float).clip(lower=1.0)
    df["vwap"] = (tp_bar * vol).groupby(df["ny_date"]).cumsum() / vol.groupby(df["ny_date"]).cumsum()
    df["ema300"] = df["close"].ewm(span=300, adjust=False).mean()
    vol_ma40 = vol.rolling(40, min_periods=10).mean().shift(1).bfill().clip(lower=1.0)
    df["rvol"] = vol / vol_ma40
    return df


def _generate_trades_pre_ny_orb_m5(
    df_m5: pd.DataFrame,
    specs: Dict[str, Any],
    video_pure: bool = True,
    rr_target: float = 1.0,
    cutoff_ny_min: int = 10 * 60 + 25,
    flat_ny_min: int = 15 * 60 + 55,
    min_box_atr: float = 0.45,
    max_box_atr: float = 1.60,
    max_box_adr_frac: float = 0.30,
    min_body_ratio: float = 0.45,
    max_adverse_wick: float = 0.35,
    min_rvol: float = 1.20,
    require_vwap: bool = True,
    max_chase_atr: float = 0.85,
    slippage_pips: float = 0.0,
    be_trigger_r: Optional[float] = None,
    trailing_start_r: Optional[float] = None,
    tp_mode: str = "risk_rr",
) -> List[Dict[str, Any]]:
    """
    Genera trades históricos walk-forward (zero look-ahead) para la estrategia Pre-NY ORB:
    - Caja formada por las 3 velas M5 cerradas de 09:15, 09:20 y 09:25 America/New_York (con mechas).
    - `video_pure=True`: replica fielmente las reglas del video (primer cierre fuera de caja >= 09:30 NY,
      SL extremo opuesto de la caja, TP = rr_target * riesgo, Set & Forget).
    - `video_pure=False`: versión cuantitativa adaptada (`PRE_NY_ORB_SQUEEZE`) con filtro de compresión ATR/ADR,
      confirmación anti-Judas Swing (cuerpo/mecha/RVOL/VWAP), anti-chase y SL estructural acotado.
    """
    if len(df_m5) < 400:
        return []

    df = _prepare_ny_m5_features(df_m5)
    pip_size = float(specs["pip_size"])
    point = float(specs["point"])
    def_spread = float(specs["spread_points"])
    slip_px = abs(float(slippage_pips)) * pip_size
    min_stop_px = max((float(specs.get("stops_level", 0.0)) + def_spread * 2.0) * point, pip_size * 2.0)

    arr = _extract_arrays(df, point, def_spread)
    ny_dates = df["ny_date"].to_numpy()
    ny_mins = df["ny_min"].to_numpy(dtype=np.int32)
    atrs_m15 = df["atr_m15"].to_numpy(dtype=np.float64)
    adrs_14 = df["adr_14"].to_numpy(dtype=np.float64)
    vwaps = df["vwap"].to_numpy(dtype=np.float64)
    rvols = df["rvol"].to_numpy(dtype=np.float64)

    # Agrupar índices por fecha NY en O(N)
    day_indices: Dict[Any, List[int]] = {}
    for idx in range(300, len(df) - 2):
        day_indices.setdefault(ny_dates[idx], []).append(idx)

    trades: List[Dict[str, Any]] = []
    box_mins = (9 * 60 + 15, 9 * 60 + 20, 9 * 60 + 25)

    for d_key, idxs in day_indices.items():
        box_bars = [i for i in idxs if ny_mins[i] in box_mins]
        if len(box_bars) != 3:
            continue

        box_high = float(np.max(arr["highs"][box_bars]))
        box_low = float(np.min(arr["lows"][box_bars]))
        box_mid = (box_high + box_low) * 0.5
        box_range = box_high - box_low
        if box_range <= min_stop_px:
            continue

        # Evaluar filtro de compresión de la caja en el cierre de la vela 09:25 (cero look-ahead)
        last_box_idx = box_bars[-1]
        atr_ref = max(float(atrs_m15[last_box_idx]), min_stop_px)
        adr_ref = max(float(adrs_14[last_box_idx]), atr_ref * 4.0)

        if not video_pure:
            if box_range < (min_box_atr * atr_ref) or box_range > (max_box_atr * atr_ref):
                continue
            if box_range > (max_box_adr_frac * adr_ref):
                continue

        # Buscar velas M5 cerradas en la ventana de gatillo: 09:30 NY hasta cutoff_ny_min
        trigger_bars = [i for i in idxs if (9 * 60 + 30) <= ny_mins[i] <= cutoff_ny_min]
        if not trigger_bars:
            continue

        for sig_i in trigger_bars:
            c_open = float(arr["opens"][sig_i])
            c_high = float(arr["highs"][sig_i])
            c_low = float(arr["lows"][sig_i])
            c_close = float(arr["closes"][sig_i])

            if c_close > box_high:
                side = "BUY"
            elif c_close < box_low:
                side = "SELL"
            else:
                continue

            if not video_pure:
                c_rng = max(c_high - c_low, 1e-9)
                body_ratio = abs(c_close - c_open) / c_rng
                upper_wick = max(0.0, c_high - max(c_open, c_close)) / c_rng
                lower_wick = max(0.0, min(c_open, c_close) - c_low) / c_rng
                adverse_wick = upper_wick if side == "BUY" else lower_wick

                if body_ratio < min_body_ratio or adverse_wick > max_adverse_wick:
                    continue
                if float(rvols[sig_i]) < min_rvol:
                    continue
                if require_vwap:
                    if side == "BUY" and c_close <= float(vwaps[sig_i]):
                        continue
                    if side == "SELL" and c_close >= float(vwaps[sig_i]):
                        continue

                atr_now = max(float(atrs_m15[sig_i]), min_stop_px)
                dist_edge = (c_close - box_high) if side == "BUY" else (box_low - c_close)
                max_chase = max(max_chase_atr * atr_now, 0.90 * box_range)
                if dist_edge > max_chase:
                    continue

                # SL estructural inteligente
                if box_range <= 1.10 * atr_now:
                    raw_sl = (box_low - 0.15 * atr_now) if side == "BUY" else (box_high + 0.15 * atr_now)
                else:
                    raw_sl = box_mid
                sl_dist = abs(c_close - raw_sl)
                min_sl_dist = max(0.75 * atr_now, min_stop_px * 3.0)
                max_sl_dist = 1.85 * atr_now
                if sl_dist < min_sl_dist:
                    sl_dist = min_sl_dist
                elif sl_dist > max_sl_dist:
                    continue
                sl = (c_close - sl_dist) if side == "BUY" else (c_close + sl_dist)
            else:
                sl = box_low if side == "BUY" else box_high
                sl_dist = abs(c_close - sl)
                if sl_dist <= min_stop_px:
                    continue

            if tp_mode == "box_size":
                tp_dist = box_range * rr_target
            else:
                tp_dist = sl_dist * rr_target
            tp = (c_close + tp_dist) if side == "BUY" else (c_close - tp_dist)

            # Límite intradía hasta flat_ny_min (15:55 NY)
            bars_until_flat = max(4, int((flat_ny_min - int(ny_mins[sig_i])) // 5))

            res = _simulate_single_trade(
                arr=arr,
                signal_idx=sig_i,
                side=side,
                entry_price=c_close,
                sl=sl,
                tp=tp,
                point=point,
                default_spread_pts=def_spread,
                order_mode="MARKET",
                be_trigger_r=be_trigger_r,
                trailing_start_r=trailing_start_r,
                max_hold_bars=bars_until_flat,
                slippage_price=slip_px,
            )
            if res is not None:
                res["symbol"] = specs["symbol"]
                res["side"] = side
                res["signal_time"] = arr["times"][sig_i]
                res["ny_date"] = str(d_key)
                res["sl_pips"] = round(sl_dist / pip_size, 1)
                res["box_pips"] = round(box_range / pip_size, 1)
                res["strategy"] = "PRE_NY_ORB_VIDEO" if video_pure else "PRE_NY_ORB_SQUEEZE"
                trades.append(res)
            break  # Máximo 1 intento/trade por día

    return trades


def _generate_trades_nyse_cash_orb_m5(
    df_m5: pd.DataFrame,
    specs: Dict[str, Any],
    rr_target: float = 2.0,
    be_trigger_r: Optional[float] = 1.45,
    trailing_start_r: Optional[float] = 1.80,
    slippage_pips: float = 0.0,
    flat_ny_min: int = 15 * 60 + 55,
) -> List[Dict[str, Any]]:
    """
    Reproduce la estrategia LIVE actual de SUPERMETATRADER en US100 (`DST_ORB` NYSE Cash Open):
    - Caja = 09:30, 09:35, 09:40 NY (primeros 15 min de apertura cash NYSE).
    - Gatillo = ruptura cerrada entre 09:45 y 11:25 NY, alineada con Session VWAP + EMA300,
      sin mecha de rechazo >= 45% y sin sobre-extensión (> max(0.90*OR, 0.85*ATR_M15)).
    """
    if len(df_m5) < 400:
        return []

    df = _prepare_ny_m5_features(df_m5)
    pip_size = float(specs["pip_size"])
    point = float(specs["point"])
    def_spread = float(specs["spread_points"])
    slip_px = abs(float(slippage_pips)) * pip_size
    min_stop_px = max((float(specs.get("stops_level", 0.0)) + def_spread * 2.0) * point, pip_size * 2.0)

    arr = _extract_arrays(df, point, def_spread)
    ny_dates = df["ny_date"].to_numpy()
    ny_mins = df["ny_min"].to_numpy(dtype=np.int32)
    atrs_m15 = df["atr_m15"].to_numpy(dtype=np.float64)
    vwaps = df["vwap"].to_numpy(dtype=np.float64)
    ema300s = df["ema300"].to_numpy(dtype=np.float64)

    day_indices: Dict[Any, List[int]] = {}
    for idx in range(300, len(df) - 2):
        day_indices.setdefault(ny_dates[idx], []).append(idx)

    trades: List[Dict[str, Any]] = []
    box_mins = (9 * 60 + 30, 9 * 60 + 35, 9 * 60 + 40)

    for d_key, idxs in day_indices.items():
        box_bars = [i for i in idxs if ny_mins[i] in box_mins]
        if len(box_bars) != 3:
            continue

        or_high = float(np.max(arr["highs"][box_bars]))
        or_low = float(np.min(arr["lows"][box_bars]))
        or_mid = (or_high + or_low) * 0.5
        or_range = max(or_high - or_low, 1e-9)

        trigger_bars = [i for i in idxs if (9 * 60 + 45) <= ny_mins[i] <= (11 * 60 + 25)]
        for sig_i in trigger_bars:
            c_open = float(arr["opens"][sig_i])
            c_high = float(arr["highs"][sig_i])
            c_low = float(arr["lows"][sig_i])
            c_close = float(arr["closes"][sig_i])
            prev_c = float(arr["closes"][sig_i - 1])

            is_long = (c_close > or_high) and (prev_c <= or_high)
            is_short = (c_close < or_low) and (prev_c >= or_low)
            if not (is_long or is_short):
                continue

            side = "BUY" if is_long else "SELL"
            if side == "BUY" and not (c_close > float(vwaps[sig_i]) and c_close > float(ema300s[sig_i])):
                continue
            if side == "SELL" and not (c_close < float(vwaps[sig_i]) and c_close < float(ema300s[sig_i])):
                continue

            c_rng = max(c_high - c_low, 1e-9)
            uw = max(0.0, c_high - max(c_open, c_close)) / c_rng
            lw = max(0.0, min(c_open, c_close) - c_low) / c_rng
            if (side == "BUY" and uw >= 0.45) or (side == "SELL" and lw >= 0.45):
                continue

            atr_now = max(float(atrs_m15[sig_i]), min_stop_px)
            dist_edge = (c_close - or_high) if side == "BUY" else (or_low - c_close)
            if dist_edge > max(or_range * 0.90, atr_now * 0.85):
                continue

            sl_dist = max(abs(c_close - or_mid), 0.95 * atr_now, min_stop_px * 3.0)
            if sl_dist > 2.20 * atr_now:
                continue
            sl = (c_close - sl_dist) if side == "BUY" else (c_close + sl_dist)
            tp = (c_close + sl_dist * rr_target) if side == "BUY" else (c_close - sl_dist * rr_target)
            bars_until_flat = max(4, int((flat_ny_min - int(ny_mins[sig_i])) // 5))

            res = _simulate_single_trade(
                arr=arr,
                signal_idx=sig_i,
                side=side,
                entry_price=c_close,
                sl=sl,
                tp=tp,
                point=point,
                default_spread_pts=def_spread,
                order_mode="MARKET",
                be_trigger_r=be_trigger_r,
                trailing_start_r=trailing_start_r,
                max_hold_bars=bars_until_flat,
                slippage_price=slip_px,
            )
            if res is not None:
                res["symbol"] = specs["symbol"]
                res["side"] = side
                res["signal_time"] = arr["times"][sig_i]
                res["ny_date"] = str(d_key)
                res["sl_pips"] = round(sl_dist / pip_size, 1)
                res["strategy"] = "LIVE_DST_ORB_NYSE"
                trades.append(res)
            break

    return trades


def run_pre_ny_orb_us100_validation(
    engine: Optional[MT5ExecutionEngine] = None,
    symbol: str = "US100",
    bars_count: int = 60000,
    initial_balance: float = 15000.0,
    risk_pct: float = 0.5,
    realistic_slippage_pips: float = 1.5,
) -> Dict[str, Any]:
    """
    Fase 1 — Validación Walk-Forward estricta sobre datos reales de US100 (FTTrading-Server):
    Compara Video Puro (1:1 y barrido de R:R), PRE_NY_ORB_SQUEEZE adaptado, DST_ORB live actual
    y Ensamble combinado, con división In-Sample (primera mitad) vs Out-of-Sample (segunda mitad).
    """
    eng = engine or MT5ExecutionEngine(auto_connect=True)
    specs = eng.get_symbol_specs(symbol)
    df_m5 = fetch_mt5_history_with_spread(eng, symbol, "M5", count=bars_count)
    if df_m5.empty:
        return {"error": f"No se pudieron descargar velas M5 para {symbol}"}

    # Punto de corte temporal exacto al 50% de fechas NY para Walk-Forward IS vs OOS
    df_tmp = _prepare_ny_m5_features(df_m5)
    uniq_dates = sorted(df_tmp["ny_date"].unique())
    split_date = str(uniq_dates[len(uniq_dates) // 2]) if len(uniq_dates) >= 2 else ""

    raw_variants: Dict[str, List[Dict[str, Any]]] = {
        "V1_VIDEO_PURO_RR_0.8 (09:15-25 · 0p slip)": _generate_trades_pre_ny_orb_m5(
            df_m5, specs, video_pure=True, rr_target=0.8, cutoff_ny_min=10 * 60 + 25, slippage_pips=0.0
        ),
        "V2_VIDEO_PURO_RR_1.0 (09:15-25 · 0p slip)": _generate_trades_pre_ny_orb_m5(
            df_m5, specs, video_pure=True, rr_target=1.0, cutoff_ny_min=10 * 60 + 25, slippage_pips=0.0
        ),
        f"V2b_VIDEO_PURO_RR_1.0 (slip {realistic_slippage_pips:.1f}p)": _generate_trades_pre_ny_orb_m5(
            df_m5, specs, video_pure=True, rr_target=1.0, cutoff_ny_min=10 * 60 + 25, slippage_pips=realistic_slippage_pips
        ),
        "V2c_VIDEO_TP_1xBOX (TP=altura caja · 1.5p slip)": _generate_trades_pre_ny_orb_m5(
            df_m5, specs, video_pure=True, rr_target=1.0, cutoff_ny_min=10 * 60 + 25, slippage_pips=realistic_slippage_pips, tp_mode="box_size"
        ),
        "V3_VIDEO_PURO_RR_1.25 (09:15-25 · 1.5p slip)": _generate_trades_pre_ny_orb_m5(
            df_m5, specs, video_pure=True, rr_target=1.25, cutoff_ny_min=10 * 60 + 25, slippage_pips=realistic_slippage_pips
        ),
        "V4_VIDEO_PURO_RR_1.50 (09:15-25 · 1.5p slip)": _generate_trades_pre_ny_orb_m5(
            df_m5, specs, video_pure=True, rr_target=1.50, cutoff_ny_min=10 * 60 + 25, slippage_pips=realistic_slippage_pips
        ),
        "V5_VIDEO_PURO_RR_2.00 (09:15-25 · 1.5p slip)": _generate_trades_pre_ny_orb_m5(
            df_m5, specs, video_pure=True, rr_target=2.00, cutoff_ny_min=10 * 60 + 25, slippage_pips=realistic_slippage_pips
        ),
        "A1_ADAPTADO_SQUEEZE_RR_1.0 (VWAP · 1.5p slip)": _generate_trades_pre_ny_orb_m5(
            df_m5, specs, video_pure=False, rr_target=1.0, cutoff_ny_min=10 * 60 + 5, require_vwap=True, slippage_pips=realistic_slippage_pips
        ),
        "A2_ADAPTADO_SQUEEZE_RR_1.25 (VWAP · 1.5p slip)": _generate_trades_pre_ny_orb_m5(
            df_m5, specs, video_pure=False, rr_target=1.25, cutoff_ny_min=10 * 60 + 5, require_vwap=True, slippage_pips=realistic_slippage_pips
        ),
        "A3_ADAPTADO_SQUEEZE_RR_1.50 (VWAP · 1.5p slip)": _generate_trades_pre_ny_orb_m5(
            df_m5, specs, video_pure=False, rr_target=1.50, cutoff_ny_min=10 * 60 + 5, require_vwap=True, slippage_pips=realistic_slippage_pips
        ),
        "A4_ADAPTADO_SQUEEZE_RR_1.80 (VWAP · 1.5p slip)": _generate_trades_pre_ny_orb_m5(
            df_m5, specs, video_pure=False, rr_target=1.80, cutoff_ny_min=10 * 60 + 5, require_vwap=True, slippage_pips=realistic_slippage_pips
        ),
        "A5_ADAPTADO_NO_VWAP_RR_1.0 (1.5p slip)": _generate_trades_pre_ny_orb_m5(
            df_m5, specs, video_pure=False, rr_target=1.0, cutoff_ny_min=10 * 60 + 5, require_vwap=False, slippage_pips=realistic_slippage_pips
        ),
        "A6_ADAPTADO_NO_VWAP_RR_1.50 (1.5p slip)": _generate_trades_pre_ny_orb_m5(
            df_m5, specs, video_pure=False, rr_target=1.50, cutoff_ny_min=10 * 60 + 5, require_vwap=False, slippage_pips=realistic_slippage_pips
        ),
    }

    live_dst_trades = _generate_trades_nyse_cash_orb_m5(
        df_m5, specs, rr_target=2.0, be_trigger_r=1.45, trailing_start_r=1.80, slippage_pips=realistic_slippage_pips
    )
    raw_variants["LIVE_DST_ORB_ACTUAL (09:30-45 · 2R BE1.45)"] = live_dst_trades

    # Ensamble no-destructivo: si PRE_NY_ORB disparó ese día, bloquea DST_ORB ese día; si no, corre DST_ORB
    pre_dates_v2b = {t["ny_date"] for t in raw_variants[f"V2b_VIDEO_PURO_RR_1.0 (slip {realistic_slippage_pips:.1f}p)"]}
    raw_variants["ENS_VIDEO_1:1 + FALLBACK_DST_ORB"] = (
        list(raw_variants[f"V2b_VIDEO_PURO_RR_1.0 (slip {realistic_slippage_pips:.1f}p)"])
        + [t for t in live_dst_trades if t["ny_date"] not in pre_dates_v2b]
    )
    pre_dates_a3 = {t["ny_date"] for t in raw_variants["A3_ADAPTADO_SQUEEZE_RR_1.50 (VWAP · 1.5p slip)"]}
    raw_variants["ENS_ADAPTADO_1.5R + FALLBACK_DST_ORB"] = (
        list(raw_variants["A3_ADAPTADO_SQUEEZE_RR_1.50 (VWAP · 1.5p slip)"])
        + [t for t in live_dst_trades if t["ny_date"] not in pre_dates_a3]
    )

    results_full: Dict[str, Dict[str, Any]] = {}
    results_is: Dict[str, Dict[str, Any]] = {}
    results_oos: Dict[str, Dict[str, Any]] = {}

    for name, trs in raw_variants.items():
        results_full[name] = evaluate_trade_list(
            trs, initial_balance=initial_balance, risk_pct=risk_pct, commission_per_lot_rt_usd=0.0
        )
        trs_is = [t for t in trs if t["ny_date"] < split_date]
        trs_oos = [t for t in trs if t["ny_date"] >= split_date]
        results_is[name] = evaluate_trade_list(
            trs_is, initial_balance=initial_balance, risk_pct=risk_pct, commission_per_lot_rt_usd=0.0
        )
        results_oos[name] = evaluate_trade_list(
            trs_oos, initial_balance=initial_balance, risk_pct=risk_pct, commission_per_lot_rt_usd=0.0
        )

    return {
        "symbol": symbol,
        "bars": len(df_m5),
        "trading_days": len(uniq_dates),
        "window": (str(df_m5["time"].iloc[0]), str(df_m5["time"].iloc[-1])),
        "split_date": split_date,
        "realistic_slippage_pips": realistic_slippage_pips,
        "full": results_full,
        "in_sample": results_is,
        "out_of_sample": results_oos,
        "raw_trades": raw_variants,
    }


def print_pre_ny_orb_validation_report(val: Dict[str, Any], console: Optional[Any] = None) -> None:
    """Imprime tabla comparativa completa (Full + IS vs OOS) de la validación Pre-NY ORB en US100."""
    from rich.console import Console
    from rich.table import Table
    from rich import box

    cons = console or Console(width=155)
    if "error" in val:
        cons.print(f"[bold red]Error:[/] {val['error']}")
        return

    cons.print(
        f"[bold cyan]VALIDACIÓN WALK-FORWARD PRE-NY ORB · {val['symbol']}[/] | "
        f"Velas M5: {val['bars']:,} | Días NY: {val['trading_days']} | "
        f"Ventana: {val['window'][0]} -> {val['window'][1]} | Corte IS/OOS: {val['split_date']}"
    )

    tbl = Table(title="US100 PRE-NY ORB (09:15-09:25 NY) vs DST_ORB LIVE ($0 COMISIÓN ÍNDICES + SPREAD REAL MT5)", box=box.ROUNDED)
    tbl.add_column("Variante", style="bold cyan", no_wrap=True)
    tbl.add_column("N", justify="right", no_wrap=True)
    tbl.add_column("Win%", justify="right", no_wrap=True)
    tbl.add_column("E[R]", justify="right", no_wrap=True)
    tbl.add_column("PF", justify="right", no_wrap=True)
    tbl.add_column("Tot R", justify="right", no_wrap=True)
    tbl.add_column("MaxDD%", justify="right", no_wrap=True)
    tbl.add_column("SL Avg", justify="right", no_wrap=True)
    tbl.add_column("IS PF / E[R]", justify="right", no_wrap=True)
    tbl.add_column("OOS PF / E[R]", justify="right", no_wrap=True)

    for name, m in val["full"].items():
        m_is = val["in_sample"][name]
        m_oos = val["out_of_sample"][name]
        c = "green" if (m["profit_factor"] >= 1.25 and m["expectancy_r"] >= 0.10 and m_oos["expectancy_r"] > 0) else (
            "yellow" if m["expectancy_r"] >= 0 else "red"
        )
        tbl.add_row(
            name,
            str(m["trades"]),
            f"{m['win_rate_pct']}%",
            f"[{c}]{m['expectancy_r']:+.3f}R[/]",
            f"[{c}]{m['profit_factor']:.2f}[/]",
            f"[{c}]{m['total_r']:+.1f}R[/]",
            f"{m['max_drawdown_pct']:.1f}%",
            f"{m['avg_sl_pips']}p",
            f"{m_is['profit_factor']:.2f} / {m_is['expectancy_r']:+.2f}R",
            f"{m_oos['profit_factor']:.2f} / {m_oos['expectancy_r']:+.2f}R",
        )
    cons.print(tbl)


def run_phase3_htf_walkforward_validation(
    engine: Optional[MT5ExecutionEngine] = None,
    symbols: Optional[List[str]] = None,
    m5_bars: int = 99999,
    initial_balance: float = 15000.0,
    risk_pct: float = 0.50,
) -> Dict[str, Any]:
    """
    Fase 3 — Validación Walk-Forward de 3 Particiones Inamovibles (Zero Look-Ahead):
      - In-Sample (IS):      < 2026-03-01
      - Validation (VAL):    2026-03-01 .. 2026-06-30
      - Holdout OOS:         >= 2026-07-01
    Verifica la paridad causal `H4` (`align_closed_h4_to_intraday`, +4h shift) + filtro de sesión `USDCAD`.
    """
    from economic_calendar import is_symbol_allowed_in_dst_window
    from htf_context_memory import align_closed_h4_to_intraday

    eng = engine or MT5ExecutionEngine(auto_connect=True)
    fx_syms = symbols or ["EURUSD", "GBPUSD", "USDJPY", "USDCAD"]
    ts_is_end = pd.Timestamp("2026-03-01", tz="UTC")
    ts_val_end = pd.Timestamp("2026-07-01", tz="UTC")

    baseline_trades: List[Dict[str, Any]] = []
    phase3_trades: List[Dict[str, Any]] = []

    for sym in fx_syms:
        specs = eng.get_symbol_specs(sym)
        df_m5 = fetch_mt5_history_with_spread(eng, sym, "M5", m5_bars)
        df_m15 = fetch_mt5_history_with_spread(eng, sym, "M15", 35000)
        df_h4 = fetch_mt5_history_with_spread(eng, sym, "H4", 15000)
        if df_m5.empty:
            continue

        adx5, pdi5, ndi5 = _compute_adx(df_m5, 14)
        e50_15 = df_m15["close"].ewm(span=50, adjust=False).mean()
        e200_15 = df_m15["close"].ewm(span=200, adjust=False).mean()
        m15_c = pd.DataFrame({
            "time": df_m15["time"] + pd.Timedelta(minutes=15),
            "m15_bull": e50_15 > e200_15,
        })

        aligned = align_closed_h4_to_intraday(df_m5[["time", "close"]], df_h4)
        aligned["adx5"] = adx5.to_numpy()
        aligned["m5_bull"] = (pdi5 >= ndi5).to_numpy()
        aligned = pd.merge_asof(aligned.sort_values("time"), m15_c.sort_values("time"), on="time", direction="backward")
        ctx_idx = aligned.set_index("time")

        raw_trs = _generate_trades_orb_m5(
            df_m5, specs, allow_t60_reset=False, order_mode="MARKET",
            be_trigger_r=None, trailing_start_r=None, rr_target=1.8, min_sl_pips=10.0, dst_open_only=True
        )
        for t in raw_trs:
            ts = pd.Timestamp(t["signal_time"])
            if ts.tzinfo is None:
                ts = ts.tz_localize("UTC")
            t["ts"] = ts
            if ts.hour in (1, 2) and "JPY" not in sym:
                continue
            r = ctx_idx.loc[ts]
            if isinstance(r, pd.DataFrame):
                r = r.iloc[-1]
            adx5_v = float(r["adx5"]) if pd.notna(r["adx5"]) else 0.0
            if adx5_v < 18.0:
                continue
            is_buy = t["side"] == "BUY"
            m5_ag = (is_buy and not bool(r["m5_bull"])) or ((not is_buy) and bool(r["m5_bull"]))
            m15_ag = (is_buy and not bool(r["m15_bull"])) or ((not is_buy) and bool(r["m15_bull"]))
            if (adx5_v >= 35.0 and m5_ag) or (adx5_v >= 20.0 and m5_ag and m15_ag):
                continue

            baseline_trades.append(t)

            if not is_symbol_allowed_in_dst_window(sym, ts.to_pydatetime())[0]:
                continue
            h4_sdir = str(r["h4_strong_trend_dir"])
            if (is_buy and h4_sdir == "BEARISH") or ((not is_buy) and h4_sdir == "BULLISH"):
                continue
            phase3_trades.append(t)

    def _eval_splits(trs: List[Dict[str, Any]]) -> Dict[str, Any]:
        return {
            "FULL": evaluate_trade_list(trs, initial_balance, risk_pct, 3.0),
            "IS": evaluate_trade_list([x for x in trs if x["ts"] < ts_is_end], initial_balance, risk_pct, 3.0),
            "VAL": evaluate_trade_list([x for x in trs if ts_is_end <= x["ts"] < ts_val_end], initial_balance, risk_pct, 3.0),
            "OOS": evaluate_trade_list([x for x in trs if x["ts"] >= ts_val_end], initial_balance, risk_pct, 3.0),
        }

    return {
        "splits": {"is_end": "2026-03-01", "val_end": "2026-07-01"},
        "baseline": _eval_splits(baseline_trades),
        "phase3_htf": _eval_splits(phase3_trades),
    }


if __name__ == "__main__":
    import sys
    from rich.console import Console

    _cons = Console(width=155)
    if "--phase3-wf" in sys.argv:
        _cons.print("[bold cyan]Ejecutando Validación Fase 3 HTF Walk-Forward (IS / VAL / Holdout OOS)...[/]")
        _res3 = run_phase3_htf_walkforward_validation()
        for _k in ("baseline", "phase3_htf"):
            _cons.print(f"\n[bold yellow]{_k.upper()}[/]: {_res3[_k]}")
    elif "--pre-ny-orb" in sys.argv:
        _cons.print("[bold cyan]Ejecutando Validación Pre-NY ORB en US100 (FTTrading-Server MT5)...[/]")
        _val = run_pre_ny_orb_us100_validation()
        print_pre_ny_orb_validation_report(_val, _cons)
    else:
        _cons.print("[bold cyan]Ejecutando Benchmark Histórico Walk-Forward en DerivBVI-Server MT5...[/]")
        _bench = run_strategy_benchmark()
        print_benchmark_report(_bench, _cons)
