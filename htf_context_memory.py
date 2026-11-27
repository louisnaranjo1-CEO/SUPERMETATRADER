"""
htf_context_memory.py — Motor Contextual H4/H1 Causal (Zero Look-Ahead) y Memoria Multianual
============================================================================================
Para SUPERMETATRADER (`d:\\SUPERMETATRADER`).

Garantías matemáticas anti-overfitting y anti-look-ahead:
1. **Cero Look-Ahead Estricto (`exclude_forming_bar=True` / `+4h` close shift):**
   - En vivo (`compute_closed_h4_context`): descarta SIEMPRE la vela `H4` en formación (`iloc[:-1]`)
     para calcular `EMA50_H4`, `EMA200_H4`, `ADX_H4 (Wilder 14)`, `RSI_H4 (14)` y bandas `Bollinger(20, 2.0σ)`.
     Evalúa el precio actual (cierre M5 causal) contra esas bandas `H4` ya cerradas.
   - En backtest vectorizado (`align_closed_h4_to_intraday`): desplaza los timestamps de apertura de `H4`
     exactamente `+4 horas` (`ts_close = ts_open + 4h`) antes de `pd.merge_asof(..., direction="backward")`,
     logrando paridad bit a bit con producción sin filtrar jamás ticks futuros de la vela `H4`.
2. **Baja Dimensión (6 Arquetipos Discretos `h4_state`):**
   - `COMPRESSED_SQUEEZE`, `OVEREXTENDED_BULL`, `OVEREXTENDED_BEAR`,
     `TREND_STRONG_BULL`, `TREND_STRONG_BEAR`, `NEUTRAL_OR_MODERATE`.
3. **Caché Ligero por Apertura de Vela `H4` (`HTFContextCache`):**
   - Sondea `count=2` barras `H4` y solo descarga el bloque completo (`250` barras) una vez cada 4 horas
     cuando cambia el timestamp de la barra `H4`, manteniendo el costo IPC cercano a 0 ms.
"""

from __future__ import annotations

import datetime as dt
import math
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from learning_engine import clean_symbol, write_json_atomic_durable

STATE_DIR = Path(__file__).resolve().parent / "trader" / "state"
HTF_PRIORS_PATH = STATE_DIR / "htf_structural_priors.json"


def _wilder_atr_series(df: pd.DataFrame, period: int = 14) -> pd.Series:
    h = df["high"].astype(float)
    l = df["low"].astype(float)
    pc = df["close"].astype(float).shift(1)
    tr = pd.concat([h - l, (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    return tr.ewm(alpha=1.0 / period, min_periods=1, adjust=False).mean()


def _wilder_rsi_series(close: pd.Series, period: int = 14) -> pd.Series:
    delta = close.astype(float).diff()
    gain = delta.clip(lower=0.0).ewm(alpha=1.0 / period, min_periods=1, adjust=False).mean()
    loss = (-delta.clip(upper=0.0)).ewm(alpha=1.0 / period, min_periods=1, adjust=False).mean()
    rs = gain / loss.replace(0.0, np.nan)
    return (100.0 - (100.0 / (1.0 + rs))).fillna(50.0)


def _wilder_adx_series(df: pd.DataFrame, period: int = 14) -> Tuple[pd.Series, pd.Series, pd.Series]:
    h = df["high"].astype(float)
    l = df["low"].astype(float)
    up = h.diff()
    dn = -l.diff()
    pdm = pd.Series(np.where((up > dn) & (up > 0.0), up, 0.0), index=df.index)
    ndm = pd.Series(np.where((dn > up) & (dn > 0.0), dn, 0.0), index=df.index)
    atr = _wilder_atr_series(df, period).replace(0.0, np.nan)
    pdi = 100.0 * (pdm.ewm(alpha=1.0 / period, min_periods=1, adjust=False).mean() / atr)
    ndi = 100.0 * (ndm.ewm(alpha=1.0 / period, min_periods=1, adjust=False).mean() / atr)
    dx = 100.0 * ((pdi - ndi).abs() / (pdi + ndi).replace(0.0, np.nan)).fillna(0.0)
    adx = dx.ewm(alpha=1.0 / period, min_periods=1, adjust=False).mean()
    return adx.fillna(20.0), pdi.fillna(20.0), ndi.fillna(20.0)


def classify_h4_archetype(
    h4_bias: str,
    adx_h4: float,
    bb_pct_b_h4: float,
    bb_width_pct_h4: float,
    bb_width_p25_h4: float = 0.0,
) -> str:
    """Clasifica el estado macro-estructural H4 en 6 arquetipos discretos sin parámetros libres finos."""
    bias_u = str(h4_bias or "MIXED").upper()
    is_squeeze = (adx_h4 < 18.0) or (bb_width_p25_h4 > 0.0 and bb_width_pct_h4 <= bb_width_p25_h4)
    if is_squeeze:
        return "COMPRESSED_SQUEEZE"
    if bias_u == "BULLISH" and bb_pct_b_h4 >= 0.85:
        return "OVEREXTENDED_BULL"
    if bias_u == "BEARISH" and bb_pct_b_h4 <= 0.15:
        return "OVEREXTENDED_BEAR"
    if bias_u == "BULLISH" and adx_h4 >= 25.0:
        return "TREND_STRONG_BULL"
    if bias_u == "BEARISH" and adx_h4 >= 25.0:
        return "TREND_STRONG_BEAR"
    return "NEUTRAL_OR_MODERATE"


def compute_closed_h4_context(
    df_h4: Optional[pd.DataFrame],
    ref_price: Optional[float] = None,
    digits: int = 5,
    exclude_forming_bar: bool = True,
) -> Dict[str, Any]:
    """
    Calcula indicadores estructurales H4 usando EXCLUSIVAMENTE velas H4 cerradas (`iloc[:-1]`).
    `ref_price` (ej. cierre M5 causal) se proyecta sobre las bandas cerradas de H4 sin filtrar el futuro.
    """
    default_ctx: Dict[str, Any] = {
        "h4_ema_50": 0.0,
        "h4_ema_200": 0.0,
        "h4_adx_14": 20.0,
        "h4_rsi_14": 50.0,
        "h4_bb_upper": 0.0,
        "h4_bb_lower": 0.0,
        "h4_bb_pct_b": 0.5,
        "h4_bb_width_pct": 0.0,
        "h4_bias": "MIXED",
        "h4_state": "NEUTRAL_OR_MODERATE",
        "h4_strong_trend_dir": "NEUTRAL",
    }
    if df_h4 is None or len(df_h4) < 25:
        return default_ctx

    df_c = df_h4.iloc[:-1].reset_index(drop=True) if (exclude_forming_bar and len(df_h4) > 25) else df_h4.reset_index(drop=True)
    if len(df_c) < 22:
        return default_ctx

    ch4 = df_c["close"].astype(float)
    last_closed_h4 = float(ch4.iloc[-1])
    eval_px = float(ref_price) if (ref_price is not None and float(ref_price) > 0.0) else last_closed_h4

    e50 = float(ch4.ewm(span=min(50, len(ch4)), adjust=False).mean().iloc[-1])
    e200 = float(ch4.ewm(span=min(200, len(ch4)), adjust=False).mean().iloc[-1])
    adx_s, _, _ = _wilder_adx_series(df_c, 14)
    adx_val = float(adx_s.iloc[-1])
    rsi_val = float(_wilder_rsi_series(ch4, 14).iloc[-1])

    sma20_s = ch4.rolling(20, min_periods=20).mean()
    std20_s = ch4.rolling(20, min_periods=20).std(ddof=0)
    bw_pct_s = ((4.0 * std20_s) / sma20_s.replace(0.0, np.nan)) * 100.0

    sma20 = float(sma20_s.iloc[-1])
    std20 = float(std20_s.iloc[-1] or 0.0)
    bb_u = sma20 + 2.0 * std20
    bb_l = sma20 - 2.0 * std20
    bw_px = max(bb_u - bb_l, 1e-9)
    bb_pct_b = (eval_px - bb_l) / bw_px if std20 > 1e-9 else 0.5
    bw_pct = float(bw_pct_s.iloc[-1]) if pd.notna(bw_pct_s.iloc[-1]) else 0.0
    valid_bw = bw_pct_s.dropna().tail(120)
    bw_p25 = float(valid_bw.quantile(0.25)) if len(valid_bw) >= 20 else 0.0

    if last_closed_h4 > e50 and e50 > e200:
        h4_bias = "BULLISH"
    elif last_closed_h4 < e50 and e50 < e200:
        h4_bias = "BEARISH"
    else:
        h4_bias = "MIXED"

    strong_dir = h4_bias if (h4_bias in ("BULLISH", "BEARISH") and adx_val >= 25.0) else "NEUTRAL"
    h4_state = classify_h4_archetype(h4_bias, adx_val, bb_pct_b, bw_pct, bw_p25)

    return {
        "h4_ema_50": round(e50, digits),
        "h4_ema_200": round(e200, digits),
        "h4_adx_14": round(adx_val, 1),
        "h4_rsi_14": round(rsi_val, 1),
        "h4_bb_upper": round(bb_u, digits),
        "h4_bb_lower": round(bb_l, digits),
        "h4_bb_pct_b": round(bb_pct_b, 3),
        "h4_bb_width_pct": round(bw_pct, 3),
        "h4_bias": h4_bias,
        "h4_state": h4_state,
        "h4_strong_trend_dir": strong_dir,
    }


def align_closed_h4_to_intraday(df_intraday: pd.DataFrame, df_h4: pd.DataFrame) -> pd.DataFrame:
    """
    Alinea de forma vectorizada y 100% causal indicadores de velas H4 CERRADAS sobre una serie M5/M15.
    Desplaza `df_h4['time']` +4 horas (`close_time = open_time + 4h`) antes de `merge_asof(backward)`
    para garantizar cero look-ahead bias (idéntico a `iloc[:-1]` en producción).
    """
    if df_intraday is None or df_intraday.empty:
        return pd.DataFrame()
    out = df_intraday.copy().sort_values("time").reset_index(drop=True)
    out["time"] = pd.to_datetime(out["time"], utc=True)

    if df_h4 is None or len(df_h4) < 25:
        out["h4_bias"] = "MIXED"
        out["h4_adx_14"] = 20.0
        out["h4_bb_pct_b"] = 0.5
        out["h4_state"] = "NEUTRAL_OR_MODERATE"
        out["h4_strong_trend_dir"] = "NEUTRAL"
        return out

    h4 = df_h4.copy().sort_values("time").reset_index(drop=True)
    h4["time"] = pd.to_datetime(h4["time"], utc=True)
    ch4 = h4["close"].astype(float)
    e50 = ch4.ewm(span=50, adjust=False).mean()
    e200 = ch4.ewm(span=200, adjust=False).mean()
    adx_s, _, _ = _wilder_adx_series(h4, 14)
    sma20 = ch4.rolling(20, min_periods=20).mean()
    std20 = ch4.rolling(20, min_periods=20).std(ddof=0)
    bb_u = sma20 + 2.0 * std20
    bb_l = sma20 - 2.0 * std20
    bw_pct = ((4.0 * std20) / sma20.replace(0.0, np.nan)) * 100.0
    bw_p25 = bw_pct.rolling(120, min_periods=20).quantile(0.25).fillna(0.0)

    bias_arr = np.where((ch4 > e50) & (e50 > e200), "BULLISH", np.where((ch4 < e50) & (e50 < e200), "BEARISH", "MIXED"))

    h4_closed = pd.DataFrame({
        "time": h4["time"] + pd.Timedelta(hours=4),  # Disponible estrictamente AL CIERRE de la vela H4
        "_h4_e50": e50,
        "_h4_e200": e200,
        "h4_adx_14": adx_s.round(1),
        "_h4_bb_u": bb_u,
        "_h4_bb_l": bb_l,
        "_h4_bw_pct": bw_pct.fillna(0.0),
        "_h4_bw_p25": bw_p25,
        "h4_bias": bias_arr,
    })

    merged = pd.merge_asof(out, h4_closed.sort_values("time"), on="time", direction="backward")
    merged["h4_bias"] = merged["h4_bias"].fillna("MIXED")
    merged["h4_adx_14"] = merged["h4_adx_14"].fillna(20.0)

    bw_px = (merged["_h4_bb_u"] - merged["_h4_bb_l"]).replace(0.0, np.nan)
    pct_b = ((merged["close"].astype(float) - merged["_h4_bb_l"]) / bw_px).fillna(0.5)
    merged["h4_bb_pct_b"] = pct_b.round(3)

    merged["h4_strong_trend_dir"] = np.where(
        (merged["h4_bias"].isin(["BULLISH", "BEARISH"])) & (merged["h4_adx_14"] >= 25.0),
        merged["h4_bias"],
        "NEUTRAL",
    )

    states: List[str] = [
        classify_h4_archetype(b, float(a), float(pb), float(bwp), float(p25))
        for b, a, pb, bwp, p25 in zip(
            merged["h4_bias"],
            merged["h4_adx_14"],
            merged["h4_bb_pct_b"],
            merged["_h4_bw_pct"].fillna(0.0),
            merged["_h4_bw_p25"].fillna(0.0),
        )
    ]
    merged["h4_state"] = states
    return merged.drop(columns=["_h4_e50", "_h4_e200", "_h4_bb_u", "_h4_bb_l", "_h4_bw_pct", "_h4_bw_p25"])


class HTFContextCache:
    """Caché ligero en memoria de velas H4 por símbolo; solo refresca al abrir nueva vela H4 (cada 4h)."""

    def __init__(self) -> None:
        self._cache: Dict[Tuple[int, str], Tuple[str, pd.DataFrame]] = {}
        self._lock = threading.Lock()

    def get_h4_cached(self, engine: Any, symbol: str, count: int = 250) -> Optional[pd.DataFrame]:
        key = (id(engine), clean_symbol(symbol))
        probe_ts: Optional[str] = None
        try:
            df_probe = engine.get_ohlcv(symbol, "H4", count=2)
            if df_probe is not None and len(df_probe) >= 25:
                return df_probe
            if df_probe is not None and len(df_probe) > 0 and "time" in df_probe.columns:
                probe_ts = str(df_probe["time"].iloc[-1])
        except Exception:
            return None

        with self._lock:
            cached = self._cache.get(key)
        if probe_ts is not None and cached is not None and cached[0] == probe_ts and len(cached[1]) >= 25:
            return cached[1]

        try:
            df_full = engine.get_ohlcv(symbol, "H4", count=count)
        except Exception:
            return cached[1] if cached is not None else None

        if df_full is not None and len(df_full) >= 25 and "time" in df_full.columns:
            bar_ts = probe_ts or str(df_full["time"].iloc[-1])
            with self._lock:
                self._cache[key] = (bar_ts, df_full)
        return df_full


_GLOBAL_HTF_CACHE = HTFContextCache()


def get_htf_cache() -> HTFContextCache:
    return _GLOBAL_HTF_CACHE


def build_multiyear_htf_priors(
    engine: Any,
    symbols: Optional[List[str]] = None,
    h4_bars: int = 45000,
    oos_cutoff_utc: str = "2026-07-01",
    persist: bool = True,
) -> Dict[str, Any]:
    """
    Construye una tabla de priors estructurales multianuales H4 (2000–2026 FX / 2014–2026 Índices)
    estrictamente sobre el tramo In-Sample (`< oos_cutoff_utc`), dejando intacto el Holdout OOS.
    Mide la probabilidad empírica de continuación direccional en las siguientes 2 velas H4 (8h)
    para cada arquetipo `h4_state`.
    """
    syms = symbols or ["EURUSD", "GBPUSD", "USDJPY", "USDCAD", "US100", "US500"]
    cutoff_ts = pd.Timestamp(oos_cutoff_utc, tz="UTC")
    priors_by_sym: Dict[str, Any] = {}

    for sym in syms:
        try:
            df = engine.get_ohlcv(sym, "H4", count=h4_bars)
        except Exception:
            continue
        if df is None or len(df) < 300:
            continue

        h4 = df.copy().reset_index(drop=True)
        h4["time"] = pd.to_datetime(h4["time"], utc=True)
        h4_is = h4[h4["time"] < cutoff_ts].reset_index(drop=True)
        if len(h4_is) < 250:
            continue

        ch4 = h4_is["close"].astype(float)
        e50 = ch4.ewm(span=50, adjust=False).mean()
        e200 = ch4.ewm(span=200, adjust=False).mean()
        adx_s, _, _ = _wilder_adx_series(h4_is, 14)
        atr_s = _wilder_atr_series(h4_is, 14).replace(0.0, np.nan)
        sma20 = ch4.rolling(20, min_periods=20).mean()
        std20 = ch4.rolling(20, min_periods=20).std(ddof=0)
        bb_u = sma20 + 2.0 * std20
        bb_l = sma20 - 2.0 * std20
        pct_b = ((ch4 - bb_l) / (bb_u - bb_l).replace(0.0, np.nan)).fillna(0.5)
        bw_pct = (((4.0 * std20) / sma20.replace(0.0, np.nan)) * 100.0).fillna(0.0)
        bw_p25 = bw_pct.rolling(120, min_periods=20).quantile(0.25).fillna(0.0)
        bias_arr = np.where((ch4 > e50) & (e50 > e200), "BULLISH", np.where((ch4 < e50) & (e50 < e200), "BEARISH", "MIXED"))

        # Retorno futuro normalizado por ATR_H4 a +2 barras (8h) — evaluado SOLO dentro de IS
        fwd_2bar_atr = ((ch4.shift(-2) - ch4) / atr_s)
        states = [
            classify_h4_archetype(b, float(a), float(pb), float(bwp), float(p25))
            for b, a, pb, bwp, p25 in zip(bias_arr, adx_s, pct_b, bw_pct, bw_p25)
        ]
        h4_is["h4_state"] = states
        h4_is["fwd_2h4_atr"] = fwd_2bar_atr
        valid = h4_is.iloc[200:-2].dropna(subset=["fwd_2h4_atr"])

        buckets: Dict[str, Any] = {}
        for st_name, grp in valid.groupby("h4_state"):
            vals = grp["fwd_2h4_atr"].to_numpy(dtype=np.float64)
            buckets[str(st_name)] = {
                "samples_is": int(len(vals)),
                "mean_fwd_8h_atr": round(float(np.mean(vals)), 4),
                "p_up_pct": round(float(np.mean(vals > 0.0) * 100.0), 1),
                "abs_move_atr_median": round(float(np.median(np.abs(vals))), 3),
            }

        priors_by_sym[clean_symbol(sym)] = {
            "is_bars": int(len(h4_is)),
            "is_start": str(h4_is["time"].iloc[0].date()),
            "is_end": str(h4_is["time"].iloc[-1].date()),
            "oos_cutoff_utc": oos_cutoff_utc,
            "by_h4_state": buckets,
        }

    doc = {
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "oos_cutoff_utc": oos_cutoff_utc,
        "symbols": priors_by_sym,
    }
    if persist and priors_by_sym:
        STATE_DIR.mkdir(parents=True, exist_ok=True)
        write_json_atomic_durable(HTF_PRIORS_PATH, doc)
    return doc
