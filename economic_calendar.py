"""
economic_calendar.py — Calendario Económico y Detector de Régimen de Mercado
Para el sistema SUPERMETATRADER — Upgrade "Trader Maestro Supremo"

Fuentes:
1. Financial Modeling Prep (FMP) API gratuita — 250 req/día
   Endpoint: https://financialmodelingprep.com/stable/economic-calendar
   Sin API key: funciona con clave demo limitada. Con clave: más eventos.
2. Fallback RSS Yahoo Finance para noticias de alto impacto
3. Detector de Régimen de Mercado (ATR relativo + ADX simple) usando pandas/numpy puros
"""

from __future__ import annotations

import datetime as dt
import json
import os
import re
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

# =====================================================================
# CONSTANTES
# =====================================================================

# Palabras clave de ALTO impacto que siempre bloquean entrada
HIGH_IMPACT_KEYWORDS = (
    "nonfarm", "nfp", "fomc", "fed rate", "interest rate decision",
    "cpi", "inflation", "gdp", "unemployment", "powell", "emergency",
    "boe rate", "ecb rate", "boj rate", "bank of canada", "rba rate",
    "retail sales", "pce", "jolts",
)

# Monedas relevantes para los 4 pares: EURUSD, GBPUSD, USDJPY, USDCAD
RELEVANT_CURRENCIES = {"USD", "EUR", "GBP", "JPY", "CAD"}

# Ventana de bloqueo duro alrededor de un evento de alto impacto (minutos) — estándar Prop Firm seguro
BLOCK_BEFORE_MINUTES = 30
BLOCK_AFTER_MINUTES = 30

# Cooldown extendido post-shock macro Tier-1 USD (CPI, NFP, FOMC, PPI, Retail Sales, PCE, GDP, ISM, Powell)
# Evita el régimen de latigazo post-noticia en activos empíricamente sensibles (EURUSD PF 0.61, USDJPY PF 0.14-0.69, US100 PF 0.48)
POST_SHOCK_EXTENDED_AFTER_MINUTES = 90
TIER1_MACRO_SHOCK_KEYWORDS = (
    "nonfarm", "non-farm", "nfp", "fomc", "federal funds", "fed rate",
    "interest rate", "rate decision", "press conference", "powell",
    "cpi", "ppi", "pce", "gdp", "retail sales", "unemployment", "ism",
)
POST_SHOCK_SENSITIVE_SYMBOLS = (
    "EURUSD", "USDJPY",
    "US100", "USTEC", "NAS100", "NDX",
    "US500", "SPX500", "US30", "DJ30",
)

STATE_DIR = Path(__file__).resolve().parent / "trader" / "state"
CALENDAR_STATE_PATH = STATE_DIR / "economic_calendar.json"
CALENDAR_CACHE_PATH = STATE_DIR / "ff_calendar_cache.json"


# =====================================================================
# ESCRITURA ATÓMICA JSON
# =====================================================================

def _write_json_atomic(path: Path, data: Any) -> None:
    from learning_engine import write_json_atomic_durable
    write_json_atomic_durable(path, data)


def _read_json_safe(path: Path, default: Any = None) -> Any:
    if not path.exists():
        return default
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except Exception:
        return default


# =====================================================================
# CLASE PRINCIPAL: EconomicCalendarFilter
# =====================================================================

class EconomicCalendarFilter:
    """
    Consulta el calendario económico en vivo:
    1. Fuente Primaria: ForexFactory / Fair Economy Media (JSON oficial gratuito y público en tiempo real, sin API key)
    2. Fuente Secundaria: Financial Modeling Prep (FMP) API (si el usuario provee FMP_API_KEY)
    
    Detecta eventos de alto impacto (NFP, CPI, Tasas de Interés, PIB, Powell, etc.) en las próximas horas
    y bloquea nuevas operaciones 20 minutos antes y 15 minutos después para proteger la cuenta.
    
    Uso:
        cal = EconomicCalendarFilter()
        result = cal.check_now()
        if result["block_new_entries"]:
            # No abrir trades — evento macro activo o inminente
            pass
    """

    FOREX_FACTORY_URL = "https://nfs.faireconomy.media/ff_calendar_thisweek.json"
    FMP_URL = "https://financialmodelingprep.com/stable/economic-calendar"
    DEMO_KEY = "demo"

    def __init__(self, fmp_api_key: str = "") -> None:
        self.api_key = fmp_api_key.strip()
        self._cache_ttl_minutes = 180  # Caché persistente 3h para evitar HTTP 429 en ForexFactory
        self._stale_fallback_minutes = 720  # Hasta 12h si el feed falla temporalmente
        self._last_fetch_time: Optional[dt.datetime] = None
        self._cached_events: List[Dict[str, Any]] = []
        self._source_used = "NONE"
        self._load_disk_cache()

    def _load_disk_cache(self) -> None:
        cached = _read_json_safe(CALENDAR_CACHE_PATH, None)
        if not isinstance(cached, dict):
            return
        ts_raw = cached.get("fetched_at_utc")
        events = cached.get("events")
        if not ts_raw or not isinstance(events, list) or not events:
            return
        try:
            fetched_dt = dt.datetime.fromisoformat(str(ts_raw))
            if fetched_dt.tzinfo is None:
                fetched_dt = fetched_dt.replace(tzinfo=dt.timezone.utc)
            age_min = (dt.datetime.now(dt.timezone.utc) - fetched_dt).total_seconds() / 60.0
            if age_min <= self._stale_fallback_minutes:
                self._cached_events = events
                self._last_fetch_time = fetched_dt
                self._source_used = str(cached.get("source") or "FOREX_FACTORY_CACHE")
        except Exception:
            pass

    def _save_disk_cache(self, events: List[Dict[str, Any]], source: str, fetched_at: dt.datetime) -> None:
        if not events:
            return
        _write_json_atomic(
            CALENDAR_CACHE_PATH,
            {
                "fetched_at_utc": fetched_at.isoformat(),
                "source": source,
                "count": len(events),
                "events": events,
            },
        )

    def _fetch_forexfactory_calendar(self) -> List[Dict[str, Any]]:
        """Consulta el feed oficial JSON gratuito de ForexFactory."""
        try:
            req = urllib.request.Request(
                self.FOREX_FACTORY_URL,
                headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) SUPERMETATRADER/2.0"}
            )
            with urllib.request.urlopen(req, timeout=4.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            if isinstance(data, list):
                self._source_used = "FOREX_FACTORY"
                return data
        except Exception:
            pass
        return []

    def _fetch_fmp_calendar(self, days_ahead: int = 1) -> List[Dict[str, Any]]:
        """Consulta FMP API (solo si hay API key real configurada)."""
        if not self.api_key or self.api_key == self.DEMO_KEY:
            return []
        now_utc = dt.datetime.now(dt.timezone.utc)
        from_date = now_utc.strftime("%Y-%m-%d")
        to_date = (now_utc + dt.timedelta(days=days_ahead)).strftime("%Y-%m-%d")
        
        url = f"{self.FMP_URL}?from={from_date}&to={to_date}&apikey={self.api_key}"
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "SUPERMETATRADER/2.0 (Economic Calendar)"}
            )
            with urllib.request.urlopen(req, timeout=4.0) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            if isinstance(data, list):
                self._source_used = "FMP"
                return data
        except Exception:
            pass
        return []

    @staticmethod
    def extract_symbol_currencies(symbol: Optional[str]) -> Optional[set]:
        """Extrae las divisas relevantes de un símbolo Forex/Metals (ej. EURUSD -> {'EUR', 'USD'})."""
        if not symbol:
            return None
        sym = str(symbol).upper().split(".")[0].strip()
        if len(sym) >= 6 and sym[:6].isalpha():
            c1, c2 = sym[:3], sym[3:6]
            found = {c for c in (c1, c2) if c in RELEVANT_CURRENCIES or len(c) == 3}
            if found:
                return found
        found = {c for c in RELEVANT_CURRENCIES if c in sym}
        if not found and (sym.startswith("US") or any(tok in sym for tok in ("NAS100", "USTEC", "NDX", "SPX", "DJ30"))):
            found.add("USD")
        return found or None

    @staticmethod
    def _is_post_shock_sensitive_symbol(symbol: Optional[str]) -> bool:
        if not symbol:
            return False
        sym_clean = re.sub(
            r"(?:micro|\.(?:0|conv|raw|r|m|ecn|pro|i|ft|std|a|b|micro))+$",
            "",
            str(symbol).strip().upper(),
        )
        return any(tok in sym_clean for tok in POST_SHOCK_SENSITIVE_SYMBOLS)

    @staticmethod
    def _is_tier1_macro_shock(event: Dict[str, Any]) -> bool:
        title = str(event.get("event") or event.get("title") or "").lower()
        return any(kw in title for kw in TIER1_MACRO_SHOCK_KEYWORDS)

    def _is_high_impact(self, event: Dict[str, Any], allowed_currencies: Optional[set] = None) -> bool:
        """
        Determina si un evento es realmente de alto impacto para las divisas relevantes.
        Evita falsos positivos promoviendo discursos de impacto 'Low' (ej. FOMC Member Speaks).
        """
        currency = str(event.get("country") or event.get("currency") or "").upper()
        impact = str(event.get("impact", "")).lower().strip()
        title = str(event.get("title") or event.get("event") or "").lower()

        active_currencies = allowed_currencies if allowed_currencies else RELEVANT_CURRENCIES
        if currency not in active_currencies or currency not in RELEVANT_CURRENCIES:
            return False

        # ForexFactory etiqueta explícitamente High / Medium / Low / Holiday / Non-Economic
        if impact == "high":
            return True
        if impact in ("low", "holiday", "non-economic", "none"):
            return False
        if impact == "medium":
            # En impacto Medium solo escalamos lanzamientos macro reales (no simples discursos)
            is_speech = any(s in title for s in ("speaks", "speech", "remarks", "testifies"))
            if is_speech:
                return False
            hard_macro = ("cpi", "nfp", "non-farm", "payroll", "interest rate", "rate decision", "fomc statement", "gdp", "pce")
            return any(kw in title for kw in hard_macro)

        # Feed sin etiqueta de impacto: usar palabras clave
        return any(kw in title for kw in HIGH_IMPACT_KEYWORDS)

    def _parse_event_minutes(self, event: Dict[str, Any]) -> Optional[float]:
        """Calcula los minutos restantes hasta el evento soportando formatos ISO ForexFactory y FMP."""
        date_str = str(event.get("date") or event.get("datetime") or "")
        if not date_str:
            return None
        
        now_utc = dt.datetime.now(dt.timezone.utc)
        
        # Formato ISO ForexFactory: "2026-11-12T02:00:00-05:00"
        try:
            ev_dt = dt.datetime.fromisoformat(date_str)
            if ev_dt.tzinfo is None:
                ev_dt = ev_dt.replace(tzinfo=dt.timezone.utc)
            return (ev_dt - now_utc).total_seconds() / 60.0
        except Exception:
            pass
        
        # Formatos FMP estándar
        for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d"):
            try:
                ev_dt = dt.datetime.strptime(date_str, fmt).replace(tzinfo=dt.timezone.utc)
                return (ev_dt - now_utc).total_seconds() / 60.0
            except ValueError:
                continue
        return None

    def get_upcoming_high_impact(
        self,
        force_refresh: bool = False,
        symbol: Optional[str] = None,
        currencies: Optional[set] = None,
        lookback_minutes: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """
        Retorna lista de eventos de alto impacto en las próximas 6 horas o en los últimos `lookback_minutes` minutos.
        Si se especifica `symbol` o `currencies`, filtra únicamente los eventos de esas divisas.
        """
        now = dt.datetime.now(dt.timezone.utc)
        should_refresh = (
            force_refresh
            or self._last_fetch_time is None
            or (now - self._last_fetch_time).total_seconds() > self._cache_ttl_minutes * 60
        )

        if should_refresh:
            # 1. Intentar ForexFactory (primaria, gratuita y en tiempo real)
            raw = self._fetch_forexfactory_calendar()
            # 2. Si falla, intentar FMP si hay key válida
            if not raw and self.api_key and self.api_key != self.DEMO_KEY:
                raw = self._fetch_fmp_calendar(days_ahead=1)
            if raw:
                self._cached_events = raw
                self._last_fetch_time = now
                self._save_disk_cache(raw, self._source_used, now)
            elif self._cached_events:
                # Preservar eventos en disco hasta 12h si ForexFactory da HTTP 429 temporalmente
                self._source_used = "FOREX_FACTORY_CACHED"
                self._last_fetch_time = now - dt.timedelta(minutes=max(0, self._cache_ttl_minutes - 15))
            else:
                self._source_used = "NONE"
                self._last_fetch_time = now - dt.timedelta(minutes=max(0, self._cache_ttl_minutes - 5))

        allowed_currencies = (
            {str(c).upper() for c in currencies}
            if currencies
            else self.extract_symbol_currencies(symbol)
        )
        eff_lookback = max(BLOCK_AFTER_MINUTES, int(lookback_minutes or BLOCK_AFTER_MINUTES))

        upcoming = []
        for ev in self._cached_events:
            if not self._is_high_impact(ev, allowed_currencies=allowed_currencies):
                continue

            mins = self._parse_event_minutes(ev)
            if mins is None:
                continue

            # Incluir eventos que ocurrirán en las próximas 6 horas (+360 min) o en el lookback post-evento
            if -eff_lookback <= mins <= 360:
                title = ev.get("title") or ev.get("event") or "Evento Macro"
                currency = (ev.get("country") or ev.get("currency") or "?").upper()
                upcoming.append({
                    "event": title,
                    "currency": currency,
                    "impact": ev.get("impact", "High"),
                    "minutes_to_event": round(mins, 1),
                    "date_raw": ev.get("date"),
                    "forecast": ev.get("forecast") or ev.get("estimate"),
                    "previous": ev.get("previous"),
                })

        return sorted(upcoming, key=lambda x: x["minutes_to_event"])

    def check_now(
        self,
        force_refresh: bool = False,
        symbol: Optional[str] = None,
        currencies: Optional[set] = None,
        fail_closed_if_unavailable: bool = False,
        post_shock_cooldown_minutes: int = POST_SHOCK_EXTENDED_AFTER_MINUTES,
    ) -> Dict[str, Any]:
        """
        Verifica si hay eventos de alto impacto que justifiquen bloquear nuevas entradas:
        1. Bloqueo duro global: [-BLOCK_AFTER_MINUTES, +BLOCK_BEFORE_MINUTES] (-30m / +30m) para Prop Firm.
        2. Fail-closed Prop Firm: si `fail_closed_if_unavailable=True` y el feed/caché está vacío, bloquea nuevas entradas.
        3. Cooldown extendido post-shock Tier-1 USD (ej. 90m): protege activos sensibles (EURUSD, USDJPY, US100/US500/US30)
           tras CPI/NFP/FOMC/PPI/Retail/PCE/GDP sin frenar pares resilientes como USDCAD tras el bloqueo duro de 30m.
        """
        now_ven = dt.datetime.now(dt.timezone.utc) - dt.timedelta(hours=4)
        eff_post_shock = max(BLOCK_AFTER_MINUTES, int(post_shock_cooldown_minutes or BLOCK_AFTER_MINUTES))
        upcoming = self.get_upcoming_high_impact(
            force_refresh=force_refresh,
            symbol=symbol,
            currencies=currencies,
            lookback_minutes=eff_post_shock,
        )

        calendar_unavailable = not bool(self._cached_events)
        imminent = [e for e in upcoming if -BLOCK_AFTER_MINUTES <= e["minutes_to_event"] <= BLOCK_BEFORE_MINUTES]
        reduce_zone = [e for e in upcoming if BLOCK_BEFORE_MINUTES < e["minutes_to_event"] <= 60]
        post_shock_events: List[Dict[str, Any]] = []
        if symbol and self._is_post_shock_sensitive_symbol(symbol) and eff_post_shock > BLOCK_AFTER_MINUTES:
            post_shock_events = [
                e for e in upcoming
                if (-eff_post_shock <= e["minutes_to_event"] < -BLOCK_AFTER_MINUTES)
                and str(e.get("currency", "")).upper() == "USD"
                and self._is_tier1_macro_shock(e)
            ]

        fail_closed_triggered = bool(fail_closed_if_unavailable and calendar_unavailable)
        block = (len(imminent) > 0) or (len(post_shock_events) > 0) or fail_closed_triggered
        block_reason = ""
        if len(imminent) > 0:
            ev = imminent[0]
            if ev["minutes_to_event"] >= 0:
                block_reason = (
                    f"🚨 BLOQUEO PROP FIRM: {ev['event']} ({ev['currency']}) en {ev['minutes_to_event']:.0f} min. "
                    f"Ventana de protección activa ({BLOCK_BEFORE_MINUTES}min antes/{BLOCK_AFTER_MINUTES}min después)."
                )
            else:
                block_reason = (
                    f"🚨 BLOQUEO PROP FIRM: {ev['event']} ({ev['currency']}) ocurrió hace {abs(ev['minutes_to_event']):.0f} min. "
                    f"Esperando absorción de volatilidad post-evento ({BLOCK_AFTER_MINUTES}min)."
                )
        elif len(post_shock_events) > 0:
            ev = post_shock_events[0]
            block_reason = (
                f"🛡️ POST-MACRO SHOCK COOLDOWN ({str(symbol).upper()}): {ev['event']} ({ev['currency']}) ocurrió hace "
                f"{abs(ev['minutes_to_event']):.0f} min — protección extendida {eff_post_shock}m activa para evitar latigazos post-dato."
            )
        elif fail_closed_triggered:
            block_reason = (
                "🚨 BLOQUEO FAIL-CLOSED PROP FIRM: Calendario macroeconómico no disponible (sin caché válida). "
                "Entradas pausadas automáticamente para no violar reglas de noticias."
            )

        size_multiplier = 0.0 if block else (0.5 if reduce_zone else 1.0)
        result = {
            "checked_at_venezuela": now_ven.strftime("%Y-%m-%d %H:%M:%S"),
            "symbol_filter": str(symbol).upper() if symbol else "ALL",
            "block_new_entries": block,
            "block_reason": block_reason,
            "imminent_events": imminent,
            "post_shock_events": post_shock_events,
            "upcoming_events": upcoming,
            "reduce_size_events": reduce_zone,
            "size_multiplier": size_multiplier,
            "source": self._source_used if self._cached_events else "NO_DATA",
            "calendar_unavailable_warning": calendar_unavailable,
            "fail_closed_triggered": fail_closed_triggered,
            "api_key_configured": bool(self.api_key and self.api_key != self.DEMO_KEY),
        }

        if not symbol and not currencies:
            _write_json_atomic(CALENDAR_STATE_PATH, result)
        return result


# =====================================================================
# DETECTOR DE RÉGIMEN DE MERCADO
# =====================================================================

class MarketRegimeDetector:
    """
    Detecta el régimen actual del mercado usando pandas/numpy puros (sin talib):
    - ATR relativo: volatilidad actual vs. promedio histórico
    - ADX simple: fuerza de tendencia vs. rango
    - Bollinger Bandwidth: compresión vs. expansión
    
    Regímenes:
    - TRENDING_STRONG: Tendencia clara, operar en dirección del trend
    - TRENDING_NORMAL: Tendencia moderada, estrategia ORB funciona bien
    - RANGING_NORMAL: Mercado lateral normal, ORB con más falsos positivos
    - RANGING_TIGHT: Rango comprimido (antes de expansión), reducir tamaño
    - HIGH_VOLATILITY: ATR > 2.5x normal, posible noticia o evento, cuidado
    """

    def __init__(self, atr_period: int = 14, adx_period: int = 14, lookback: int = 50) -> None:
        self.atr_period = atr_period
        self.adx_period = adx_period
        self.lookback = lookback

    def _compute_atr(self, df: pd.DataFrame) -> pd.Series:
        high = df["high"]
        low = df["low"]
        prev_close = df["close"].shift(1)
        tr = pd.concat([
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs()
        ], axis=1).max(axis=1)
        return tr.ewm(alpha=1.0 / self.atr_period, min_periods=self.atr_period, adjust=False).mean().bfill()

    def _compute_adx(self, df: pd.DataFrame) -> Tuple[pd.Series, pd.Series, pd.Series]:
        """Calcula ADX, +DI, -DI usando pandas puro."""
        high = df["high"]
        low = df["low"]
        close = df["close"]
        
        # True Range
        prev_close = close.shift(1)
        tr = pd.concat([
            high - low,
            (high - prev_close).abs(),
            (low - prev_close).abs()
        ], axis=1).max(axis=1)
        
        # Directional Movement
        up_move = high - high.shift(1)
        down_move = low.shift(1) - low
        
        pos_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0.0)
        neg_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0.0)
        
        pos_dm_s = pd.Series(pos_dm, index=df.index)
        neg_dm_s = pd.Series(neg_dm, index=df.index)
        
        # Smooth with EWM
        alpha = 1.0 / self.adx_period
        atr_s = tr.ewm(alpha=alpha, min_periods=self.adx_period, adjust=False).mean()
        pos_di = 100.0 * pos_dm_s.ewm(alpha=alpha, adjust=False).mean() / atr_s.replace(0, np.nan)
        neg_di = 100.0 * neg_dm_s.ewm(alpha=alpha, adjust=False).mean() / atr_s.replace(0, np.nan)
        
        dx = 100.0 * (pos_di - neg_di).abs() / (pos_di + neg_di).replace(0, np.nan)
        adx = dx.ewm(alpha=alpha, adjust=False).mean().fillna(20.0)
        
        return adx.fillna(20.0), pos_di.fillna(20.0), neg_di.fillna(20.0)

    def _compute_bb_bandwidth(self, df: pd.DataFrame, period: int = 20) -> pd.Series:
        """Bollinger Band Width = (Upper - Lower) / Middle × 100"""
        close = df["close"]
        mid = close.rolling(period, min_periods=5).mean().bfill()
        std = close.rolling(period, min_periods=5).std().bfill()
        upper = mid + 2.0 * std
        lower = mid - 2.0 * std
        return ((upper - lower) / mid.replace(0, np.nan)).fillna(0.0) * 100.0

    def detect(self, df_m5: pd.DataFrame, symbol: str = "") -> Dict[str, Any]:
        """
        Analiza el DataFrame M5 y devuelve el régimen de mercado actual.
        
        Args:
            df_m5: DataFrame con columnas open/high/low/close/volume (al menos 100 velas M5)
            symbol: Símbolo para logging
            
        Returns:
            dict con regime, atr_ratio, adx, bb_width, recommended_action, size_multiplier
        """
        if df_m5 is None or len(df_m5) < 30:
            return {
                "regime": "UNKNOWN",
                "regime_es": "Datos insuficientes",
                "atr_ratio": 1.0,
                "adx": 20.0,
                "bb_width": 0.0,
                "size_multiplier": 1.0,
                "allow_new_entries": True,
                "recommended_action": "NORMAL",
                "analysis": "Datos insuficientes para detectar régimen.",
            }

        # Excluir siempre la vela M5 viva en formación (`iloc[-1]`) para que lecturas a +2s de apertura
        # no sesguen ATR, ADX ni Bollinger Bandwidth a la baja y mantengan paridad exacta con backtest.
        df_src = df_m5.iloc[:-1] if len(df_m5) > 31 else df_m5
        df = df_src.copy().tail(max(self.lookback + self.atr_period + 10, 100))
        
        # 1. ATR Relativo
        atr_series = self._compute_atr(df)
        atr_current = float(atr_series.iloc[-1])
        atr_hist_mean = float(atr_series.tail(self.lookback).mean())
        atr_hist_mean = atr_hist_mean if atr_hist_mean > 0 else 1e-9
        atr_ratio = round(atr_current / atr_hist_mean, 2)
        
        # 2. ADX (fuerza de tendencia)
        adx_series, pdi_series, ndi_series = self._compute_adx(df)
        adx_val = round(float(adx_series.iloc[-1]), 1)
        pdi_val = round(float(pdi_series.iloc[-1]), 1)
        ndi_val = round(float(ndi_series.iloc[-1]), 1)
        trend_direction = "BULLISH" if pdi_val > ndi_val else "BEARISH"
        
        # 3. Bollinger Bandwidth
        bb_width = round(float(self._compute_bb_bandwidth(df).iloc[-1]), 2)
        
        # 4. Clasificar régimen
        if atr_ratio >= 2.5:
            regime = "HIGH_VOLATILITY"
            regime_es = "Alta Volatilidad (posible noticia/evento)"
            allow_entries = False
            size_mult = 0.0  # No operar
            action = "SKIP — Volatilidad extrema, riesgo de spread y slippage"
        elif adx_val >= 35 and atr_ratio >= 1.1:
            regime = "TRENDING_STRONG"
            regime_es = f"Tendencia Fuerte {trend_direction} (ADX={adx_val})"
            allow_entries = True
            size_mult = 1.0
            action = f"OPERAR — Tendencia institucional fuerte, ORB en dirección {trend_direction}"
        elif adx_val >= 20:
            regime = "TRENDING_NORMAL"
            regime_es = f"Tendencia Moderada {trend_direction} (ADX={adx_val})"
            allow_entries = True
            size_mult = 1.0
            action = "OPERAR — Régimen normal, pipeline de 11 agentes en máxima eficiencia"
        elif bb_width < 0.3 and adx_val < 20:
            regime = "RANGING_TIGHT"
            regime_es = f"Rango Comprimido / Acumulación (BB Width={bb_width}%)"
            allow_entries = True
            size_mult = 0.5  # Reducir tamaño — mayor probabilidad de fakeout
            action = "PRECAUCIÓN — Rango comprimido. ORB con mayor riesgo de fakeout. Tamaño 50%"
        else:
            regime = "RANGING_NORMAL"
            regime_es = f"Rango Normal (ADX={adx_val})"
            allow_entries = True
            size_mult = 0.75
            action = "NORMAL — Mercado lateral, confirmar ruptura ORB con volumen antes de entrar"
        
        return {
            "symbol": symbol,
            "regime": regime,
            "regime_es": regime_es,
            "atr_current": round(atr_current, 6),
            "atr_historical_mean": round(atr_hist_mean, 6),
            "atr_ratio": atr_ratio,
            "adx": adx_val,
            "pdi": pdi_val,
            "ndi": ndi_val,
            "trend_direction": trend_direction,
            "bb_width_pct": bb_width,
            "allow_new_entries": allow_entries,
            "size_multiplier": size_mult,
            "recommended_action": action,
            "analysis": (
                f"ATR ratio={atr_ratio}x histórico | ADX={adx_val} (+DI={pdi_val}, -DI={ndi_val}) | "
                f"BB Width={bb_width}% | Régimen: {regime_es}"
            ),
        }


# =====================================================================
# INSTANCIA GLOBAL (singleton)
# =====================================================================

_global_calendar: Optional[EconomicCalendarFilter] = None


def get_economic_calendar(fmp_api_key: str = "") -> EconomicCalendarFilter:
    global _global_calendar
    if _global_calendar is None:
        # Intentar cargar API key del .env si existe
        env_key = os.environ.get("FMP_API_KEY", fmp_api_key)
        _global_calendar = EconomicCalendarFilter(fmp_api_key=env_key)
    return _global_calendar


_global_regime_detector: Optional[MarketRegimeDetector] = None


def get_regime_detector() -> MarketRegimeDetector:
    global _global_regime_detector
    if _global_regime_detector is None:
        _global_regime_detector = MarketRegimeDetector()
    return _global_regime_detector


# =====================================================================
# FUNCIÓN DE CONVENIENCIA PARA EL PIPELINE
# =====================================================================

def run_master_prefilter(df_m5: pd.DataFrame, symbol: str = "", fmp_api_key: str = "") -> Dict[str, Any]:
    """
    Ejecuta el pre-filtro maestro combinando:
    1. Calendario económico (bloqueo de eventos de alto impacto)
    2. Detector de régimen (clasificación del mercado)
    
    Returns:
        dict con:
        - allow_trade: True si se puede abrir un nuevo trade
        - block_reasons: Lista de razones de bloqueo
        - size_multiplier: Multiplicador de tamaño (1.0 = normal, 0.5 = reducir, 0.0 = skip)
        - calendar: resultado del calendario
        - regime: resultado del detector de régimen
    """
    # 1. Calendario económico filtrado por divisas del símbolo evaluado
    cal = get_economic_calendar(fmp_api_key)
    cal_result = cal.check_now(symbol=symbol)
    
    # 2. Régimen de mercado
    regime_det = get_regime_detector()
    regime_result = regime_det.detect(df_m5, symbol=symbol)
    
    # 3. Decisión combinada
    block_reasons = []
    size_mult = regime_result["size_multiplier"]
    
    if cal_result["block_new_entries"]:
        block_reasons.append(cal_result["block_reason"])
        size_mult = 0.0
    
    if not regime_result["allow_new_entries"]:
        block_reasons.append(f"Régimen: {regime_result['recommended_action']}")
        size_mult = 0.0
    
    # Avisos no bloqueantes y reducción efectiva de tamaño ante eventos en 20-60 min
    warnings = []
    if cal_result["reduce_size_events"] and size_mult > 0:
        size_mult = min(size_mult, float(cal_result.get("size_multiplier", 0.5)))
        ev = cal_result["reduce_size_events"][0]
        warnings.append(
            f"⚠️ Evento próximo en {ev['minutes_to_event']:.0f} min: {ev['event']} ({ev['currency']}). "
            f"Tamaño reducido automáticamente a {size_mult:.2f}x."
        )
    
    return {
        "allow_trade": len(block_reasons) == 0,
        "block_reasons": block_reasons,
        "warnings": warnings,
        "size_multiplier": round(size_mult, 2),
        "calendar": cal_result,
        "regime": regime_result,
        "summary": (
            block_reasons[0] if block_reasons
            else f"✅ Libre de eventos | Régimen: {regime_result['regime_es']} | Multiplicador: {size_mult}x"
        ),
    }


# =====================================================================
# MOTOR DINÁMICO DST POR ZONA HORARIA (LONDRES / NY / FRANKFURT / TOKIO)
# =====================================================================

_TZ_LONDON = ZoneInfo("Europe/London")
_TZ_BERLIN = ZoneInfo("Europe/Berlin")
_TZ_NY = ZoneInfo("America/New_York")


def get_dst_session_open_hours_utc(dt_utc: Optional[dt.datetime] = None) -> Set[int]:
    """
    Devuelve el conjunto exacto de horas UTC óptimas Post-Apertura ajustadas
    dinámicamente por horario de verano/invierno (DST):
    - Tokio: {1, 2} UTC (10:00-11:59 JST · 21:00-22:59 VNZ todo el año).
    - Euro/Londres: en verano BST (+1) usa {7} UTC (08:00 BST London Open);
      en invierno GMT (+0) usa {7, 8} UTC (08:00 CET Frankfurt + 08:00 GMT London Open).
    - Nueva York: {13, 14} UTC (09:00-10:59 EDT verano / 08:00-09:59 EST invierno).
    """
    now_u = dt_utc or dt.datetime.now(dt.timezone.utc)
    if now_u.tzinfo is None:
        now_u = now_u.replace(tzinfo=dt.timezone.utc)
    else:
        now_u = now_u.astimezone(dt.timezone.utc)

    ny_off = int(now_u.astimezone(_TZ_NY).utcoffset().total_seconds() // 3600)
    lon_off = int(now_u.astimezone(_TZ_LONDON).utcoffset().total_seconds() // 3600)
    ber_off = int(now_u.astimezone(_TZ_BERLIN).utcoffset().total_seconds() // 3600)
    lon_open = (8 - lon_off) % 24  # 7 BST (verano), 8 GMT (invierno)
    fra_open = (8 - ber_off) % 24  # 6 CEST (verano), 7 CET (invierno)

    # En verano BST lon_open=7 cubre Europa; en invierno GMT fra_open=7 evita duplicar entrada en 08:00 UTC sobre caja 07:00
    euro_hrs = {lon_open} if lon_off == 1 else {fra_open}
    # En verano EDT (ny_off=-4) 13-14 UTC rinden positivo; en invierno EST (ny_off=-5) solo 13 UTC (08:00 EST) retiene edge limpio
    ny_hrs = {13, 14} if ny_off == -4 else {13}
    return {1, 2} | euro_hrs | ny_hrs


def get_dst_session_profile(dt_utc: Optional[dt.datetime] = None) -> Dict[str, Any]:
    """
    Perfil horario DST completo sincronizado entre backtest, 11 agentes, Centinela y Telegram.
    """
    now_u = dt_utc or dt.datetime.now(dt.timezone.utc)
    if now_u.tzinfo is None:
        now_u = now_u.replace(tzinfo=dt.timezone.utc)
    else:
        now_u = now_u.astimezone(dt.timezone.utc)

    now_ven = (now_u - dt.timedelta(hours=4)).replace(tzinfo=None)
    lon_local = now_u.astimezone(_TZ_LONDON)
    ny_local = now_u.astimezone(_TZ_NY)
    lon_off = int(lon_local.utcoffset().total_seconds() // 3600)
    ny_off = int(ny_local.utcoffset().total_seconds() // 3600)

    open_hours = get_dst_session_open_hours_utc(now_u)
    in_open = now_u.hour in open_hours
    is_rollover = now_u.hour in (21, 22, 23)
    season_label = f"{'BST' if lon_off == 1 else 'GMT'}/{'EDT' if ny_off == -4 else 'EST'}"

    # Ventanas contiguas en hora Venezuela (UTC-4)
    # Nota cuantitativa (Walk-Forward IS/Val/OOS): USDCAD (par norteamericano) tiene bancos US/CAD cerrados
    # en Frankfurt/Londres (-20.9R histórico) y opera con ventaja real en apertura NY (IS+Val PF 1.27, OOS PF 1.77).
    if lon_off == 1:
        euro_vnz = (3, 0, 4, 0, f"Londres Open DST (08:00 BST · {season_label})", ["EURUSD", "GBPUSD"])
    else:
        euro_vnz = (3, 0, 4, 0, f"Frankfurt Open DST (08:00 CET · {season_label})", ["EURUSD", "GBPUSD"])

    ny_lbl = "NY Open DST (09:00-11:00 EDT)" if ny_off == -4 else "NY Open EST (08:00-09:00 EST)"
    ny_vnz = (9, 0, 11, 0, ny_lbl, ["EURUSD", "GBPUSD", "USDCAD", "USDJPY"]) if ny_off == -4 else (9, 0, 10, 0, ny_lbl, ["EURUSD", "GBPUSD", "USDCAD", "USDJPY"])
    tyo_vnz = (21, 0, 23, 0, "Tokio Post-Apertura (10:00-12:00 JST · Solo USDJPY ORB)", ["USDJPY"])

    # Orden de anclaje ORB diario en UTC: siempre primero NY (13/14), luego Londres/Euro, luego 00:00
    anchor_hours_utc = (13, 7, 8, 0) if ny_off == -5 else (13, 14, 7, 6, 0)

    pre_open_block_hours = ({(h - 1) % 24 for h in open_hours} | {20}) - open_hours
    in_pre_open_block = now_u.hour in pre_open_block_hours

    return {
        "utc_time": now_u,
        "venezuela_time": now_ven,
        "hour_utc": now_u.hour,
        "london_offset_h": lon_off,
        "ny_offset_h": ny_off,
        "season_label": season_label,
        "open_hours_utc": sorted(open_hours),
        "pre_open_block_hours_utc": sorted(pre_open_block_hours),
        "anchor_hours_utc": anchor_hours_utc,
        "tokyo_orb_symbols": ("USDJPY",),
        "in_open_window": in_open,
        "in_pre_open_block": in_pre_open_block,
        "is_rollover_utc": is_rollover,
        "windows_vnz": [euro_vnz, ny_vnz, tyo_vnz],
    }


_US_INDEX_TOKENS = ("US100", "USTEC", "NAS100", "NDX", "US500", "SPX500", "US30", "DJ30")


def is_us_index_symbol(symbol: str) -> bool:
    """Detecta si un símbolo corresponde a un índice bursátil estadounidense (US100, US500, US30, etc.)."""
    sym_clean = re.sub(
        r"(?:micro|\.(?:0|conv|raw|r|m|ecn|pro|i|ft|std|a|b|micro))+$",
        "",
        str(symbol or "").strip().upper(),
    )
    return any(tok in sym_clean for tok in _US_INDEX_TOKENS)


_EU_INDEX_TOKENS = ("GER30", "GER40", "DE40", "DAX", "UK100", "FRA40", "EU50")


def is_eu_index_symbol(symbol: str) -> bool:
    """Detecta si un símbolo corresponde a un índice bursátil europeo (GER30/DAX, UK100, FRA40, EU50)."""
    sym_clean = re.sub(
        r"(?:micro|\.(?:0|conv|raw|r|m|ecn|pro|i|ft|std|a|b|micro))+$",
        "",
        str(symbol or "").strip().upper(),
    )
    return any(tok in sym_clean for tok in _EU_INDEX_TOKENS)


def _easter_sunday(year: int) -> dt.date:
    """Algoritmo gregoriano anónimo para Domingo de Pascua (cálculo exacto de Good Friday)."""
    a = year % 19
    b = year // 100
    c = year % 100
    d = b // 4
    e = b % 4
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i = c // 4
    k = c % 4
    l = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * l) // 451
    month = (h + l - 7 * m + 114) // 31
    day = ((h + l - 7 * m + 114) % 31) + 1
    return dt.date(year, month, day)


def _observed_us_holiday(d: dt.date) -> dt.date:
    """Si un feriado cae sábado se observa el viernes; si cae domingo, el lunes."""
    if d.weekday() == 5:
        return d - dt.timedelta(days=1)
    if d.weekday() == 6:
        return d + dt.timedelta(days=1)
    return d


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> dt.date:
    """n-ésimo día de semana (0=Lun..6=Dom) en el mes dado."""
    first = dt.date(year, month, 1)
    offset = (weekday - first.weekday()) % 7
    return first + dt.timedelta(days=offset + 7 * (n - 1))


def _last_weekday(year: int, month: int, weekday: int) -> dt.date:
    """Último día de semana (0=Lun..6=Dom) en el mes dado."""
    nxt = dt.date(year + (month // 12), (month % 12) + 1, 1) - dt.timedelta(days=1)
    offset = (nxt.weekday() - weekday) % 7
    return nxt - dt.timedelta(days=offset)


def get_nyse_holiday_status(ny_date: dt.date) -> Tuple[bool, bool, str]:
    """
    Retorna `(is_holiday, is_early_close, label)` para el calendario oficial NYSE cash.
    Cubre los 10 feriados completos y los cierres tempranos (13:00 NY: Black Friday, Jul 3, Dec 24).
    """
    y = ny_date.year
    holidays: Dict[dt.date, str] = {
        _observed_us_holiday(dt.date(y, 1, 1)): "New Year's Day",
        _nth_weekday(y, 1, 0, 3): "MLK Jr. Day",
        _nth_weekday(y, 2, 0, 3): "Presidents' Day",
        _easter_sunday(y) - dt.timedelta(days=2): "Good Friday",
        _last_weekday(y, 5, 0): "Memorial Day",
        _observed_us_holiday(dt.date(y, 6, 19)): "Juneteenth",
        _observed_us_holiday(dt.date(y, 7, 4)): "Independence Day",
        _nth_weekday(y, 9, 0, 1): "Labor Day",
        _nth_weekday(y, 11, 3, 4): "Thanksgiving Day",
        _observed_us_holiday(dt.date(y, 12, 25)): "Christmas Day",
    }
    if ny_date in holidays:
        return True, False, holidays[ny_date]

    thanksgiving = _nth_weekday(y, 11, 3, 4)
    early_closes: Dict[dt.date, str] = {
        thanksgiving + dt.timedelta(days=1): "Day After Thanksgiving (13:00 NY)",
    }
    jul3 = dt.date(y, 7, 3)
    if jul3.weekday() < 4:
        early_closes[jul3] = "Independence Day Eve (13:00 NY)"
    dec24 = dt.date(y, 12, 24)
    if dec24.weekday() < 4:
        early_closes[dec24] = "Christmas Eve (13:00 NY)"

    if ny_date in early_closes:
        return False, True, early_closes[ny_date]
    return False, False, ""


def get_nyse_cash_open_window_utc(dt_utc: Optional[dt.datetime] = None) -> Dict[str, Any]:
    """
    Calcula la ventana exacta de apertura cash de NYSE (09:30–11:30 America/New_York)
    con ajuste automático DST (13:30–15:30 UTC en EDT verano / 14:30–16:30 UTC en EST invierno)
    y respeto estricto de feriados y cierres tempranos NYSE.
    """
    now_u = dt_utc or dt.datetime.now(dt.timezone.utc)
    if now_u.tzinfo is None:
        now_u = now_u.replace(tzinfo=dt.timezone.utc)
    else:
        now_u = now_u.astimezone(dt.timezone.utc)

    ny_local = now_u.astimezone(_TZ_NY)
    ny_open_local = ny_local.replace(hour=9, minute=30, second=0, microsecond=0)
    ny_open_utc = ny_open_local.astimezone(dt.timezone.utc)
    ny_min_of_day = ny_local.hour * 60 + ny_local.minute
    is_weekday = ny_local.weekday() < 5
    is_nyse_holiday, is_nyse_early_close, holiday_name = get_nyse_holiday_status(ny_local.date())
    market_open_day = is_weekday and (not is_nyse_holiday)

    in_nyse_window = market_open_day and (9 * 60 + 30 <= ny_min_of_day < 11 * 60 + 30)
    in_ib30_window = market_open_day and (10 * 60 <= ny_min_of_day < 12 * 60 + 40)
    in_moc_window = market_open_day and (not is_nyse_early_close) and (ny_local.weekday() < 4) and (15 * 60 + 25 <= ny_min_of_day < 15 * 60 + 40)
    in_moc_close_window = market_open_day and (ny_min_of_day >= 15 * 60 + 55)
    in_nyse_extended_window = in_nyse_window or in_ib30_window or in_moc_window
    in_first_3m = market_open_day and (9 * 60 + 30 <= ny_min_of_day < 9 * 60 + 33)
    ny_off = int(ny_local.utcoffset().total_seconds() // 3600)
    return {
        "open_hour_utc": ny_open_utc.hour,
        "open_minute_utc": ny_open_utc.minute,
        "ny_local_str": ny_local.strftime("%H:%M"),
        "ny_tz_label": "EDT" if ny_off == -4 else "EST",
        "is_nyse_holiday": is_nyse_holiday,
        "is_nyse_early_close": is_nyse_early_close,
        "nyse_holiday_name": holiday_name,
        "in_nyse_window": in_nyse_window,
        "in_ib30_window": in_ib30_window,
        "in_moc_window": in_moc_window,
        "in_moc_close_window": in_moc_close_window,
        "in_nyse_extended_window": in_nyse_extended_window,
        "in_first_3m_open": in_first_3m,
    }


def get_xetra_holiday_status(berlin_date: dt.date) -> Tuple[bool, str]:
    """
    Retorna `(is_holiday, label)` para el calendario oficial Xetra (Frankfurt / GER30).
    Cubre los feriados bursátiles alemanes de cierre completo sin compensación en fin de semana.
    """
    y = berlin_date.year
    easter = _easter_sunday(y)
    holidays: Dict[dt.date, str] = {
        dt.date(y, 1, 1): "New Year's Day",
        easter - dt.timedelta(days=2): "Good Friday",
        easter + dt.timedelta(days=1): "Easter Monday",
        dt.date(y, 5, 1): "Labour Day",
        dt.date(y, 12, 24): "Christmas Eve",
        dt.date(y, 12, 25): "Christmas Day",
        dt.date(y, 12, 26): "Boxing Day",
        dt.date(y, 12, 31): "New Year's Eve",
    }
    if berlin_date in holidays:
        return True, holidays[berlin_date]
    return False, ""


def get_xetra_cash_open_window_utc(dt_utc: Optional[dt.datetime] = None) -> Dict[str, Any]:
    """
    Calcula la ventana operativa Xetra IB30 (09:30–12:04 Europe/Berlin, velas M5 cerradas 09:30–12:00)
    con ajuste automático DST (CET/CEST) y exclusión estricta de fines de semana y feriados Xetra.
    """
    now_u = dt_utc or dt.datetime.now(dt.timezone.utc)
    if now_u.tzinfo is None:
        now_u = now_u.replace(tzinfo=dt.timezone.utc)
    else:
        now_u = now_u.astimezone(dt.timezone.utc)

    ber_local = now_u.astimezone(_TZ_BERLIN)
    ber_min = ber_local.hour * 60 + ber_local.minute
    is_weekday = ber_local.weekday() < 5
    is_xetra_holiday, holiday_name = get_xetra_holiday_status(ber_local.date())
    market_open_day = is_weekday and (not is_xetra_holiday)
    in_xetra_ib30_window = market_open_day and (9 * 60 + 30 <= ber_min < 12 * 60 + 5)
    ber_off = int(ber_local.utcoffset().total_seconds() // 3600)
    return {
        "berlin_date_str": ber_local.date().isoformat(),
        "berlin_local_str": ber_local.strftime("%H:%M"),
        "berlin_tz_label": "CEST" if ber_off == 2 else "CET",
        "is_xetra_holiday": is_xetra_holiday,
        "xetra_holiday_name": holiday_name,
        "in_xetra_ib30_window": in_xetra_ib30_window,
    }


def is_symbol_allowed_in_dst_window(
    symbol: str,
    dt_utc: Optional[dt.datetime] = None,
) -> Tuple[bool, str]:
    """
    - Índices US (US100/US500/US30): apertura cash NYSE (09:30-11:30), Dalton IB30 (10:00-12:40) y MOC Last-30m (15:25-15:40 NY DST).
    - Tokio Post-Apertura (01:00-02:59 UTC / 21:00-22:59 VNZ): exclusivamente USDJPY en ORB.
    """
    now_u = dt_utc or dt.datetime.now(dt.timezone.utc)
    if now_u.tzinfo is None:
        now_u = now_u.replace(tzinfo=dt.timezone.utc)
    else:
        now_u = now_u.astimezone(dt.timezone.utc)

    sym_clean = re.sub(r"(?:micro|\.(?:0|conv|raw|r|m|ecn|pro|i|ft|std|a|b|micro))+$", "", str(symbol or "").strip().upper())
    if is_us_index_symbol(sym_clean):
        nyse = get_nyse_cash_open_window_utc(now_u)
        if not nyse["in_nyse_extended_window"]:
            return (
                False,
                f"nyse_index_window: {sym_clean} solo opera en ventanas NYSE (09:30-12:40 / 15:25-15:40 {nyse['ny_tz_label']}; actual {nyse['ny_local_str']} NY).",
            )
        return True, ""

    if now_u.hour in (1, 2) and "JPY" not in sym_clean:
        return (
            False,
            f"tokyo_symbol_filter: En Tokio Post-Apertura (21:00-23:00 VNZ) el motor ORB opera solo USDJPY; {sym_clean} espera Londres/NY.",
        )
    if now_u.hour in (6, 7, 8) and sym_clean == "USDCAD":
        return (
            False,
            "euro_symbol_filter: En Apertura Europea (03:00-04:00 VNZ) USDCAD tiene mercados US/CAD cerrados; espera apertura NY.",
        )
    return True, ""


if __name__ == "__main__":
    # Test rápido del módulo
    import MetaTrader5 as mt5
    mt5.initialize()
    
    sym = "EURUSD"
    bars = mt5.copy_rates_from_pos(sym, mt5.TIMEFRAME_M5, 0, 200)
    mt5.shutdown()
    
    if bars is not None:
        df = pd.DataFrame(bars)
        df["time"] = pd.to_datetime(df["time"], unit="s")
        
        result = run_master_prefilter(df, symbol=sym)
        print(json.dumps({k: v for k, v in result.items() if k not in ("calendar", "regime")}, indent=2, ensure_ascii=False))
        print("\nRégimen:", result["regime"]["analysis"])
        print("Calendario:", result["calendar"]["block_new_entries"], result["calendar"]["block_reason"])
