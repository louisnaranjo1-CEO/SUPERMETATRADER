"""
Motor de Ejecución en Tiempo Real para MetaTrader 5 (mt5_execution_engine.py)
Soporta la terminal For Traders Prop Firm vía MT5_PATH / credenciales .env (y futuras cuentas For Traders al escalar).
Incluye:
- Conexión multi-instancia (path, login, password, server) y cambio limpio de cuenta
- Normalización dinámica de símbolos estándar y con sufijos de bróker (`EURUSD`, `.raw`, `.i`, `micro`, etc.)
- Reloj oficial del servidor MT5 (`get_server_time`) y cálculo de margen proyectado (`calc_order_margin`)
- Pre-validación obligatoria con `mt5.order_check()` antes de `mt5.order_send()`
- Break-Even+ Dinámico (Comisión + Swap + 3 pips netos, disparado por +1.0R/+0.8R o Time-Decay 120m)
"""

from __future__ import annotations

import json
import math
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import MetaTrader5 as mt5
import numpy as np
import pandas as pd
from dotenv import load_dotenv

from learning_engine import (
    CONFIG_FILE_LOCK,
    MT5_GLOBAL_LOCK,
    clean_symbol,
    is_real_trade_close_deal as _is_real_close_deal,
    update_json_atomic,
    write_json_atomic_durable,
)

PROJECT_ROOT = Path(__file__).resolve().parent
CONFIG_PATH = PROJECT_ROOT / "trader" / "config.json"
SCALED_EXITS_STATE_PATH = PROJECT_ROOT / "trader" / "state" / "scaled_exits.json"
ENV_PATH = PROJECT_ROOT / ".env"
load_dotenv(dotenv_path=ENV_PATH, override=False)

_SHARED_ENGINE_GUARD = threading.RLock()
_SHARED_MT5_ENGINE: Optional["MT5ExecutionEngine"] = None

ENTRY_RETRYABLE_RETCODES: Tuple[int, ...] = (10004, 10020, 10021)
EXIT_RETRYABLE_RETCODES: Tuple[int, ...] = (10004, 10012, 10020, 10021, 10024, 10031)
FATAL_ORDER_CHECK_RETCODES: Tuple[int, ...] = (10014, 10015, 10016, 10018, 10019, 10027, 10030)

WATCHLIST_SYMBOLS: List[str] = [
    "EURUSD",
    "GBPUSD",
    "USDJPY",
    "USDCAD",
    "US100",
]

# Símbolos con comisiones abusivas o spreads extremos prohibidos
BANNED_EXOTIC_SYMBOLS: Tuple[str, ...] = (
    "XPT", "XPD", "XAG", "WHEAT", "CORN", "SUGAR", "PLATINUM", "PALLADIUM", "SILVER"
)

MAGIC_NUMBER: int = 20260711
ORDER_COMMENT: str = "SuperMT5-Pro"

TIMEFRAME_MAP: Dict[str, int] = {
    "M5": mt5.TIMEFRAME_M5,
    "M15": mt5.TIMEFRAME_M15,
    "M30": mt5.TIMEFRAME_M30,
    "H1": mt5.TIMEFRAME_H1,
    "H4": mt5.TIMEFRAME_H4,
    "D1": mt5.TIMEFRAME_D1,
}


def _load_cfg_safe() -> Dict[str, Any]:
    with CONFIG_FILE_LOCK:
        try:
            if CONFIG_PATH.exists():
                with open(CONFIG_PATH, "r", encoding="utf-8") as fh:
                    data = json.load(fh)
                    if isinstance(data, dict):
                        return data
        except Exception as exc:
            print(f"[MT5Engine] Error leyendo config.json: {exc}")
        return {}


def _save_cfg_safe(cfg: Dict[str, Any]) -> None:
    try:
        write_json_atomic_durable(CONFIG_PATH, cfg)
    except Exception as exc:
        print(f"[MT5Engine] Error guardando config.json: {exc}")


def _load_scaled_exits_state() -> Dict[str, Any]:
    try:
        if SCALED_EXITS_STATE_PATH.exists():
            with open(SCALED_EXITS_STATE_PATH, "r", encoding="utf-8") as fh:
                data = json.load(fh)
                if isinstance(data, dict):
                    return data
    except Exception as exc:
        print(f"[MT5Engine] Error leyendo scaled_exits.json: {exc}")
    return {}


def _save_scaled_exits_state(data: Dict[str, Any]) -> None:
    try:
        write_json_atomic_durable(SCALED_EXITS_STATE_PATH, data)
    except Exception as exc:
        print(f"[MT5Engine] Error guardando scaled_exits.json: {exc}")


def get_shared_mt5_engine(auto_connect: bool = True) -> "MT5ExecutionEngine":
    """Retorna la instancia compartida del motor MT5 para evitar múltiples `mt5.initialize()` concurrentes."""
    global _SHARED_MT5_ENGINE
    with _SHARED_ENGINE_GUARD:
        if _SHARED_MT5_ENGINE is None:
            _SHARED_MT5_ENGINE = MT5ExecutionEngine(auto_connect=auto_connect)
        elif auto_connect and not _SHARED_MT5_ENGINE.connected:
            _SHARED_MT5_ENGINE.ensure_connected()
        return _SHARED_MT5_ENGINE


class MT5ExecutionEngine:
    """Puente institucional de datos y ejecución multi-instancia en tiempo real para MetaTrader 5."""

    def __init__(self, auto_connect: bool = True, slot: Optional[str] = None) -> None:
        global _SHARED_MT5_ENGINE
        self.connected: bool = False
        self.magic: int = MAGIC_NUMBER
        self.comment: str = ORDER_COMMENT
        self.active_slot: str = (slot or self.get_active_slot()).upper()
        self._reconnect_fail_streak: int = 0
        self._next_reconnect_mono: float = 0.0
        if auto_connect:
            self.connect(slot=self.active_slot)
        with _SHARED_ENGINE_GUARD:
            if _SHARED_MT5_ENGINE is None:
                _SHARED_MT5_ENGINE = self

    @staticmethod
    def is_bot_managed_position(
        pos: Dict[str, Any],
        snapshots_db: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """
        Distingue posiciones gestionadas por el bot (`MAGIC_NUMBER` o presentes en snapshots)
        de trades manuales en MT5 (`magic == 0` sin snapshot).
        """
        if "magic" not in pos:
            return True
        try:
            if int(pos.get("magic", 0) or 0) == MAGIC_NUMBER:
                return True
        except Exception:
            pass
        if isinstance(snapshots_db, dict):
            t_key = str(int(pos.get("ticket", 0) or 0))
            if t_key in snapshots_db:
                return True
        return False

    # ------------------------------------------------------------------
    # 1. Conexión Multi-Instancia y Estado de Cuenta / Terminal
    # ------------------------------------------------------------------

    @staticmethod
    def get_active_slot() -> str:
        return "FOR_TRADERS"

    @staticmethod
    def get_slot_credentials(slot: Optional[str] = None) -> Dict[str, Any]:
        """Lee path, login, password y server desde .env y trader/config.json para For Traders."""
        load_dotenv(dotenv_path=ENV_PATH, override=False)
        cfg = _load_cfg_safe()
        eff_slot = "FOR_TRADERS"
        slot_tbl = (cfg.get("mt5_accounts") or {}).get(eff_slot, {}) if isinstance(cfg.get("mt5_accounts"), dict) else {}

        path = (
            os.getenv("FT_MT5_PATH")
            or os.getenv("MT5_PATH")
            or str(cfg.get("ft_mt5_path") or cfg.get("mt5_path") or slot_tbl.get("path") or "")
        ).strip()
        login_raw = (os.getenv("FT_MT5_LOGIN") or os.getenv("MT5_LOGIN") or str(cfg.get("ft_mt5_login") or slot_tbl.get("login") or "")).strip()
        password = (os.getenv("FT_MT5_PASSWORD") or os.getenv("MT5_PASSWORD") or str(cfg.get("ft_mt5_password") or slot_tbl.get("password") or "")).strip()
        server = (os.getenv("FT_MT5_SERVER") or os.getenv("MT5_SERVER") or str(cfg.get("ft_mt5_server") or slot_tbl.get("server") or "")).strip()

        login_int: Optional[int] = None
        if login_raw:
            try:
                login_int = int(login_raw)
            except ValueError:
                login_int = None

        return {
            "slot": eff_slot,
            "path": path.strip('"').strip("'"),
            "login": login_int,
            "password": password,
            "server": server,
        }

    def connect(self, slot: Optional[str] = None) -> Tuple[bool, str]:
        """Inicializa la conexión con la terminal MT5 configurada (soporta multi-instancia por MT5_PATH)."""
        with MT5_GLOBAL_LOCK:
            creds = self.get_slot_credentials(slot)
            self.active_slot = creds["slot"]
            path = creds["path"]
            login = creds["login"]
            password = creds["password"]
            server = creds["server"]

            init_kwargs: Dict[str, Any] = {}
            if login and password and server:
                init_kwargs.update({"login": login, "password": password, "server": server})

            if path:
                if not Path(path).exists():
                    self.connected = False
                    return False, f"No existe terminal64.exe en la ruta configurada ({self.active_slot}): {path}"
                ok = mt5.initialize(path=path, **init_kwargs) if init_kwargs else mt5.initialize(path=path)
            else:
                ok = mt5.initialize(**init_kwargs) if init_kwargs else mt5.initialize()

            if ok:
                term = mt5.terminal_info()
                if term is not None and not bool(getattr(term, "connected", True)):
                    self.connected = False
                    return False, f"[{self.active_slot}] Terminal MT5 sin conexión al servidor del bróker."
                self.connected = True
                self._reconnect_fail_streak = 0
                self._next_reconnect_mono = 0.0
                acc = mt5.account_info()
                if acc is not None:
                    return True, f"[{self.active_slot}] Conectado a {acc.server} | Cuenta #{acc.login} ({acc.currency})"
                return True, f"[{self.active_slot}] MT5 inicializado correctamente."

            err = mt5.last_error()
            self.connected = False
            return False, f"[{self.active_slot}] Error inicializando MT5: {err}"

    def switch_account_slot(self, target_slot: Optional[str] = None) -> Dict[str, Any]:
        """Asegura y reconecta limpiamente la cuenta For Traders (Prop Firm)."""
        new_slot = "FOR_TRADERS"

        with CONFIG_FILE_LOCK:
            cfg = _load_cfg_safe()
            cfg["active_account_slot"] = new_slot
            cfg["account_mode"] = "PROP_FIRM"
            cfg["risk_per_trade_pct"] = 0.50
            cfg["use_fixed_usd_risk"] = False
            cfg["max_trades_per_day"] = 6
            cfg["enable_daily_loss_limit"] = True
            cfg["enable_drawdown_limit"] = True
            if cfg.get("break_even_trigger_r") is None:
                cfg["break_even_trigger_r"] = 1.45
            existing_wl = cfg.get("watchlist_symbols")
            if isinstance(existing_wl, list) and any(str(s).strip() for s in existing_wl):
                cfg["watchlist_symbols"] = list(
                    dict.fromkeys(clean_symbol(str(s).strip()) for s in existing_wl if str(s).strip())
                )
            else:
                cfg["watchlist_symbols"] = list(WATCHLIST_SYMBOLS)
            _save_cfg_safe(cfg)

        with MT5_GLOBAL_LOCK:
            try:
                mt5.shutdown()
            except Exception:
                pass
            self.connected = False
            self._reconnect_fail_streak = 0
            self._next_reconnect_mono = 0.0
            ok, msg = self.connect(slot=new_slot)
            acc = self.get_account_summary() if ok else {"connected": False, "error": msg}
            return {"ok": ok, "slot": new_slot, "message": msg, "account": acc}

    def ensure_connected(self) -> bool:
        """
        Verifica tanto el IPC con terminal64.exe (`account_info()`) como el enlace activo
        al servidor del bróker (`terminal_info().connected`), aplicando backoff controlado
        (`1s -> 3s -> 10s`) si la terminal perdió conexión para evitar bucles infinitos.
        """
        with MT5_GLOBAL_LOCK:
            acc = mt5.account_info()
            term = mt5.terminal_info()
            term_ok = (term is not None) and bool(getattr(term, "connected", True))
            if self.connected and acc is not None and term_ok:
                self._reconnect_fail_streak = 0
                return True

            if acc is None or not term_ok:
                self.connected = False

            now_m = time.monotonic()
            if self._reconnect_fail_streak > 0 and now_m < self._next_reconnect_mono:
                return False

            ok, _ = self.connect(slot=self.active_slot)
            if ok:
                self._reconnect_fail_streak = 0
                self._next_reconnect_mono = 0.0
                return True

            self._reconnect_fail_streak += 1
            backoff_s = min(10.0, float(3 ** min(self._reconnect_fail_streak - 1, 2)))
            self._next_reconnect_mono = time.monotonic() + backoff_s
            return False

    def get_server_time(self) -> datetime:
        """Devuelve la hora oficial del servidor MetaTrader 5 (`symbol_info_tick.time`)."""
        with MT5_GLOBAL_LOCK:
            best_ts = 0
            if self.ensure_connected():
                candidates = list(WATCHLIST_SYMBOLS)
                try:
                    vis = mt5.symbols_get() or []
                    for s in vis:
                        if s.visible and s.name not in candidates:
                            candidates.append(s.name)
                            if len(candidates) >= 10:
                                break
                except Exception:
                    pass

                for sym in candidates:
                    try:
                        resolved = self.resolve_symbol(sym)
                        tick = mt5.symbol_info_tick(resolved)
                        if tick is not None and int(getattr(tick, "time", 0) or 0) > best_ts:
                            best_ts = int(tick.time)
                    except Exception:
                        continue

                if best_ts <= 0:
                    for sym in WATCHLIST_SYMBOLS[:2]:
                        try:
                            rates = mt5.copy_rates_from_pos(self.resolve_symbol(sym), mt5.TIMEFRAME_M5, 0, 1)
                            if rates is not None and len(rates) > 0:
                                best_ts = max(best_ts, int(rates[-1]["time"]))
                        except Exception:
                            continue

            if best_ts > 0:
                return datetime.fromtimestamp(best_ts, tz=timezone.utc).replace(tzinfo=None)
            return datetime.now(timezone.utc).replace(tzinfo=None)

    def calc_order_margin(
        self,
        symbol: str,
        side: str,
        volume: float,
        price: Optional[float] = None,
    ) -> float:
        """Calcula el margen exacto requerido por MT5 para una orden propuesta."""
        with MT5_GLOBAL_LOCK:
            self.ensure_connected()
            resolved = self.resolve_symbol(symbol)
            specs = self.get_symbol_specs(resolved)
            side_up = side.strip().upper()
            order_type = mt5.ORDER_TYPE_BUY if side_up == "BUY" else mt5.ORDER_TYPE_SELL
            entry_px = float(price or (specs["ask"] if side_up == "BUY" else specs["bid"]))
            try:
                m = mt5.order_calc_margin(order_type, resolved, float(volume), entry_px)
                if m is not None and float(m) >= 0:
                    return round(float(m), 2)
            except Exception:
                pass
            acc = mt5.account_info()
            lev = max(1, int(getattr(acc, "leverage", 100) or 100))
            contract = float(specs.get("trade_contract_size", 100000.0) or 100000.0)
            notional = contract * float(volume) * (entry_px if not resolved.upper().startswith("USD") else 1.0)
            return round(notional / lev, 2)

    def get_watchlist(self) -> List[str]:
        """
        Devuelve la lista activa de símbolos mapeados dinámicamente al servidor MT5 conectado.
        En modo PROP_FIRM normaliza cualquier símbolo legado `*micro` a su par base estándar/broker.
        """
        with MT5_GLOBAL_LOCK:
            self.ensure_connected()
            cfg_data = _load_cfg_safe()
            account_mode = str(cfg_data.get("account_mode", "PROP_FIRM")).upper()

            cfg_symbols: Optional[List[str]] = None
            val = cfg_data.get("watchlist_symbols")
            if isinstance(val, list) and len(val) > 0:
                cfg_symbols = [str(s).strip() for s in val if str(s).strip()]

            visible = mt5.symbols_get()
            vis_names = [s.name for s in visible if s.visible] if visible else []

            if cfg_symbols:
                target_list = [clean_symbol(s) if account_mode == "PROP_FIRM" else s for s in cfg_symbols]
            elif vis_names:
                target_list = vis_names
            else:
                target_list = WATCHLIST_SYMBOLS

            resolved_list: List[str] = []
            for sym in target_list:
                try:
                    res = self.resolve_symbol(sym)
                    if not any(banned in res.upper() for banned in BANNED_EXOTIC_SYMBOLS):
                        resolved_list.append(res)
                        mt5.symbol_select(res, True)
                except Exception:
                    if not any(banned in sym.upper() for banned in BANNED_EXOTIC_SYMBOLS):
                        resolved_list.append(sym)

            filtered = list(dict.fromkeys(resolved_list))
            return filtered if filtered else list(WATCHLIST_SYMBOLS)

    def get_account_summary(self) -> Dict[str, Any]:
        """Obtiene el resumen completo de la cuenta y permisos de trading algorítmico."""
        with MT5_GLOBAL_LOCK:
            if not self.ensure_connected():
                return {"connected": False, "slot": self.active_slot, "error": str(mt5.last_error())}

            acc = mt5.account_info()
            term = mt5.terminal_info()
            if acc is None or term is None or not bool(getattr(term, "connected", True)):
                return {"connected": False, "slot": self.active_slot, "error": "Terminal sin enlace activo al servidor MT5"}

            margin_mode_map = {
                getattr(mt5, "ACCOUNT_MARGIN_MODE_RETAIL_NETTING", 0): "Netting",
                getattr(mt5, "ACCOUNT_MARGIN_MODE_EXCHANGE", 1): "Exchange",
                getattr(mt5, "ACCOUNT_MARGIN_MODE_RETAIL_HEDGING", 2): "Hedge",
            }

            equity = float(acc.equity)
            margin = float(acc.margin)
            margin_used_pct = round((margin / equity) * 100.0, 2) if equity > 0 else 0.0

            return {
                "connected": True,
                "slot": self.active_slot,
                "login": acc.login,
                "server": acc.server,
                "name": acc.name,
                "company": acc.company,
                "currency": acc.currency,
                "balance": float(acc.balance),
                "equity": equity,
                "profit": float(acc.profit),
                "margin": margin,
                "margin_free": float(acc.margin_free),
                "margin_used_pct": margin_used_pct,
                "margin_level": float(acc.margin_level) if acc.margin_level else 0.0,
                "leverage": int(acc.leverage),
                "margin_mode": margin_mode_map.get(acc.margin_mode, "Hedge"),
                "trade_allowed_account": bool(acc.trade_allowed),
                "trade_expert_enabled": bool(acc.trade_expert),
                "algo_trading_terminal": bool(term.trade_allowed),
                "dlls_allowed": bool(term.dlls_allowed),
                "terminal_connected": bool(term.connected),
                "ping_last_us": int(getattr(term, "ping_last", 0)),
            }

    # ------------------------------------------------------------------
    # 2. Resolución Dinámica de Símbolos, Contratos y Datos MTF
    # ------------------------------------------------------------------

    def resolve_symbol(self, symbol: str) -> str:
        """
        Resuelve el símbolo exacto en el servidor conectado y lo activa en Market Watch.
        Si estamos en modo PROP_FIRM o el símbolo legado `*micro` no existe en el bróker,
        mapea automáticamente al símbolo estándar o con el sufijo propio del bróker (`.raw`, `.i`, `.pro`, etc.).
        """
        with MT5_GLOBAL_LOCK:
            self.ensure_connected()
            raw = symbol.strip()
            base = clean_symbol(raw)
            cfg = _load_cfg_safe()
            account_mode = str(cfg.get("account_mode", "PROP_FIRM")).upper()

            # En modo PERSONAL respetar petición explícita si existe exactamente en el servidor
            if account_mode == "PERSONAL" or not raw.lower().endswith("micro"):
                info = mt5.symbol_info(raw)
                if info is not None:
                    if not info.visible:
                        mt5.symbol_select(raw, True)
                        mt5.symbol_info_tick(raw)
                    return raw

            # Buscar por nombre base exacto (ej. EURUSD)
            info_base = mt5.symbol_info(base)
            if info_base is not None:
                if not info_base.visible:
                    mt5.symbol_select(base, True)
                    mt5.symbol_info_tick(base)
                return base

            all_syms = mt5.symbols_get() or []
            for s in all_syms:
                if s.name.upper() == base:
                    mt5.symbol_select(s.name, True)
                    mt5.symbol_info_tick(s.name)
                    return s.name

            # Preferir sufijos institucionales/estándar sobre *micro
            non_micro = [s for s in all_syms if s.name.upper().startswith(base) and "MICRO" not in s.name.upper()]
            if non_micro:
                chosen = min(non_micro, key=lambda s: len(s.name))
                mt5.symbol_select(chosen.name, True)
                mt5.symbol_info_tick(chosen.name)
                return chosen.name

            for s in all_syms:
                if s.name.upper().startswith(base):
                    mt5.symbol_select(s.name, True)
                    mt5.symbol_info_tick(s.name)
                    return s.name
            return base or raw

    def get_symbol_specs(self, symbol: str) -> Dict[str, Any]:
        """Extrae todas las propiedades técnicas y de contrato del símbolo en MT5."""
        with MT5_GLOBAL_LOCK:
            resolved = self.resolve_symbol(symbol)
            info = mt5.symbol_info(resolved)
            if info is None:
                raise ValueError(f"Símbolo '{symbol}' no encontrado en MetaTrader 5.")

            tick = mt5.symbol_info_tick(resolved)
            if (tick is None or tick.bid <= 0) and info.bid <= 0:
                for _ in range(5):
                    time.sleep(0.08)
                    info = mt5.symbol_info(resolved)
                    tick = mt5.symbol_info_tick(resolved)
                    if (tick and tick.bid > 0) or (info and info.bid > 0):
                        break

            bid = float(tick.bid) if tick and tick.bid > 0 else float(info.bid)
            ask = float(tick.ask) if tick and tick.ask > 0 else float(info.ask)
            point = float(info.point) if info.point > 0 else 1e-5
            digits = int(info.digits)

            if bid <= 0 or ask <= 0:
                rates = mt5.copy_rates_from_pos(resolved, mt5.TIMEFRAME_M15, 0, 1)
                if rates is not None and len(rates) > 0:
                    last_close = float(rates[-1]["close"])
                    last_sp = int(rates[-1]["spread"]) if rates[-1]["spread"] > 0 else 15
                    bid = last_close
                    ask = round(last_close + last_sp * point, digits)

        spread_points = int(round((ask - bid) / point)) if (ask > 0 and bid > 0) else int(info.spread)

        sym_u = resolved.upper()
        if "XAU" in sym_u:
            pip_size = point * 100.0 if digits == 3 else point * 10.0
        elif any(k in sym_u for k in ("US100", "USTEC", "NAS100", "NDX", "US30", "DJ30", "US500", "SPX500", "GER40", "GER30", "DE40", "UK100", "FRA40", "EU50", "JAP225", "AUS200", "HKIND")):
            # En índices bursátiles 1 unidad de gestión = 1.0 punto de índice
            pip_size = 1.0 if point <= 1.0 else point
        else:
            pip_size = point * 10.0 if digits in (3, 5, 2) else point

        tick_value = float(info.trade_tick_value)
        tick_size = float(info.trade_tick_size) if info.trade_tick_size > 0 else point
        if tick_value <= 0:
            contract_size = float(info.trade_contract_size) if info.trade_contract_size > 0 else 100000.0
            tick_value = contract_size * tick_size
            if resolved.startswith("USD") and bid > 0:
                tick_value = tick_value / bid

        return {
            "symbol": resolved,
            "description": info.description,
            "digits": digits,
            "point": point,
            "pip_size": pip_size,
            "bid": bid,
            "ask": ask,
            "spread_points": spread_points,
            "spread_pips": round(spread_points * point / pip_size, 2) if pip_size > 0 else float(spread_points),
            "trade_tick_value": tick_value,
            "trade_tick_size": tick_size,
            "trade_contract_size": float(info.trade_contract_size),
            "volume_min": float(info.volume_min),
            "volume_max": float(info.volume_max),
            "volume_step": float(info.volume_step),
            "stops_level": int(info.trade_stops_level),
            "freeze_level": int(getattr(info, "trade_freeze_level", 0) or 0),
            "filling_mode": int(info.filling_mode),
            "currency_base": info.currency_base,
            "currency_profit": info.currency_profit,
            "currency_margin": info.currency_margin,
        }

    def get_ohlcv(self, symbol: str, timeframe_str: str = "H1", count: int = 250) -> pd.DataFrame:
        """Descarga velas históricas OHLCV reales desde MT5 como DataFrame."""
        with MT5_GLOBAL_LOCK:
            resolved = self.resolve_symbol(symbol)
            tf = TIMEFRAME_MAP.get(timeframe_str.upper(), mt5.TIMEFRAME_H1)
            rates = mt5.copy_rates_from_pos(resolved, tf, 0, count)
            if rates is None or len(rates) == 0:
                raise RuntimeError(f"No se pudieron descargar velas {timeframe_str} para {resolved}: {mt5.last_error()}")

        df = pd.DataFrame(rates)
        df["time"] = pd.to_datetime(df["time"], unit="s", utc=True)
        for col in ("open", "high", "low", "close", "tick_volume", "spread"):
            if col in df.columns:
                df[col] = df[col].astype(float)
        return df

    def get_mtf_data(self, symbol: str, count: int = 220) -> Dict[str, pd.DataFrame]:
        """Descarga simultáneamente M15, H1 y H4 para análisis Multi-Timeframe."""
        return {
            "M15": self.get_ohlcv(symbol, "M15", count),
            "H1": self.get_ohlcv(symbol, "H1", count),
            "H4": self.get_ohlcv(symbol, "H4", count),
        }

    def compute_synthetic_dxy(self) -> Dict[str, Any]:
        """
        Calcula un índice DXY sintético en tiempo real utilizando las cotizaciones de MT5
        (EURUSD, USDJPY, GBPUSD, USDCAD, USDCHF) y evalúa la fortaleza/debilidad del USD.
        """
        self.ensure_connected()
        weights = {
            "EURUSD": -0.576,
            "USDJPY": 0.136,
            "GBPUSD": -0.119,
            "USDCAD": 0.091,
            "USDCHF": 0.036,
        }
        try:
            dxy_series: Optional[pd.Series] = None
            pair_changes: Dict[str, float] = {}
            for pair, w in weights.items():
                df = self.get_ohlcv(pair, "H1", 60)
                closes = df["close"].values
                if len(closes) >= 24:
                    pct_24h = ((closes[-1] - closes[-24]) / closes[-24]) * 100.0
                    # Invertir signo si USD es la divisa cotizada (EURUSD, GBPUSD)
                    usd_impact = -pct_24h if w < 0 else pct_24h
                    pair_changes[pair] = round(usd_impact, 3)
                log_part = w * np.log(df["close"])
                dxy_series = log_part if dxy_series is None else (dxy_series + log_part)

            if dxy_series is not None and len(dxy_series) >= 25:
                # Constante de escala cercana al DXY oficial
                synth = 50.14348112 * np.exp(dxy_series)
                current_val = float(synth.iloc[-1])
                ema20 = float(synth.ewm(span=20, adjust=False).mean().iloc[-1])
                ema50 = float(synth.ewm(span=50, adjust=False).mean().iloc[-1])
                change_24h_pct = float(((synth.iloc[-1] - synth.iloc[-24]) / synth.iloc[-24]) * 100.0)
                if current_val > ema20 > ema50 and change_24h_pct > 0.05:
                    bias = "USD_BULLISH"
                elif current_val < ema20 < ema50 and change_24h_pct < -0.05:
                    bias = "USD_BEARISH"
                else:
                    bias = "USD_NEUTRAL"
                return {
                    "dxy_value": round(current_val, 3),
                    "dxy_ema20": round(ema20, 3),
                    "dxy_ema50": round(ema50, 3),
                    "dxy_24h_change_pct": round(change_24h_pct, 3),
                    "usd_bias": bias,
                    "components_usd_24h_pct": pair_changes,
                }
        except Exception as exc:
            return {
                "dxy_value": 104.0,
                "dxy_24h_change_pct": 0.0,
                "usd_bias": "USD_NEUTRAL",
                "error": str(exc),
            }
        return {"dxy_value": 104.0, "dxy_24h_change_pct": 0.0, "usd_bias": "USD_NEUTRAL"}

    # ------------------------------------------------------------------
    # 3. Detección Automática de Modo de Llenado (Filling Mode) y Normalización
    # ------------------------------------------------------------------

    def get_supported_filling_mode(self, symbol: str) -> int:
        """
        Lee symbol_info.filling_mode desde MT5 y devuelve la constante oficial:
        - bit 1 (1) -> mt5.ORDER_FILLING_FOK
        - bit 2 (2) -> mt5.ORDER_FILLING_IOC
        - resto     -> mt5.ORDER_FILLING_RETURN
        """
        with MT5_GLOBAL_LOCK:
            resolved = self.resolve_symbol(symbol)
            info = mt5.symbol_info(resolved)
            if info is None:
                return mt5.ORDER_FILLING_IOC

            fm = int(info.filling_mode)
            if fm & 2:
                return mt5.ORDER_FILLING_IOC
            if fm & 1:
                return mt5.ORDER_FILLING_FOK
            return mt5.ORDER_FILLING_RETURN

    def normalize_volume(self, symbol: str, volume: float) -> float:
        """Ajusta el lotaje exactamente a volume_min, volume_max y volume_step del broker."""
        specs = self.get_symbol_specs(symbol)
        v_min = specs["volume_min"]
        v_max = specs["volume_max"]
        v_step = specs["volume_step"] if specs["volume_step"] > 0 else 0.01

        clamped = max(v_min, min(v_max, volume))
        steps = round(clamped / v_step)
        normalized = steps * v_step
        if normalized < v_min:
            normalized = v_min
        decimals = max(0, int(round(-math.log10(v_step)))) if v_step < 1 else 0
        return round(normalized, decimals)

    def normalize_price(self, symbol: str, price: float) -> float:
        """Redondea un precio al número exacto de dígitos del símbolo en MT5."""
        specs = self.get_symbol_specs(symbol)
        return round(float(price), specs["digits"])

    # ------------------------------------------------------------------
    # 4. Construcción de Solicitud y Pre-validación con mt5.order_check()
    # ------------------------------------------------------------------

    def build_order_request(
        self,
        symbol: str,
        side: str,
        volume: float,
        sl: float,
        tp: float,
        deviation: int = 20,
        comment: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Construye el diccionario oficial de orden de mercado para MT5."""
        resolved = self.resolve_symbol(symbol)
        specs = self.get_symbol_specs(resolved)
        side_up = side.strip().upper()
        if side_up not in ("BUY", "SELL"):
            raise ValueError(f"Tipo de orden inválido: {side}. Usa 'BUY' o 'SELL'.")

        order_type = mt5.ORDER_TYPE_BUY if side_up == "BUY" else mt5.ORDER_TYPE_SELL
        price = specs["ask"] if side_up == "BUY" else specs["bid"]
        norm_vol = self.normalize_volume(resolved, volume)
        norm_sl = self.normalize_price(resolved, sl) if sl > 0 else 0.0
        norm_tp = self.normalize_price(resolved, tp) if tp > 0 else 0.0

        # Guardia estricta Fail-Closed: NUNCA desplazar norm_sl ni norm_tp silenciosamente
        # (ensanchar el SL sobre la marcha violaría el riesgo máximo en USD validado por Agent07).
        min_stop_dist = max(specs["stops_level"] * specs["point"], specs["spread_points"] * specs["point"] * 1.5)
        geometry_err: Optional[str] = None
        if side_up == "BUY":
            if norm_sl > 0 and (price - norm_sl) < min_stop_dist:
                geometry_err = f"BUY MARKET SL ({norm_sl}) viola distancia mínima ({min_stop_dist:.5f}) respecto a Ask ({price})."
            elif norm_tp > 0 and (norm_tp - price) < min_stop_dist:
                geometry_err = f"BUY MARKET TP ({norm_tp}) viola distancia mínima ({min_stop_dist:.5f}) respecto a Ask ({price})."
        else:
            if norm_sl > 0 and (norm_sl - price) < min_stop_dist:
                geometry_err = f"SELL MARKET SL ({norm_sl}) viola distancia mínima ({min_stop_dist:.5f}) respecto a Bid ({price})."
            elif norm_tp > 0 and (price - norm_tp) < min_stop_dist:
                geometry_err = f"SELL MARKET TP ({norm_tp}) viola distancia mínima ({min_stop_dist:.5f}) respecto a Bid ({price})."

        filling = self.get_supported_filling_mode(resolved)

        req_out: Dict[str, Any] = {
            "action": mt5.TRADE_ACTION_DEAL,
            "symbol": resolved,
            "volume": float(norm_vol),
            "type": order_type,
            "price": float(price),
            "sl": float(norm_sl),
            "tp": float(norm_tp),
            "deviation": int(deviation),
            "magic": int(self.magic),
            "comment": (comment or self.comment)[:31],
            "type_time": mt5.ORDER_TIME_GTC,
            "type_filling": filling,
        }
        if geometry_err:
            req_out["_geometry_invalid_reason"] = geometry_err
        return req_out

    def pre_validate_order(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """
        Ejecuta obligatoriamente mt5.order_check(request) antes de enviar cualquier orden.
        Si el modo de llenado requiere ajuste, prueba automáticamente IOC -> FOK -> RETURN.
        """
        with MT5_GLOBAL_LOCK:
            self.ensure_connected()
            req_copy = dict(request)
            geom_err = req_copy.pop("_geometry_invalid_reason", None)
            if geom_err:
                return {
                    "valid": False,
                    "retcode": -2,
                    "comment": str(geom_err),
                    "request": req_copy,
                }

            fill_candidates = [
                req_copy.get("type_filling", mt5.ORDER_FILLING_IOC),
                mt5.ORDER_FILLING_IOC,
                mt5.ORDER_FILLING_FOK,
                mt5.ORDER_FILLING_RETURN,
            ]
            # Eliminar duplicados preservando orden
            unique_fills: List[int] = []
            for f in fill_candidates:
                if f not in unique_fills:
                    unique_fills.append(f)

            last_check = None
            for fill_mode in unique_fills:
                req_copy["type_filling"] = fill_mode
                check_res = mt5.order_check(req_copy)
                last_check = check_res
                if check_res is not None and check_res.retcode in (0, mt5.TRADE_RETCODE_DONE):
                    return {
                        "valid": True,
                        "retcode": int(check_res.retcode),
                        "comment": check_res.comment or "Done",
                        "balance": float(check_res.balance),
                        "equity": float(check_res.equity),
                        "margin": float(check_res.margin),
                        "margin_free": float(check_res.margin_free),
                        "margin_level": float(check_res.margin_level),
                        "request": req_copy,
                    }
                # Si falló por modo de llenado (10030), probar el siguiente
                if check_res is not None and check_res.retcode == 10030:
                    continue
                else:
                    break

            if last_check is None:
                return {
                    "valid": False,
                    "retcode": -1,
                    "comment": f"mt5.order_check devolvió None: {mt5.last_error()}",
                    "request": req_copy,
                }

            return {
                "valid": False,
                "retcode": int(last_check.retcode),
                "comment": last_check.comment,
                "margin": float(getattr(last_check, "margin", 0.0)),
                "margin_free": float(getattr(last_check, "margin_free", 0.0)),
                "request": req_copy,
            }

    def _send_order_with_retry(
        self,
        request: Dict[str, Any],
        mode: str = "entry",
        max_attempts: int = 3,
        ticket: int = 0,
        orig_volume: float = 0.0,
        v_step: float = 0.01,
    ) -> Tuple[Any, Dict[str, Any], float]:
        """
        Envía `mt5.order_send()` bajo `MT5_GLOBAL_LOCK` con reintento controlado y refresco de tick:
        - `mode='entry'`: SOLO reintenta ante rechazos explícitos de precio sin fill (`REQUOTE/PRICE_CHANGED/OFF_QUOTES`);
          NUNCA reintenta en `TIMEOUT`/`CONNECTION` para evitar doble apertura accidental.
        - `mode in ('close', 'partial', 'sltp')`: reintenta también en `TIMEOUT`/`CONNECTION`/`TOO_MANY_REQUESTS`,
          verificando primero `mt5.positions_get(ticket=ticket)` antes de cada reintento para nunca duplicar cierres.
        """
        req = dict(request)
        retry_codes = ENTRY_RETRYABLE_RETCODES if mode == "entry" else EXIT_RETRYABLE_RETCODES
        done_codes = (
            getattr(mt5, "TRADE_RETCODE_DONE", 10009),
            getattr(mt5, "TRADE_RETCODE_PLACED", 10008),
            10009,
            10008,
        )
        sym = str(req.get("symbol") or "")
        is_deal_action = req.get("action") == getattr(mt5, "TRADE_ACTION_DEAL", 1)
        backoff_seq = (0.15, 0.30, 0.50)

        t0 = time.perf_counter()
        last_res: Any = None
        for attempt in range(max(1, int(max_attempts))):
            if attempt > 0:
                # Dormir FUERA de MT5_GLOBAL_LOCK para no bloquear otros hilos durante el backoff
                time.sleep(backoff_seq[min(attempt - 1, len(backoff_seq) - 1)])

            with MT5_GLOBAL_LOCK:
                if attempt > 0:
                    if not self.ensure_connected():
                        continue
                    # Verificar idempotencia antes de reintentar cierres / parciales
                    if ticket > 0 and mode in ("close", "partial"):
                        live_check = mt5.positions_get(ticket=int(ticket))
                        if not live_check:
                            if mode == "close":
                                class _AlreadyClosed:
                                    retcode = 10009
                                    comment = "Already closed on server"
                                    price = float(req.get("price", 0.0) or 0.0)
                                    deal = 0
                                    order = int(ticket)
                                    volume = float(req.get("volume", 0.0) or 0.0)
                                return _AlreadyClosed(), req, (time.perf_counter() - t0) * 1000.0
                            return last_res, req, (time.perf_counter() - t0) * 1000.0
                        if mode == "partial" and orig_volume > 0:
                            live_v = float(getattr(live_check[0], "volume", orig_volume) or orig_volume)
                            if live_v < orig_volume - max(float(v_step) * 0.25, 1e-6):
                                class _AlreadyPartialed:
                                    retcode = 10009
                                    comment = "Partial already filled on server"
                                    price = float(req.get("price", 0.0) or 0.0)
                                    deal = 0
                                    order = int(ticket)
                                    volume = round(orig_volume - live_v, 4)
                                return _AlreadyPartialed(), req, (time.perf_counter() - t0) * 1000.0
                    # Refrescar precio Bid/Ask vivo en órdenes de mercado/cierre
                    if is_deal_action and sym:
                        tick = mt5.symbol_info_tick(sym)
                        if tick is not None:
                            is_buy_order = req.get("type") == getattr(mt5, "ORDER_TYPE_BUY", 0)
                            fresh_px = float(tick.ask if is_buy_order else tick.bid)
                            if fresh_px > 0:
                                req["price"] = fresh_px

                last_res = mt5.order_send(req)
                if last_res is not None and int(getattr(last_res, "retcode", -1)) in done_codes:
                    return last_res, req, (time.perf_counter() - t0) * 1000.0

                rc = int(getattr(last_res, "retcode", -1)) if last_res is not None else -1
                if rc not in retry_codes:
                    # En mode != entry y res is None (IPC fallo momentáneo), permitir reintento seguro con idempotencia
                    if not (last_res is None and mode in ("close", "partial", "sltp") and attempt + 1 < max_attempts):
                        return last_res, req, (time.perf_counter() - t0) * 1000.0

        return last_res, req, (time.perf_counter() - t0) * 1000.0

    # ------------------------------------------------------------------
    # 5. Ejecución Real en MetaTrader 5 con mt5.order_send()
    # ------------------------------------------------------------------

    def _measure_execution_telemetry(
        self,
        symbol: str,
        side: str,
        validated_request: Dict[str, Any],
        send_res: Any,
        latency_ms: float,
        expected_price: Optional[float] = None,
        initial_quoted_price: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Calcula telemetría real de slippage direccional (pips), spread y latencia al momento del fill."""
        try:
            specs = self.get_symbol_specs(symbol)
            pip_size = float(specs.get("pip_size", 0.0001)) or 0.0001
            point = float(specs.get("point", 0.00001)) or 0.00001
            spread_pts = int(specs.get("spread_points", 0))
            spread_pips = round((spread_pts * point) / pip_size, 2) if pip_size > 0 else 0.0
            tick_val = float(specs.get("trade_tick_value", 1.0)) or 1.0
            tick_sz = float(specs.get("trade_tick_size", point)) or point
            pip_val_per_lot = tick_val * (pip_size / tick_sz)
        except Exception:
            pip_size = 0.01 if "JPY" in symbol.upper() else 0.0001
            spread_pts = 0
            spread_pips = 0.0
            pip_val_per_lot = 10.0

        broker_quoted_price = float(
            initial_quoted_price
            if (initial_quoted_price is not None and float(initial_quoted_price) > 0.0)
            else (validated_request.get("price", 0.0) or 0.0)
        )
        planned_price = float(
            expected_price
            if (expected_price is not None and float(expected_price) > 0.0)
            else broker_quoted_price
        )
        fill_price = float(getattr(send_res, "price", broker_quoted_price) or broker_quoted_price)
        vol = float(getattr(send_res, "volume", validated_request.get("volume", 0.01)) or 0.01)
        side_up = side.strip().upper()
        # Slippage positivo = ejecución más desfavorable que el precio planeado/cotizado; negativo = mejora de precio
        if planned_price > 0 and fill_price > 0 and pip_size > 0:
            raw_diff = (fill_price - planned_price) if side_up == "BUY" else (planned_price - fill_price)
            slippage_pips = round(raw_diff / pip_size, 2)
        else:
            slippage_pips = 0.0

        if broker_quoted_price > 0 and fill_price > 0 and pip_size > 0:
            raw_broker_diff = (
                (fill_price - broker_quoted_price) if side_up == "BUY" else (broker_quoted_price - fill_price)
            )
            broker_slippage_pips = round(raw_broker_diff / pip_size, 2)
        else:
            broker_slippage_pips = 0.0

        slippage_cost_usd = round(slippage_pips * vol * pip_val_per_lot, 4)
        return {
            "quoted_price": planned_price,
            "broker_quoted_price": broker_quoted_price,
            "fill_price": fill_price,
            "slippage_pips": slippage_pips,
            "broker_slippage_pips": broker_slippage_pips,
            "slippage_cost_usd": slippage_cost_usd,
            "spread_points": spread_pts,
            "spread_pips": spread_pips,
            "latency_ms": round(latency_ms, 1),
        }

    def execute_market_order(
        self,
        symbol: str,
        side: str,
        volume: float,
        sl: float,
        tp: float,
        deviation: int = 20,
        comment: Optional[str] = None,
        expected_price: Optional[float] = None,
        prevalidated_request: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Construye, pre-valida con mt5.order_check() (o reutiliza `prevalidated_request` ya validado por Agent08)
        y envía la orden con mt5.order_send() sin doble reconstrucción ni deriva de SL/TP.
        """
        if prevalidated_request is not None:
            validated_request = dict(prevalidated_request)
            geom_err = validated_request.pop("_geometry_invalid_reason", None)
            if geom_err:
                return {
                    "executed": False,
                    "stage": "market_geometry_guard",
                    "retcode": -2,
                    "comment": str(geom_err),
                    "request": validated_request,
                }
        else:
            request = self.build_order_request(
                symbol=symbol,
                side=side,
                volume=volume,
                sl=sl,
                tp=tp,
                deviation=deviation,
                comment=comment,
            )
            validation = self.pre_validate_order(request)
            if not validation["valid"]:
                return {
                    "executed": False,
                    "stage": "order_check",
                    "retcode": validation["retcode"],
                    "comment": validation["comment"],
                    "request": validation["request"],
                }
            validated_request = validation["request"]
        initial_quoted_price = float(validated_request.get("price", 0.0) or 0.0)
        send_res, validated_request, latency_ms = self._send_order_with_retry(
            validated_request,
            mode="entry",
            max_attempts=3,
        )
        if send_res is None:
            with MT5_GLOBAL_LOCK:
                last_err = mt5.last_error()
            return {
                "executed": False,
                "stage": "order_send",
                "retcode": -1,
                "comment": f"order_send devolvió None: {last_err}",
                "request": validated_request,
            }

        success = send_res.retcode in (mt5.TRADE_RETCODE_DONE, mt5.TRADE_RETCODE_PLACED, 10009, 10008)
        telemetry = self._measure_execution_telemetry(
            symbol,
            side,
            validated_request,
            send_res,
            latency_ms,
            expected_price=expected_price,
            initial_quoted_price=initial_quoted_price,
        )
        return {
            "executed": success,
            "stage": "order_send",
            "order_type": "MARKET",
            "retcode": int(send_res.retcode),
            "comment": send_res.comment,
            "order_ticket": int(getattr(send_res, "order", 0)),
            "deal_ticket": int(getattr(send_res, "deal", 0)),
            "volume": float(getattr(send_res, "volume", validated_request["volume"])),
            "price": float(getattr(send_res, "price", validated_request["price"])),
            "request": validated_request,
            **telemetry,
        }

    def build_limit_order_request(
        self,
        symbol: str,
        side: str,
        price: float,
        volume: float,
        sl: float,
        tp: float,
        deviation: int = 20,
        expiration_hours: int = 2,
        comment: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Construye el diccionario oficial de orden pendiente LIMIT para MT5.
        - BUY_LIMIT: Compra por debajo del precio actual (en retroceso/descuento).
        - SELL_LIMIT: Vende por encima del precio actual (en retroceso/premium).
        """
        resolved = self.resolve_symbol(symbol)
        specs = self.get_symbol_specs(resolved)
        side_up = side.strip().upper()
        if side_up not in ("BUY", "SELL"):
            raise ValueError(f"Tipo de orden inválido: {side}. Usa 'BUY' o 'SELL'.")

        order_type = mt5.ORDER_TYPE_BUY_LIMIT if side_up == "BUY" else mt5.ORDER_TYPE_SELL_LIMIT
        norm_vol = self.normalize_volume(resolved, volume)
        norm_price = self.normalize_price(resolved, price)
        norm_sl = self.normalize_price(resolved, sl) if sl > 0 else 0.0
        norm_tp = self.normalize_price(resolved, tp) if tp > 0 else 0.0

        min_stop_dist = max(specs["stops_level"] * specs["point"], specs["spread_points"] * specs["point"] * 1.5)
        ask = specs["ask"]
        bid = specs["bid"]

        # Guardia estricta Fail-Closed: NUNCA desplazar norm_price, norm_sl ni norm_tp silenciosamente
        # (hacerlo alteraría la invalidación estructural de Agent04 y el riesgo máximo en USD validado por Agent07).
        geometry_err: Optional[str] = None
        if side_up == "BUY":
            if ask > 0 and norm_price >= ask:
                geometry_err = f"BUY_LIMIT inválido: precio límite ({norm_price}) >= Ask actual ({ask})."
            elif norm_sl > 0 and (norm_price - norm_sl) < min_stop_dist:
                geometry_err = f"BUY_LIMIT SL ({norm_sl}) viola distancia mínima ({min_stop_dist:.5f}) respecto a entrada ({norm_price})."
            elif norm_tp > 0 and (norm_tp - norm_price) < min_stop_dist:
                geometry_err = f"BUY_LIMIT TP ({norm_tp}) viola distancia mínima ({min_stop_dist:.5f}) respecto a entrada ({norm_price})."
        else:
            if bid > 0 and norm_price <= bid:
                geometry_err = f"SELL_LIMIT inválido: precio límite ({norm_price}) <= Bid actual ({bid})."
            elif norm_sl > 0 and (norm_sl - norm_price) < min_stop_dist:
                geometry_err = f"SELL_LIMIT SL ({norm_sl}) viola distancia mínima ({min_stop_dist:.5f}) respecto a entrada ({norm_price})."
            elif norm_tp > 0 and (norm_price - norm_tp) < min_stop_dist:
                geometry_err = f"SELL_LIMIT TP ({norm_tp}) viola distancia mínima ({min_stop_dist:.5f}) respecto a entrada ({norm_price})."

        from datetime import timedelta
        srv_now = self.get_server_time()
        exp_time = int((srv_now + timedelta(hours=expiration_hours)).replace(tzinfo=timezone.utc).timestamp())
        filling = self.get_supported_filling_mode(resolved)

        req_out: Dict[str, Any] = {
            "action": mt5.TRADE_ACTION_PENDING,
            "symbol": resolved,
            "volume": float(norm_vol),
            "type": order_type,
            "price": float(norm_price),
            "sl": float(norm_sl),
            "tp": float(norm_tp),
            "deviation": int(deviation),
            "magic": int(self.magic),
            "comment": (comment or "Prop2K-Limit-MT5")[:31],
            "type_time": mt5.ORDER_TIME_SPECIFIED,
            "expiration": exp_time,
            "type_filling": filling,
        }
        if geometry_err:
            req_out["_geometry_invalid_reason"] = geometry_err
        return req_out

    def execute_limit_order(
        self,
        symbol: str,
        side: str,
        price: float,
        volume: float,
        sl: float,
        tp: float,
        deviation: int = 20,
        expiration_hours: int = 2,
        comment: Optional[str] = None,
        prevalidated_request: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Construye, pre-valida y envía una orden pendiente LIMIT (BUY_LIMIT / SELL_LIMIT) a MT5.
        """
        if prevalidated_request is not None:
            validated_request = dict(prevalidated_request)
            geom_err = validated_request.pop("_geometry_invalid_reason", None)
            if geom_err:
                return {
                    "executed": False,
                    "stage": "limit_geometry_guard",
                    "retcode": -2,
                    "comment": str(geom_err),
                    "request": validated_request,
                }
        else:
            request = self.build_limit_order_request(
                symbol=symbol,
                side=side,
                price=price,
                volume=volume,
                sl=sl,
                tp=tp,
                deviation=deviation,
                expiration_hours=expiration_hours,
                comment=comment,
            )
            geom_err = request.pop("_geometry_invalid_reason", None)
            if geom_err:
                return {
                    "executed": False,
                    "stage": "limit_geometry_guard",
                    "retcode": -2,
                    "comment": str(geom_err),
                    "request": request,
                }
            validation = self.pre_validate_order(request)
            if not validation["valid"]:
                return {
                    "executed": False,
                    "stage": "order_check",
                    "retcode": validation["retcode"],
                    "comment": validation["comment"],
                    "request": validation["request"],
                }
            validated_request = validation["request"]
        send_res, validated_request, latency_ms = self._send_order_with_retry(
            validated_request,
            mode="entry",
            max_attempts=3,
        )
        if send_res is None:
            with MT5_GLOBAL_LOCK:
                last_err = mt5.last_error()
            return {
                "executed": False,
                "stage": "order_send",
                "retcode": -1,
                "comment": f"order_send devolvió None: {last_err}",
                "request": validated_request,
            }

        success = send_res.retcode in (mt5.TRADE_RETCODE_DONE, mt5.TRADE_RETCODE_PLACED, 10009, 10008)
        telemetry = self._measure_execution_telemetry(symbol, side, validated_request, send_res, latency_ms)
        return {
            "executed": success,
            "stage": "order_send",
            "order_type": "LIMIT",
            "retcode": int(send_res.retcode),
            "comment": send_res.comment,
            "order_ticket": int(getattr(send_res, "order", 0)),
            "volume": float(getattr(send_res, "volume", validated_request["volume"])),
            "price": float(getattr(send_res, "price", validated_request["price"])),
            "request": validated_request,
            **telemetry,
        }

    # ------------------------------------------------------------------
    # 6. Gestión Activa de Posiciones Abiertas (Break-Even +1R, Trailing Stop, Cierre)
    # ------------------------------------------------------------------

    @staticmethod
    def is_real_trade_close_deal(deal: Any) -> bool:
        """Delega en el validador canónico de `learning_engine`."""
        return _is_real_close_deal(deal)

    @staticmethod
    def get_usd_currency_direction(symbol: str, side: str) -> str:
        """
        Normaliza la exposición direccional al dólar estadounidense (USD) para
        control de correlación entre pares directos (EURUSD, GBPUSD) e inversos (USDJPY, USDCAD).
        """
        sym = clean_symbol(symbol)
        s = str(side or "").upper()
        is_buy = s.startswith("BUY") or s == "LONG"
        is_sell = s.startswith("SELL") or s == "SHORT"
        if not (is_buy or is_sell):
            return "NEUTRAL"

        if sym.startswith("USD"):
            return "LONG_USD" if is_buy else "SHORT_USD"
        if len(sym) >= 6 and sym[3:6] == "USD":
            return "SHORT_USD" if is_buy else "LONG_USD"
        if "USD" in sym:
            return "SHORT_USD" if is_buy else "LONG_USD"
        return "NEUTRAL"

    @staticmethod
    def get_index_cluster(symbol: str) -> str:
        """
        Clasifica índices bursátiles en clústeres de alta correlación (ej. US100/US500/US30 -> 'US_INDICES',
        correlación intradía real +0.64 a +0.93) para impedir duplicación de riesgo bursátil sin BE+.
        """
        sym = clean_symbol(symbol)
        if any(tok in sym for tok in ("US100", "USTEC", "NAS100", "NDX", "US500", "SPX500", "US30", "DJ30")):
            return "US_INDICES"
        if any(tok in sym for tok in ("GER40", "GER30", "DE40", "DAX", "UK100", "FRA40", "EU50")):
            return "EU_INDICES"
        return ""

    @staticmethod
    def get_symbol_macro_currencies(symbol: str) -> set:
        """
        Devuelve el conjunto de divisas macroeconómicas a las que está expuesto un símbolo
        (ej. EURUSD -> {'EUR', 'USD'}, USDJPY -> {'USD', 'JPY'}, US100/XAUUSD -> {'USD'}).
        """
        sym = clean_symbol(symbol)
        if not sym:
            return set()
        known_ccy = {"USD", "EUR", "GBP", "JPY", "CAD", "CHF", "AUD", "NZD"}
        if MT5ExecutionEngine.get_index_cluster(sym) == "US_INDICES":
            return {"USD"}
        if any(tok in sym for tok in ("UK100",)):
            return {"GBP"}
        if any(tok in sym for tok in ("GER40", "GER30", "DE40", "DAX", "FRA40", "EU50")):
            return {"EUR"}
        if len(sym) >= 6 and sym[:6].isalpha():
            found = {c for c in (sym[:3], sym[3:6]) if c in known_ccy}
            if found:
                return found
        found = {c for c in known_ccy if c in sym}
        if not found and (sym.startswith("US") or "XAU" in sym or "GOLD" in sym):
            found.add("USD")
        return found

    @staticmethod
    def _is_high_nominal_volatility_symbol(
        symbol: str,
        specs: Optional[Dict[str, Any]] = None,
    ) -> bool:
        """
        Identifica índices (ej. US100/US500/US30/GER40) y activos de alta volatilidad nominal
        donde un colchón fijo de 0.6 pips resulta insuficiente frente al spread y slippage real.
        Los pares FX estándar (EURUSD, GBPUSD, USDJPY, USDCAD) devuelven False.
        """
        if MT5ExecutionEngine.get_index_cluster(symbol):
            return True
        sym = clean_symbol(symbol)
        if any(tok in sym for tok in ("XAU", "GOLD", "BTC", "ETH", "USOIL", "WTI", "BRENT")):
            return True
        if isinstance(specs, dict):
            try:
                if float(specs.get("pip_size", 0.0) or 0.0) >= 0.1:
                    return True
            except Exception:
                pass
        return False

    @staticmethod
    def estimate_commission_roundtrip_usd(
        symbol: str,
        volume: float,
        ticket: int = 0,
        cfg: Optional[Dict[str, Any]] = None,
        deals: Optional[Any] = None,
    ) -> float:
        """Estima o lee desde MT5 la comisión total (ida y vuelta) proporcional al volumen actual."""
        in_comm = 0.0
        in_vol = 0.0
        if deals is not None:
            try:
                for d in deals:
                    if getattr(d, "entry", -1) == 0:
                        in_comm += abs(float(getattr(d, "commission", 0.0)))
                        in_vol += max(0.0, float(getattr(d, "volume", 0.0) or 0.0))
            except Exception:
                in_comm = 0.0
                in_vol = 0.0
        elif ticket > 0:
            try:
                with MT5_GLOBAL_LOCK:
                    fetched_deals = mt5.history_deals_get(position=int(ticket))
                if fetched_deals:
                    for d in fetched_deals:
                        if getattr(d, "entry", -1) == 0:
                            in_comm += abs(float(getattr(d, "commission", 0.0)))
                            in_vol += max(0.0, float(getattr(d, "volume", 0.0) or 0.0))
            except Exception:
                in_comm = 0.0
                in_vol = 0.0
        sym_low = str(symbol or "").lower()
        if "micro" in sym_low:
            return 0.0
        c = cfg if cfg is not None else _load_cfg_safe()
        if in_comm > 0:
            vol_f = max(0.0, float(volume))
            scale = (min(vol_f, in_vol) / in_vol) if (in_vol > 0.0 and vol_f > 0.0) else 1.0
            eff_comm = in_comm * scale
            # For Traders (FTTrading-Server) cobra el 100% round-trip en ENTRY_IN ($0 en ENTRY_OUT).
            # Solo multiplicar x2 si el broker cobra por lado (`commission_charged_per_side=True`).
            per_side = bool(c.get("commission_charged_per_side", ".0" in sym_low))
            return round(eff_comm * 2.0, 2) if per_side else round(eff_comm, 2)
        if MT5ExecutionEngine.get_index_cluster(symbol):
            idx_comm = float(c.get("index_commission_per_lot_rt_usd", 0.0) or 0.0)
            return round(max(0.0, float(volume)) * max(0.0, idx_comm), 2)
        default_rt_per_lot = 3.0 if str(c.get("account_mode", "PROP_FIRM")).upper() == "PROP_FIRM" else (6.0 if ".0" in sym_low else 0.0)
        comm_per_lot = float(c.get("commission_per_lot_rt_usd", default_rt_per_lot))
        return round(max(0.0, float(volume)) * max(0.0, comm_per_lot), 2)

    def calculate_min_fee_coverage_price(
        self,
        symbol: str,
        volume: float,
        swap: float = 0.0,
        ticket: int = 0,
        specs: Optional[Dict[str, Any]] = None,
        cfg: Optional[Dict[str, Any]] = None,
        deals: Optional[Any] = None,
    ) -> Tuple[float, float]:
        """
        Calcula dinámicamente la distancia mínima de precio (`min_fee_coverage_price`)
        necesaria para cubrir la comisión ida y vuelta + cualquier swap negativo acumulado
        sobre el volumen actual de la posición usando `tick_value` y `tick_size` de MT5.
        Retorna `(min_fee_coverage_price, total_fee_usd)`.
        """
        vol = max(0.0, float(volume))
        round_trip_comm = self.estimate_commission_roundtrip_usd(symbol, vol, ticket=ticket, cfg=cfg, deals=deals)
        swap_cost = max(0.0, -float(swap or 0.0))
        total_fee_usd = round_trip_comm + swap_cost
        if total_fee_usd <= 0.0 or vol <= 0.0:
            return 0.0, round(total_fee_usd, 4)

        sp = specs if specs is not None else self.get_symbol_specs(symbol)
        point = float(sp.get("point", 1e-5) or 1e-5)
        tick_value = float(sp.get("trade_tick_value", 0.0) or 0.0)
        tick_size = float(sp.get("trade_tick_size", point) or point)
        if tick_value <= 0.0 or tick_size <= 0.0:
            return 0.0, round(total_fee_usd, 4)

        value_per_price_unit = (tick_value / tick_size) * vol
        if value_per_price_unit <= 0.0:
            return 0.0, round(total_fee_usd, 4)

        return total_fee_usd / value_per_price_unit, round(total_fee_usd, 4)

    def calculate_dynamic_be_lock_pips(
        self,
        symbol: str,
        specs: Dict[str, Any],
        base_lock_pips: float = 0.6,
        atr_m15_price: Optional[float] = None,
    ) -> float:
        """
        Calcula el colchón anti-slippage `be_lock_pips` por encima del equilibrio neto:
        - En pares FX estándar mantiene intacto `base_lock_pips`.
        - En US100 y activos de alta volatilidad nominal escala dinámicamente con ATR(14) M15
          y spread (ej. `max(base, round(atr_m15_pips * 0.04, 2))`) para absorber spread y slippage
          sin cerrar con `net_pnl < -0.05`.
        """
        base = float(base_lock_pips)
        if not self._is_high_nominal_volatility_symbol(symbol, specs):
            return base

        pip_size = max(float(specs.get("pip_size", 1.0) or 1.0), 1e-9)
        point = float(specs.get("point", 0.01) or 0.01)
        spread_pips = float(specs.get("spread_pips") or 0.0)
        if spread_pips <= 0.0 and float(specs.get("spread_points", 0) or 0) > 0.0:
            spread_pips = (float(specs["spread_points"]) * point) / pip_size

        atr_m15_pips = (
            (float(atr_m15_price) / pip_size)
            if (atr_m15_price is not None and float(atr_m15_price) > 0.0)
            else 0.0
        )
        vol_cushion = round(atr_m15_pips * 0.04, 2) if atr_m15_pips > 0.0 else 0.0
        if self.get_index_cluster(symbol):
            spread_slip_cushion = round(max(2.5, spread_pips * 2.5, spread_pips + 1.8), 2)
        else:
            spread_slip_cushion = round(max(base, spread_pips * 2.0), 2)

        return round(max(base, vol_cushion, spread_slip_cushion), 2)

    @staticmethod
    def _compute_planned_final_rr(
        entry: float,
        tp: float,
        is_buy: bool,
        sl: float = 0.0,
        initial_sl: float = 0.0,
        snap_rec: Optional[Dict[str, Any]] = None,
        st_rec: Optional[Dict[str, Any]] = None,
        pos: Optional[Dict[str, Any]] = None,
    ) -> float:
        """
        Calcula `planned_final_rr = abs(tp - entry) / abs(entry - initial_sl)` usando
        estrictamente el `initial_sl` original persistido al abrir el ticket, nunca un SL ya movido
        a Break-Even/Trailing ni un fallback sintético `tp/2`.
        """
        if entry <= 0.0 or tp <= 0.0:
            return 0.0
        if (is_buy and tp <= entry) or ((not is_buy) and tp >= entry):
            return 0.0

        def _is_losing_side_sl(cand: float) -> bool:
            return cand > 0.0 and ((is_buy and cand < entry) or ((not is_buy) and cand > entry))

        orig_sl = 0.0
        candidates: List[float] = []
        if isinstance(snap_rec, dict):
            candidates.append(float(snap_rec.get("sl") or 0.0))
        candidates.append(float(initial_sl or 0.0))
        if isinstance(pos, dict):
            candidates.append(float(pos.get("initial_sl") or 0.0))
        if isinstance(st_rec, dict):
            candidates.append(float(st_rec.get("initial_sl") or 0.0))
        candidates.append(float(sl or 0.0))

        for cand in candidates:
            if _is_losing_side_sl(cand):
                orig_sl = cand
                break

        orig_risk_dist = abs(entry - orig_sl) if orig_sl > 0.0 else 0.0
        if orig_risk_dist <= 0.0 and isinstance(snap_rec, dict):
            orig_risk_dist = float(snap_rec.get("initial_risk_dist") or 0.0)
        if orig_risk_dist <= 0.0 and isinstance(st_rec, dict):
            orig_risk_dist = float(st_rec.get("initial_risk_dist") or 0.0)
        if orig_risk_dist <= 0.0 and isinstance(pos, dict):
            if str(pos.get("initial_risk_dist_source") or "") != "synthetic":
                orig_risk_dist = float(pos.get("initial_risk_dist") or 0.0)

        if orig_risk_dist <= 0.0:
            return 0.0
        return abs(tp - entry) / orig_risk_dist

    @staticmethod
    def _validate_sltp_levels(
        is_buy: bool,
        mkt_price: float,
        cur_sl: float,
        cur_tp: float,
        new_sl: float,
        new_tp: float,
        specs: Dict[str, Any],
    ) -> Tuple[bool, str]:
        """Valida `SYMBOL_TRADE_STOPS_LEVEL` y `SYMBOL_TRADE_FREEZE_LEVEL` antes de modificar SL/TP."""
        if mkt_price <= 0.0:
            return True, "ok"
        point = float(specs.get("point", 1e-5) or 1e-5)
        stops_dist = max(0.0, float(specs.get("stops_level", 0) or 0)) * point
        freeze_dist = max(0.0, float(specs.get("freeze_level", 0) or 0)) * point
        eps = point * 1e-3

        if freeze_dist > 0.0:
            if cur_sl > 0.0 and abs(mkt_price - cur_sl) < freeze_dist - eps:
                return False, "blocked_by_freeze_level_sl"
            if cur_tp > 0.0 and abs(mkt_price - cur_tp) < freeze_dist - eps:
                return False, "blocked_by_freeze_level_tp"

        min_req = max(stops_dist, freeze_dist)
        if new_sl > 0.0:
            if is_buy and (mkt_price - new_sl) < min_req - eps:
                return False, "blocked_by_stops_level"
            if (not is_buy) and (new_sl - mkt_price) < min_req - eps:
                return False, "blocked_by_stops_level"

        if new_tp > 0.0 and min_req > 0.0:
            if is_buy and (new_tp - mkt_price) < min_req - eps:
                return False, "blocked_by_stops_level_tp"
            if (not is_buy) and (mkt_price - new_tp) < min_req - eps:
                return False, "blocked_by_stops_level_tp"

        return True, "ok"

    def _refresh_runner_position_after_partial(
        self,
        pos: Dict[str, Any],
        p_res: Dict[str, Any],
        v_step: float,
    ) -> Dict[str, Any]:
        """
        Refresca la posición viva en MT5 inmediatamente después de confirmar `close_position_partial()`
        para obtener `remaining_volume` y `swap` remanente reales del runner.
        Si hay latencia de refresco en MT5, aplica fallback determinista basado en el volumen cerrado.
        """
        ticket = int(pos["ticket"])
        orig_vol = float(pos["volume"])
        closed_vol = float(p_res.get("closed_volume") or 0.0)
        expected_rem = round(
            max(0.0, float(p_res.get("remaining_volume") or (orig_vol - closed_vol))),
            4,
        )
        vol_tol = max(float(v_step) * 0.25, 1e-6)

        live_pos = None
        for attempt in range(2):
            try:
                with MT5_GLOBAL_LOCK:
                    refreshed = mt5.positions_get(ticket=ticket)
                if refreshed:
                    cand = refreshed[0]
                    cand_vol = float(getattr(cand, "volume", orig_vol) or orig_vol)
                    if cand_vol < orig_vol - vol_tol:
                        live_pos = cand
                        break
            except Exception:
                break
            if attempt == 0:
                time.sleep(0.03)

        runner_pos = dict(pos)
        if live_pos is not None:
            runner_pos["volume"] = round(float(getattr(live_pos, "volume", expected_rem) or expected_rem), 4)
            runner_pos["swap"] = float(getattr(live_pos, "swap", pos.get("swap", 0.0)) or 0.0)
            runner_pos["price_current"] = float(getattr(live_pos, "price_current", pos["price_current"]) or pos["price_current"])
            runner_pos["sl"] = float(getattr(live_pos, "sl", pos["sl"]) or pos["sl"])
            runner_pos["tp"] = float(getattr(live_pos, "tp", pos["tp"]) or pos["tp"])
            runner_pos["runner_refreshed_from_mt5"] = True
        else:
            runner_pos["volume"] = expected_rem
            # Fallback conservador determinista: retener el swap negativo completo para nunca sub-cubrir al runner
            runner_pos["swap"] = float(pos.get("swap", 0.0) or 0.0)
            runner_pos["runner_refreshed_from_mt5"] = False
        return runner_pos

    def get_pending_orders(self, symbol: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        Devuelve la lista de órdenes pendientes activas en MT5 (LIMIT / STOP),
        necesaria para evitar órdenes duplicadas y contar exposición USD pendiente.
        """
        with MT5_GLOBAL_LOCK:
            self.ensure_connected()
            orders = mt5.orders_get(symbol=symbol) if symbol else mt5.orders_get()
        if not orders:
            return []

        type_map = {
            getattr(mt5, "ORDER_TYPE_BUY_LIMIT", 2): "BUY_LIMIT",
            getattr(mt5, "ORDER_TYPE_SELL_LIMIT", 3): "SELL_LIMIT",
            getattr(mt5, "ORDER_TYPE_BUY_STOP", 4): "BUY_STOP",
            getattr(mt5, "ORDER_TYPE_SELL_STOP", 5): "SELL_STOP",
            getattr(mt5, "ORDER_TYPE_BUY_STOP_LIMIT", 6): "BUY_STOP_LIMIT",
            getattr(mt5, "ORDER_TYPE_SELL_STOP_LIMIT", 7): "SELL_STOP_LIMIT",
        }
        buy_types = {
            getattr(mt5, "ORDER_TYPE_BUY", 0),
            getattr(mt5, "ORDER_TYPE_BUY_LIMIT", 2),
            getattr(mt5, "ORDER_TYPE_BUY_STOP", 4),
            getattr(mt5, "ORDER_TYPE_BUY_STOP_LIMIT", 6),
        }

        result: List[Dict[str, Any]] = []
        for o in orders:
            o_type = int(getattr(o, "type", -1))
            side = "BUY" if o_type in buy_types else "SELL"
            vol = float(getattr(o, "volume_current", 0.0) or getattr(o, "volume_initial", 0.0) or 0.0)
            result.append({
                "ticket": int(getattr(o, "ticket", 0)),
                "symbol": str(getattr(o, "symbol", "")),
                "side": side,
                "order_type": type_map.get(o_type, str(o_type)),
                "volume": vol,
                "price_open": float(getattr(o, "price_open", 0.0) or 0.0),
                "sl": float(getattr(o, "sl", 0.0) or 0.0),
                "tp": float(getattr(o, "tp", 0.0) or 0.0),
                "magic": int(getattr(o, "magic", 0) or 0),
                "comment": str(getattr(o, "comment", "") or ""),
                "time_setup": int(getattr(o, "time_setup", 0) or 0),
                "time_expiration": int(getattr(o, "time_expiration", 0) or 0),
            })
        return result

    def cancel_pending_order(self, ticket: int) -> Dict[str, Any]:
        """Cancela una orden pendiente (LIMIT/STOP) activa en MT5 mediante TRADE_ACTION_REMOVE."""
        with MT5_GLOBAL_LOCK:
            self.ensure_connected()
            req = {
                "action": mt5.TRADE_ACTION_REMOVE,
                "order": int(ticket),
            }
            res = mt5.order_send(req)
            last_err = mt5.last_error() if res is None else None
        if res is None:
            return {"ok": False, "ticket": int(ticket), "error": str(last_err)}
        ok = res.retcode in (mt5.TRADE_RETCODE_DONE, 10009)
        return {
            "ok": ok,
            "ticket": int(ticket),
            "retcode": int(res.retcode),
            "comment": res.comment,
        }

    def get_open_positions(self, symbol: Optional[str] = None) -> List[Dict[str, Any]]:
        """Devuelve la lista detallada de posiciones abiertas en MT5 con su múltiplo R y antigüedad en minutos."""
        with MT5_GLOBAL_LOCK:
            self.ensure_connected()
            raw_positions = mt5.positions_get(symbol=self.resolve_symbol(symbol)) if symbol else mt5.positions_get()
        if not raw_positions:
            return []

        server_now_ts = int(self.get_server_time().replace(tzinfo=timezone.utc).timestamp())
        snapshots_db: Dict[str, Any] = {}
        try:
            snap_file = PROJECT_ROOT / "trader" / "ai_trade_snapshots.json"
            if snap_file.exists():
                with open(snap_file, "r", encoding="utf-8") as sf:
                    raw_s = json.load(sf)
                    if isinstance(raw_s, dict):
                        snapshots_db = raw_s
        except Exception:
            snapshots_db = {}

        scaled_state = _load_scaled_exits_state()
        cfg_open = _load_cfg_safe()
        specs_cache: Dict[str, Optional[Dict[str, Any]]] = {}

        enriched: List[Dict[str, Any]] = []
        for pos in raw_positions:
            is_buy = pos.type == mt5.POSITION_TYPE_BUY
            side = "BUY" if is_buy else "SELL"
            entry = float(pos.price_open)
            current = float(pos.price_current)
            sl = float(pos.sl)
            tp = float(pos.tp)
            vol = float(pos.volume)
            pos_swap = float(getattr(pos, "swap", 0.0) or 0.0)
            time_open_ts = int(getattr(pos, "time", 0) or 0)
            minutes_open = max(0.0, (server_now_ts - time_open_ts) / 60.0) if time_open_ts > 0 else 0.0

            price_move = (current - entry) if is_buy else (entry - current)

            # Leer deals de la posición una sola vez (sirve para comisión + Crash Recovery real de parciales)
            pos_deals = None
            try:
                with MT5_GLOBAL_LOCK:
                    pos_deals = mt5.history_deals_get(position=int(pos.ticket))
            except Exception:
                pos_deals = None

            # Cobertura real de comisiones (ida/vuelta) + swap negativo acumulado antes de marcar is_at_break_even
            if pos.symbol not in specs_cache:
                try:
                    specs_cache[pos.symbol] = self.get_symbol_specs(pos.symbol)
                except Exception:
                    specs_cache[pos.symbol] = None
            pos_specs = specs_cache.get(pos.symbol)

            min_fee_coverage_price = 0.0
            total_fee_usd = 0.0
            if pos_specs is not None:
                min_fee_coverage_price, total_fee_usd = self.calculate_min_fee_coverage_price(
                    pos.symbol,
                    vol,
                    swap=pos_swap,
                    ticket=int(pos.ticket),
                    specs=pos_specs,
                    cfg=cfg_open,
                    deals=pos_deals,
                )
                pos_point = float(pos_specs.get("point", 1e-5) or 1e-5)
                eps = pos_point * 1e-4
                if is_buy:
                    is_at_be = (sl > 0.0) and (sl + eps >= entry + min_fee_coverage_price)
                else:
                    is_at_be = (sl > 0.0) and (sl - eps <= entry - min_fee_coverage_price)
            else:
                est_comm = self.estimate_commission_roundtrip_usd(
                    pos.symbol, vol, ticket=int(pos.ticket), cfg=cfg_open, deals=pos_deals
                )
                total_fee_usd = est_comm + max(0.0, -pos_swap)
                if total_fee_usd > 0.0:
                    # Sin specs para convertir comisión/swap a precio, no afirmar falsamente BE libre de pérdida
                    is_at_be = False
                else:
                    is_at_be = (is_buy and sl > entry) or (not is_buy and sl > 0 and sl < entry)

            t_key = str(int(pos.ticket))
            snap_risk_dist = 0.0
            snap_orig_vol = 0.0
            snap_initial_sl = 0.0
            snap_rec = snapshots_db.get(t_key)
            if isinstance(snap_rec, dict):
                snap_orig_vol = float(snap_rec.get("volume") or 0.0)
                s_ent = float(snap_rec.get("entry_price") or 0.0)
                s_sl = float(snap_rec.get("sl") or 0.0)
                if s_sl > 0.0 and ((is_buy and s_sl < entry) or (not is_buy and s_sl > entry)):
                    snap_initial_sl = s_sl
                snap_ird = float(snap_rec.get("initial_risk_dist") or 0.0)
                if snap_ird > 0:
                    snap_risk_dist = snap_ird
                elif s_ent > 0 and s_sl > 0 and ((is_buy and s_sl < s_ent) or (not is_buy and s_sl > s_ent)):
                    snap_risk_dist = abs(s_ent - s_sl)

            st_rec = scaled_state.get(t_key) if isinstance(scaled_state, dict) else None
            st_initial_sl = 0.0
            st_risk_dist = 0.0
            if isinstance(st_rec, dict):
                cand_st_sl = float(st_rec.get("initial_sl") or 0.0)
                if cand_st_sl > 0.0 and ((is_buy and cand_st_sl < entry) or (not is_buy and cand_st_sl > entry)):
                    st_initial_sl = cand_st_sl
                st_risk_dist = float(st_rec.get("initial_risk_dist") or 0.0)

            # Preservar SIEMPRE el riesgo inicial real (1.0R original) aunque el SL se haya estrechado o pasado a BE
            initial_sl = 0.0
            initial_risk_dist_source = "synthetic"
            if snap_risk_dist > 0:
                initial_risk_dist = snap_risk_dist
                initial_sl = snap_initial_sl
                initial_risk_dist_source = "snapshot"
            elif st_initial_sl > 0:
                initial_sl = st_initial_sl
                initial_risk_dist = abs(entry - st_initial_sl)
                initial_risk_dist_source = "scaled_state"
            elif st_risk_dist > 0:
                initial_risk_dist = st_risk_dist
                initial_risk_dist_source = "scaled_state"
            elif sl > 0 and ((is_buy and sl < entry) or (not is_buy and sl > entry)):
                initial_sl = sl
                initial_risk_dist = abs(entry - sl)
                initial_risk_dist_source = "live_sl"
            elif tp > 0:
                initial_risk_dist = abs(tp - entry) / 2.0
            else:
                initial_risk_dist = entry * 0.002

            planned_final_rr = self._compute_planned_final_rr(
                entry=entry,
                tp=tp,
                is_buy=is_buy,
                sl=sl,
                initial_sl=initial_sl,
                snap_rec=snap_rec,
                st_rec=st_rec,
                pos={"initial_risk_dist": initial_risk_dist, "initial_risk_dist_source": initial_risk_dist_source},
            )

            # Crash Recovery real vía deals históricos MT5: si ya existe un deal ENTRY_OUT o cayó el volumen vs ENTRY_IN
            mt5_has_partial_out = False
            mt5_in_vol = 0.0
            if pos_deals:
                for d in pos_deals:
                    if _is_real_close_deal(d):
                        mt5_has_partial_out = True
                    elif int(getattr(d, "entry", -1)) == 0 and int(getattr(d, "type", -1)) in (0, 1):
                        mt5_in_vol += max(0.0, float(getattr(d, "volume", 0.0) or 0.0))

            r_multiple = (price_move / initial_risk_dist) if initial_risk_dist > 0 else 0.0
            partial_done = bool(isinstance(st_rec, dict) and st_rec.get("partial_done"))
            if (not partial_done) and mt5_has_partial_out:
                partial_done = True
            ref_orig_vol = snap_orig_vol if snap_orig_vol > 0 else mt5_in_vol
            if (not partial_done) and ref_orig_vol > 0 and vol <= ref_orig_vol * 0.70:
                partial_done = True

            enriched.append(
                {
                    "ticket": int(pos.ticket),
                    "symbol": pos.symbol,
                    "side": side,
                    "volume": vol,
                    "original_volume": ref_orig_vol if ref_orig_vol > 0 else vol,
                    "partial_done": partial_done,
                    "price_open": entry,
                    "price_current": current,
                    "sl": sl,
                    "tp": tp,
                    "initial_sl": initial_sl,
                    "initial_risk_dist_source": initial_risk_dist_source,
                    "planned_final_rr": round(planned_final_rr, 3),
                    "profit": float(pos.profit),
                    "swap": pos_swap,
                    "time_open_ts": time_open_ts,
                    "minutes_open": round(minutes_open, 1),
                    "magic": int(pos.magic),
                    "comment": pos.comment,
                    "initial_risk_dist": initial_risk_dist,
                    "r_multiple": round(r_multiple, 2),
                    "min_fee_coverage_price": min_fee_coverage_price,
                    "is_at_break_even": bool(is_at_be),
                }
            )
        return enriched

    def modify_position_sltp(self, ticket: int, symbol: str, new_sl: float, new_tp: float) -> Dict[str, Any]:
        """Modifica el Stop Loss y Take Profit de una posición abierta (TRADE_ACTION_SLTP) validando stops_level y freeze_level."""
        with MT5_GLOBAL_LOCK:
            resolved = self.resolve_symbol(symbol)
            specs = self.get_symbol_specs(resolved)
            digits = int(specs["digits"])
            norm_sl = round(float(new_sl), digits) if new_sl > 0 else 0.0
            norm_tp = round(float(new_tp), digits) if new_tp > 0 else 0.0

            try:
                raw_pos = mt5.positions_get(ticket=int(ticket))
            except Exception:
                raw_pos = None
            if raw_pos:
                live_p = raw_pos[0]
                is_buy = live_p.type == mt5.POSITION_TYPE_BUY
                mkt_price = float(specs["bid"] if is_buy else specs["ask"])
                if mkt_price <= 0.0:
                    mkt_price = float(getattr(live_p, "price_current", 0.0) or 0.0)
                ok_lvl, reason = self._validate_sltp_levels(
                    is_buy=is_buy,
                    mkt_price=mkt_price,
                    cur_sl=float(getattr(live_p, "sl", 0.0) or 0.0),
                    cur_tp=float(getattr(live_p, "tp", 0.0) or 0.0),
                    new_sl=norm_sl,
                    new_tp=norm_tp,
                    specs=specs,
                )
                if not ok_lvl:
                    return {
                        "ok": False,
                        "retcode": -2,
                        "comment": reason,
                        "ticket": ticket,
                        "new_sl": norm_sl,
                        "new_tp": norm_tp,
                    }

            request = {
                "action": mt5.TRADE_ACTION_SLTP,
                "position": int(ticket),
                "symbol": resolved,
                "sl": norm_sl,
                "tp": norm_tp,
                "magic": int(self.magic),
            }
        res, request, _ = self._send_order_with_retry(request, mode="sltp", max_attempts=3, ticket=int(ticket))
        if res is None:
            with MT5_GLOBAL_LOCK:
                last_err = mt5.last_error()
            return {"ok": False, "error": str(last_err)}
        ok = res.retcode in (mt5.TRADE_RETCODE_DONE, 10009)
        return {
            "ok": ok,
            "retcode": int(res.retcode),
            "comment": res.comment,
            "ticket": ticket,
            "new_sl": request["sl"],
            "new_tp": request["tp"],
        }

    def calculate_break_even_plus_sl(
        self,
        pos: Dict[str, Any],
        specs: Dict[str, Any],
        lock_pips_buffer: float = 3.0,
        cfg: Optional[Dict[str, Any]] = None,
    ) -> Tuple[float, float, float]:
        """
        Calcula el precio exacto de Break-Even+ cubriendo:
        Entrada ± (Comisión real ida/vuelta + Swap en pips + `lock_pips_buffer` pips netos).
        Retorna `(target_sl, total_fee_usd, total_buffer_pips)`.
        """
        sym = str(pos["symbol"])
        pip_size = float(specs["pip_size"])
        entry = float(pos["price_open"])
        volume = float(pos["volume"])
        ticket = int(pos.get("ticket", 0))
        is_buy = str(pos["side"]).upper() == "BUY"

        round_trip_comm = self.estimate_commission_roundtrip_usd(sym, volume, ticket=ticket, cfg=cfg)
        swap_cost = max(0.0, -float(pos.get("swap", 0.0)))
        total_fee_to_cover = round_trip_comm + swap_cost

        val_per_pip = 0.0
        try:
            with MT5_GLOBAL_LOCK:
                test_val = mt5.order_calc_profit(0 if is_buy else 1, sym, volume, entry, entry + pip_size)
            val_per_pip = abs(float(test_val)) if test_val else 0.0
        except Exception:
            val_per_pip = 0.0
        if val_per_pip <= 0:
            tick_val = float(specs.get("trade_tick_value", 1.0) or 1.0)
            tick_sz = float(specs.get("trade_tick_size", specs.get("point", 1e-5)) or 1e-5)
            val_per_pip = tick_val * (pip_size / tick_sz) * volume

        pips_for_fee = (total_fee_to_cover / val_per_pip) if val_per_pip > 0 else 0.0
        total_buffer_pips = pips_for_fee + max(0.5, float(lock_pips_buffer))
        buffer_dist = total_buffer_pips * pip_size
        target_sl = (entry + buffer_dist) if is_buy else (entry - buffer_dist)
        return target_sl, round(total_fee_to_cover, 2), round(total_buffer_pips, 2)

    def close_position_partial(
        self,
        ticket: int,
        volume_to_close: float,
        comment: str = "TP1-Scaled-50pct",
    ) -> Dict[str, Any]:
        """
        Cierra parcialmente una posición abierta en MT5 respetando `volume_min` y `volume_step`.
        Garantiza que el volumen remanente (runner) sea >= `volume_min`; si no es divisible,
        retorna `ok=False` con `reason='not_splittable'` para activar el fallback seguro.
        """
        with MT5_GLOBAL_LOCK:
            self.ensure_connected()
            raw_pos = mt5.positions_get(ticket=int(ticket))
            if not raw_pos:
                return {"ok": False, "ticket": int(ticket), "error": "Posición no encontrada"}

            pos = raw_pos[0]
            sym = pos.symbol
            specs = self.get_symbol_specs(sym)
            v_min = float(specs["volume_min"])
            v_step = float(specs["volume_step"])
            cur_vol = float(pos.volume)

            steps_close = math.floor((float(volume_to_close) + 1e-9) / max(v_step, 1e-9))
            close_vol = round(steps_close * v_step, 4)
            rem_vol = round(cur_vol - close_vol, 4)

            if close_vol < v_min - 1e-9 or rem_vol < v_min - 1e-9:
                return {
                    "ok": False,
                    "ticket": int(ticket),
                    "symbol": sym,
                    "reason": "not_splittable",
                    "error": f"Volumen actual {cur_vol:.2f} no divisible limpiamente (min={v_min}, step={v_step}).",
                }

            is_buy = pos.type == mt5.POSITION_TYPE_BUY
            close_type = mt5.ORDER_TYPE_SELL if is_buy else mt5.ORDER_TYPE_BUY
            price = specs["bid"] if is_buy else specs["ask"]
            filling = self.get_supported_filling_mode(sym)

            request = {
                "action": mt5.TRADE_ACTION_DEAL,
                "position": int(pos.ticket),
                "symbol": sym,
                "volume": float(close_vol),
                "type": close_type,
                "price": float(price),
                "deviation": 20,
                "magic": int(self.magic),
                "comment": str(comment)[:28],
                "type_time": mt5.ORDER_TIME_GTC,
                "type_filling": filling,
            }
            check = self.pre_validate_order(request)
            if (not check.get("valid")) and int(check.get("retcode", 0)) in FATAL_ORDER_CHECK_RETCODES:
                return {
                    "ok": False,
                    "ticket": int(ticket),
                    "symbol": sym,
                    "retcode": int(check.get("retcode", -1)),
                    "comment": str(check.get("comment", "order_check_failed")),
                    "error": str(check.get("comment", "order_check_failed")),
                }
            req_to_send = check.get("request", request)

        res, req_to_send, _ = self._send_order_with_retry(
            req_to_send,
            mode="partial",
            max_attempts=3,
            ticket=int(ticket),
            orig_volume=cur_vol,
            v_step=v_step,
        )
        if res is None:
            with MT5_GLOBAL_LOCK:
                last_err = mt5.last_error()
            return {"ok": False, "ticket": int(ticket), "symbol": sym, "error": str(last_err)}
        ok = res.retcode in (mt5.TRADE_RETCODE_DONE, 10009)
        return {
            "ok": ok,
            "ticket": int(ticket),
            "symbol": sym,
            "closed_volume": close_vol,
            "remaining_volume": rem_vol,
            "fill_price": float(getattr(res, "price", req_to_send["price"]) or req_to_send["price"]),
            "deal_ticket": int(getattr(res, "deal", 0) or 0),
            "retcode": int(res.retcode),
            "comment": res.comment,
        }

    def apply_break_even_and_trailing(
        self,
        trigger_r: float = 1.45,
        lock_pips_buffer: float = 0.6,
        enable_trailing: bool = True,
        time_decay_minutes: float = 240.0,
        time_decay_min_r: float = 0.85,
        cfg: Optional[Dict[str, Any]] = None,
        macro_emergency_active: bool = False,
        macro_emergency_currencies: Optional[set] = None,
        force_prerollover_be: bool = False,
    ) -> List[Dict[str, Any]]:
        """
        Máquina de Estados Completa de Salidas Escalonadas y Gestión Activa (v3.0):
        - ESTADO 0 (OPEN_INITIAL):
          0a. Emergencia Macro (<20m High-Impact): parcial 50% + BE si >=+0.80R, o BE puro si >=+0.50R.
          0b. Toma Parcial TP1 (50%) + BE Puro (comisión + swap + 0.6p) según caso exacto del snapshot.
              Si el volumen no es divisible (ej. 0.01 lotes), usa fallback de BE diferido sin ahorcar.
          0c. Salida única (ej. VWAP_RANGE_MR): BE diferido limpio sin recorte oculto 0.65x.
          0d. Time-Decay por caso (240m ORB / 120-150m Wick & MR): pasa a BE puro si >= time_decay_min_r.
          0e. Estancamiento extremo en rango muerto (ADX<16, ±0.25R): recorta riesgo SL a -0.50R.
        - ESTADO 1 (PARTIAL_TAKEN_RUNNER_BE):
          1a. Trailing Estructural del Runner (50% restante) tras runner_trail_start_r (M15 swing + % ganancia).
          1b. Agotamiento Extremo M15 en Runner (>=+1.70R + pinbar >=50% en banda opuesta M15): bloquea >=+1.20R.
        """
        from strategy_spec import CASE_PROFILES, compute_wilder_adx, compute_wilder_atr

        positions = self.get_open_positions()
        actions_taken: List[Dict[str, Any]] = []

        scaled_state = _load_scaled_exits_state()
        open_tkeys = {str(int(p["ticket"])) for p in positions}
        # Limpiar tickets ya cerrados del archivo de estado de parciales
        stale_keys = [k for k in list(scaled_state.keys()) if k not in open_tkeys]
        if stale_keys:
            for sk in stale_keys:
                scaled_state.pop(sk, None)
            _save_scaled_exits_state(scaled_state)

        snapshots_db: Dict[str, Any] = {}
        try:
            snap_file = PROJECT_ROOT / "trader" / "ai_trade_snapshots.json"
            if snap_file.exists():
                with open(snap_file, "r", encoding="utf-8") as sf:
                    raw_s = json.load(sf)
                    if isinstance(raw_s, dict):
                        snapshots_db = raw_s
        except Exception:
            snapshots_db = {}

        for pos in positions:
            # Aislamiento H6: NO interferir en posiciones manuales (`magic == 0` sin snapshot del bot)
            if not self.is_bot_managed_position(pos, snapshots_db):
                continue
            sym = pos["symbol"]
            specs = self.get_symbol_specs(sym)
            pip_size = float(specs["pip_size"])
            point = float(specs["point"])
            entry = float(pos["price_open"])
            current = float(pos["price_current"])
            sl = float(pos["sl"])
            tp = float(pos["tp"])
            is_buy = pos["side"] == "BUY"
            r_mult = float(pos["r_multiple"])
            mins_open = float(pos.get("minutes_open", 0.0))
            ticket = int(pos["ticket"])
            t_key = str(ticket)
            init_risk_dist = float(pos.get("initial_risk_dist") or 0.0)
            partial_done = bool(pos.get("partial_done", False))

            # Cargar plan exacto de salida escalonada desde snapshot (o desde pos / defaults por caso)
            snap_rec = snapshots_db.get(t_key) if isinstance(snapshots_db, dict) else None
            st_rec = scaled_state.get(t_key) if isinstance(scaled_state, dict) else None
            sep = (
                (snap_rec.get("scaled_exit_plan") if isinstance(snap_rec, dict) else None)
                or (pos.get("scaled_exit_plan") if isinstance(pos.get("scaled_exit_plan"), dict) else None)
                or {}
            )
            case_id = str((snap_rec.get("case_id") if isinstance(snap_rec, dict) else "") or sep.get("case_id") or "")
            prof = CASE_PROFILES.get(case_id)

            cfg_scaled_on = bool((cfg or {}).get("enable_scaled_exits", True))
            if "enabled" in sep:
                scaled_enabled = bool(sep.get("enabled")) and cfg_scaled_on
            elif prof is not None:
                scaled_enabled = (float(prof["partial_close_pct"]) > 0.0) and cfg_scaled_on
            else:
                scaled_enabled = cfg_scaled_on
            partial_pct = float(sep.get("partial_close_pct", prof["partial_close_pct"] if prof else 0.50)) if scaled_enabled else 0.0
            tp1_r = float(sep.get("tp1_r", prof["tp1_r"] if prof else 1.25)) if scaled_enabled else 0.0
            base_be_lock_pips = float(sep.get("be_lock_pips", prof["be_lock_pips"] if prof else min(float(lock_pips_buffer), 0.6)))
            fallback_be_r = float(sep.get("fallback_be_r", prof["fallback_be_r"] if prof else float(trigger_r)))
            if float(trigger_r) >= 90.0:
                fallback_be_r = 99.0
            trail_start_r = float(sep.get("runner_trail_start_r", prof["runner_trail_start_r"] if prof else 1.80))
            trail_keep_frac = float(sep.get("runner_trail_keep_frac", prof["runner_trail_keep_frac"] if prof else 0.50))
            eff_decay_min = float(sep.get("time_decay_min", prof["time_decay_min"] if prof else float(time_decay_minutes)))
            eff_decay_r = float(sep.get("time_decay_min_r", prof["time_decay_min_r"] if prof else float(time_decay_min_r)))
            eff_stag_min = float(sep.get("stagnation_min", prof["stagnation_min"] if prof else 300.0))

            # Resolver initial_sl original (nunca un SL ya movido) y planned_final_rr para filtro >= 2.0R
            persisted_initial_sl = 0.0
            for _cand_sl in (
                float(snap_rec.get("sl") or 0.0) if isinstance(snap_rec, dict) else 0.0,
                float(pos.get("initial_sl") or 0.0),
                float(st_rec.get("initial_sl") or 0.0) if isinstance(st_rec, dict) else 0.0,
                sl,
            ):
                if _cand_sl > 0.0 and ((is_buy and _cand_sl < entry) or ((not is_buy) and _cand_sl > entry)):
                    persisted_initial_sl = _cand_sl
                    break

            planned_final_rr = self._compute_planned_final_rr(
                entry=entry,
                tp=tp,
                is_buy=is_buy,
                sl=sl,
                initial_sl=persisted_initial_sl,
                snap_rec=snap_rec,
                st_rec=st_rec,
                pos=pos,
            )
            partial_allowed_by_rr = planned_final_rr >= (2.0 - 1e-6)

            # Colchón dinámico anti-slippage en US100 / alta volatilidad nominal (FX estándar intacto)
            df_m15_cached = None
            atr15_cached: Optional[float] = None
            if self._is_high_nominal_volatility_symbol(sym, specs):
                try:
                    df_m15_cached = self.get_ohlcv(sym, "M15", count=35)
                    if df_m15_cached is not None and len(df_m15_cached) >= 16:
                        atr15_s = compute_wilder_atr(df_m15_cached, 14)
                        if len(atr15_s) > 0 and float(atr15_s.iloc[-1]) > 0.0:
                            atr15_cached = float(atr15_s.iloc[-1])
                except Exception:
                    df_m15_cached = None
                    atr15_cached = None

            be_lock_pips = self.calculate_dynamic_be_lock_pips(
                sym,
                specs,
                base_lock_pips=base_be_lock_pips,
                atr_m15_price=atr15_cached,
            )

            stops_dist = max(0.0, float(specs.get("stops_level", 0) or 0)) * point
            freeze_dist = max(0.0, float(specs.get("freeze_level", 0) or 0)) * point
            min_stop_dist = max(stops_dist, freeze_dist)

            # Verificar si el volumen actual es divisible en MT5
            v_min = float(specs["volume_min"])
            v_step = float(specs["volume_step"])
            cur_vol = float(pos["volume"])
            close_vol = round(math.floor((cur_vol * partial_pct + 1e-9) / max(v_step, 1e-9)) * v_step, 4) if partial_pct > 0 else 0.0
            is_splittable = (close_vol >= v_min - 1e-9) and ((cur_vol - close_vol) >= v_min - 1e-9)

            # Cálculo perezoso de pure_be_sl pre-parcial: en trades elegibles para parcial (>= 2.0R)
            # se ejecuta primero close_position_partial() y luego se calcula sobre remaining_volume + swap remanente.
            _pre_be_cache: Optional[Tuple[float, float, float, bool]] = None

            def _get_pre_partial_be() -> Tuple[float, float, float, bool]:
                nonlocal _pre_be_cache
                if _pre_be_cache is None:
                    p_sl, t_fee, p_buf = self.calculate_break_even_plus_sl(
                        pos, specs, lock_pips_buffer=be_lock_pips, cfg=cfg
                    )
                    alr_prot = (is_buy and sl >= p_sl - point * 2) or (
                        not is_buy and sl > 0 and sl <= p_sl + point * 2
                    )
                    _pre_be_cache = (p_sl, t_fee, p_buf, alr_prot)
                return _pre_be_cache

            # Modo Set & Forget puro: si scaled_enabled=False y trigger_r >= 90.0 (break_even_trigger_r=0.0),
            # NO ejecutar cierres parciales ni mover SL a BE por emergencia macro (respetar SL/TP completo).
            is_set_and_forget_pure = (not scaled_enabled) and (float(trigger_r) >= 90.0)

            # ── ESTADO 0a: EMERGENCIA MACRO (<20m High-Impact · acotada por divisa expuesta) ──
            macro_currs_norm = (
                {str(c).upper() for c in macro_emergency_currencies if c}
                if macro_emergency_currencies
                else set()
            )
            pos_macro_emergency = (not is_set_and_forget_pure) and bool(macro_emergency_active) and (
                (not macro_currs_norm)
                or bool(self.get_symbol_macro_currencies(sym) & macro_currs_norm)
            )
            if pos_macro_emergency:
                pure_be_sl_m, total_fee_usd_m, pure_buf_pips_m, already_protected_m = _get_pre_partial_be()
                if not already_protected_m:
                    if (not partial_done) and partial_allowed_by_rr and is_splittable and r_mult >= 0.80:
                        p_res = self.close_position_partial(ticket, close_vol, comment="Macro-Partial-50pct")
                        if p_res.get("ok"):
                            partial_done = True
                            # Persistencia inmediata ANTES de refrescar MT5 (elimina ventana de 250ms de Crash Recovery)
                            scaled_state[t_key] = {
                                "partial_done": True,
                                "reason": "MACRO_PARTIAL_AND_BE",
                                "closed_vol": p_res["closed_volume"],
                                "remaining_vol": p_res.get("remaining_volume", round(cur_vol - close_vol, 4)),
                                "initial_sl": persisted_initial_sl,
                                "initial_risk_dist": init_risk_dist,
                                "planned_final_rr": round(planned_final_rr, 3),
                                "tp1_fill_price": p_res["fill_price"],
                                "at_utc": datetime.now(timezone.utc).isoformat(),
                            }
                            _save_scaled_exits_state(scaled_state)
                            runner_pos = self._refresh_runner_position_after_partial(pos, p_res, v_step)
                            runner_vol = float(runner_pos["volume"])
                            runner_current = float(runner_pos["price_current"])
                            runner_sl = float(runner_pos["sl"])
                            runner_tp = float(runner_pos["tp"])
                            if runner_vol != scaled_state[t_key]["remaining_vol"]:
                                scaled_state[t_key]["remaining_vol"] = runner_vol
                                _save_scaled_exits_state(scaled_state)
                            pure_be_sl_r, total_fee_usd_r, pure_buf_pips_r = self.calculate_break_even_plus_sl(
                                runner_pos, specs, lock_pips_buffer=be_lock_pips, cfg=cfg
                            )
                            min_breath = max(min_stop_dist, pip_size * 2.0)
                            ok_lvl, _ = self._validate_sltp_levels(
                                is_buy, runner_current, runner_sl, runner_tp, pure_be_sl_r, runner_tp, specs
                            )
                            valid_m_be = ok_lvl and (
                                (is_buy and pure_be_sl_r <= runner_current - min_breath and (runner_sl <= 0 or pure_be_sl_r > runner_sl))
                                or (not is_buy and pure_be_sl_r >= runner_current + min_breath and (runner_sl <= 0 or pure_be_sl_r < runner_sl))
                            )
                            mod = (
                                self.modify_position_sltp(ticket, sym, pure_be_sl_r, runner_tp)
                                if valid_m_be
                                else {"ok": True, "ticket": ticket, "new_sl": runner_sl, "new_tp": runner_tp}
                            )
                            mod.update({
                                "action": "MACRO_PARTIAL_AND_BE",
                                "symbol": sym,
                                "r_multiple": r_mult,
                                "closed_volume": p_res["closed_volume"],
                                "remaining_volume": runner_vol,
                                "tp1_fill_price": p_res["fill_price"],
                                "covered_fees_usd": total_fee_usd_r,
                                "buffer_pips": pure_buf_pips_r,
                            })
                            actions_taken.append(mod)
                            continue
                    elif r_mult >= 0.50:
                        min_breath = max(min_stop_dist, pip_size * 2.0)
                        ok_lvl, _ = self._validate_sltp_levels(
                            is_buy, current, sl, tp, pure_be_sl_m, tp, specs
                        )
                        valid_m = ok_lvl and (
                            (is_buy and pure_be_sl_m <= current - min_breath and (sl <= 0 or pure_be_sl_m > sl))
                            or (not is_buy and pure_be_sl_m >= current + min_breath and (sl <= 0 or pure_be_sl_m < sl))
                        )
                        if valid_m:
                            mod = self.modify_position_sltp(ticket, sym, pure_be_sl_m, tp)
                            mod.update({
                                "action": "MACRO_PROTECT_BE",
                                "symbol": sym,
                                "r_multiple": r_mult,
                                "covered_fees_usd": total_fee_usd_m,
                                "buffer_pips": pure_buf_pips_m,
                            })
                            actions_taken.append(mod)
                            continue

            # ── ESTADO 0a-PRE: PROTECCIÓN FORZADA PRE-ROLLOVER (15:55 VNZ Lun-Jue) ─────
            if force_prerollover_be:
                pure_be_sl_pre, total_fee_usd_pre, pure_buf_pips_pre, already_protected_pre = _get_pre_partial_be()
                if (not already_protected_pre) and (r_mult >= float(trigger_r) or partial_done):
                    min_breath = max(min_stop_dist, pip_size * 2.0)
                    ok_lvl, _ = self._validate_sltp_levels(
                        is_buy, current, sl, tp, pure_be_sl_pre, tp, specs
                    )
                    valid_pre = ok_lvl and (
                        (is_buy and pure_be_sl_pre <= current - min_breath and (sl <= 0 or pure_be_sl_pre > sl))
                        or (not is_buy and pure_be_sl_pre >= current + min_breath and (sl <= 0 or pure_be_sl_pre < sl))
                    )
                    if valid_pre:
                        mod = self.modify_position_sltp(ticket, sym, pure_be_sl_pre, tp)
                        mod.update({
                            "action": "PREROLLOVER_FORCE_BE",
                            "symbol": sym,
                            "r_multiple": r_mult,
                            "covered_fees_usd": total_fee_usd_pre,
                            "buffer_pips": pure_buf_pips_pre,
                        })
                        actions_taken.append(mod)
                        continue

            # ── ESTADO 0b: TOMA PARCIAL ESCALONADA TP1 (50%) + BE PURO (SOLO SI planned_final_rr >= 2.0R) ─
            if scaled_enabled and partial_allowed_by_rr and (not partial_done) and tp1_r > 0.0 and r_mult >= tp1_r:
                if is_splittable:
                    # 1) Ejecutar primero el cierre parcial del 50% sobre el mismo ticket único
                    p_res = self.close_position_partial(ticket, close_vol, comment="TP1-Scaled-50pct")
                    if p_res.get("ok"):
                        partial_done = True
                        # 2) Persistir INMEDIATAMENTE en scaled_exits.json ANTES de refrescar MT5 (Crash Recovery cero ventana)
                        scaled_state[t_key] = {
                            "partial_done": True,
                            "reason": "SCALED_PARTIAL_TP1",
                            "case_id": case_id,
                            "closed_vol": p_res["closed_volume"],
                            "remaining_vol": p_res.get("remaining_volume", round(cur_vol - close_vol, 4)),
                            "initial_sl": persisted_initial_sl,
                            "initial_risk_dist": init_risk_dist,
                            "planned_final_rr": round(planned_final_rr, 3),
                            "tp1_r": tp1_r,
                            "tp1_fill_price": p_res["fill_price"],
                            "at_utc": datetime.now(timezone.utc).isoformat(),
                        }
                        _save_scaled_exits_state(scaled_state)

                        # 3) Refrescar posición viva desde MT5 para obtener remaining_volume y swap remanente reales
                        runner_pos = self._refresh_runner_position_after_partial(pos, p_res, v_step)
                        runner_vol = float(runner_pos["volume"])
                        runner_current = float(runner_pos["price_current"])
                        runner_sl = float(runner_pos["sl"])
                        runner_tp = float(runner_pos["tp"])
                        if runner_vol != scaled_state[t_key]["remaining_vol"]:
                            scaled_state[t_key]["remaining_vol"] = runner_vol
                            _save_scaled_exits_state(scaled_state)

                        # 3) Calcular pure_be_sl DESPUÉS del parcial sobre remaining_volume + swap y comisión remanentes
                        pure_be_sl, total_fee_usd, pure_buf_pips = self.calculate_break_even_plus_sl(
                            runner_pos, specs, lock_pips_buffer=be_lock_pips, cfg=cfg
                        )
                        min_breath = max(min_stop_dist, pip_size * 2.0)
                        ok_lvl, _ = self._validate_sltp_levels(
                            is_buy, runner_current, runner_sl, runner_tp, pure_be_sl, runner_tp, specs
                        )
                        valid_be = ok_lvl and (
                            (is_buy and pure_be_sl <= runner_current - min_breath and (runner_sl <= 0 or pure_be_sl > runner_sl))
                            or (not is_buy and pure_be_sl >= runner_current + min_breath and (runner_sl <= 0 or pure_be_sl < runner_sl))
                        )
                        mod = (
                            self.modify_position_sltp(ticket, sym, pure_be_sl, runner_tp)
                            if valid_be
                            else {"ok": True, "ticket": ticket, "new_sl": runner_sl, "new_tp": runner_tp}
                        )
                        mod.update({
                            "action": "SCALED_PARTIAL_TP1_AND_BE",
                            "symbol": sym,
                            "case_id": case_id,
                            "r_multiple": r_mult,
                            "planned_final_rr": round(planned_final_rr, 2),
                            "tp1_r": tp1_r,
                            "closed_volume": p_res["closed_volume"],
                            "remaining_volume": runner_vol,
                            "tp1_fill_price": p_res["fill_price"],
                            "covered_fees_usd": total_fee_usd,
                            "buffer_pips": pure_buf_pips,
                        })
                        actions_taken.append(mod)
                        continue
                else:
                    # Fallback limpio para volumen mínimo no divisible: BE diferido en fallback_be_r
                    pure_be_sl, total_fee_usd, pure_buf_pips, already_protected = _get_pre_partial_be()
                    if (not already_protected) and r_mult >= fallback_be_r:
                        min_breath = max(min_stop_dist, pip_size * 3.0)
                        ok_lvl, _ = self._validate_sltp_levels(is_buy, current, sl, tp, pure_be_sl, tp, specs)
                        valid_fb = ok_lvl and (
                            (is_buy and pure_be_sl <= current - min_breath and (sl <= 0 or pure_be_sl > sl))
                            or (not is_buy and pure_be_sl >= current + min_breath and (sl <= 0 or pure_be_sl < sl))
                        )
                        if valid_fb:
                            mod = self.modify_position_sltp(ticket, sym, pure_be_sl, tp)
                            mod.update({
                                "action": "BE_PURE_FALLBACK_MINVOL",
                                "symbol": sym,
                                "r_multiple": r_mult,
                                "covered_fees_usd": total_fee_usd,
                                "buffer_pips": pure_buf_pips,
                            })
                            actions_taken.append(mod)
                            continue

            pure_be_sl, total_fee_usd, pure_buf_pips, already_protected = _get_pre_partial_be()

            # ── ESTADO 0c / 0d: SALIDA ÚNICA O TIME-DECAY (SIN AHORCAR EL 2R) ─────────
            if not already_protected:
                hit_single_be = (not scaled_enabled) and (fallback_be_r < 90.0) and (r_mult >= fallback_be_r)
                hit_time_decay = (float(time_decay_minutes) < 900000.0) and (mins_open >= eff_decay_min) and (r_mult >= eff_decay_r)
                if hit_single_be or hit_time_decay:
                    min_breath = max(min_stop_dist, pip_size * 3.0)
                    ok_lvl, _ = self._validate_sltp_levels(is_buy, current, sl, tp, pure_be_sl, tp, specs)
                    valid_dist = ok_lvl and (
                        (is_buy and pure_be_sl <= (current - min_breath) and (sl <= 0 or pure_be_sl > sl))
                        or (not is_buy and pure_be_sl >= (current + min_breath) and (sl <= 0 or pure_be_sl < sl))
                    )
                    if valid_dist:
                        mod = self.modify_position_sltp(ticket, sym, pure_be_sl, tp)
                        if mod.get("ok") and persisted_initial_sl > 0 and t_key not in scaled_state:
                            scaled_state[t_key] = {
                                "partial_done": False,
                                "reason": "BREAK_EVEN_PURE_SINGLE" if hit_single_be else "BREAK_EVEN_TIME_DECAY",
                                "case_id": case_id,
                                "initial_sl": persisted_initial_sl,
                                "initial_risk_dist": init_risk_dist,
                                "planned_final_rr": round(planned_final_rr, 3),
                                "at_utc": datetime.now(timezone.utc).isoformat(),
                            }
                            _save_scaled_exits_state(scaled_state)
                        mod.update({
                            "action": "BREAK_EVEN_PURE_SINGLE" if hit_single_be else "BREAK_EVEN_TIME_DECAY",
                            "symbol": sym,
                            "r_multiple": r_mult,
                            "minutes_open": mins_open,
                            "covered_fees_usd": total_fee_usd,
                            "buffer_pips": pure_buf_pips,
                        })
                        actions_taken.append(mod)
                        continue

                # ── ESTADO 0e: ESTANCAMIENTO EXTREMO EN RANGO MUERTO -> RECORTAR SL A -0.50R ─
                if (float(trigger_r) < 90.0) and mins_open >= eff_stag_min and (-0.25 <= r_mult <= 0.25) and init_risk_dist > 0:
                    try:
                        df_m5_st = self.get_ohlcv(sym, "M5", count=60)
                        adx_st, _, _ = compute_wilder_adx(df_m5_st, 14)
                        if adx_st < 16.0:
                            half_sl = (entry - 0.50 * init_risk_dist) if is_buy else (entry + 0.50 * init_risk_dist)
                            min_breath = max(min_stop_dist, pip_size * 3.0)
                            ok_lvl, _ = self._validate_sltp_levels(is_buy, current, sl, tp, half_sl, tp, specs)
                            improves_sl = ok_lvl and (
                                (is_buy and half_sl > sl + pip_size and half_sl <= current - min_breath)
                                or (not is_buy and (sl == 0 or half_sl < sl - pip_size) and half_sl >= current + min_breath)
                            )
                            if improves_sl:
                                mod = self.modify_position_sltp(ticket, sym, half_sl, tp)
                                mod.update({
                                    "action": "STAGNATION_RISK_CUT_HALF",
                                    "symbol": sym,
                                    "r_multiple": r_mult,
                                    "minutes_open": mins_open,
                                    "buffer_pips": round(abs(entry - half_sl) / max(pip_size, 1e-9), 1),
                                })
                                actions_taken.append(mod)
                                continue
                    except Exception:
                        pass

            # ── ESTADO 1: RUNNER PROTEGIDO (REINTENTO BE + TRAILING ESTRUCTURAL + EXHAUSTION LOCK) ───
            if (partial_done or already_protected) and (enable_trailing or partial_done) and init_risk_dist > 0:
                # 1.0 Reintento idempotente de BE puro si tras el parcial del 50% el SL aún no alcanzó protección BE+
                if partial_done and (not already_protected):
                    min_breath_retry = max(min_stop_dist, pip_size * 2.0)
                    ok_lvl_r, _ = self._validate_sltp_levels(is_buy, current, sl, tp, pure_be_sl, tp, specs)
                    valid_be_retry = ok_lvl_r and (
                        (is_buy and pure_be_sl <= current - min_breath_retry and (sl <= 0 or pure_be_sl > sl))
                        or (not is_buy and pure_be_sl >= current + min_breath_retry and (sl <= 0 or pure_be_sl < sl))
                    )
                    if valid_be_retry:
                        mod_be = self.modify_position_sltp(ticket, sym, pure_be_sl, tp)
                        mod_be.update({
                            "action": "RUNNER_BE_RETRY_PROTECTED",
                            "symbol": sym,
                            "case_id": case_id,
                            "r_multiple": r_mult,
                            "covered_fees_usd": total_fee_usd,
                            "buffer_pips": pure_buf_pips,
                        })
                        actions_taken.append(mod_be)
                        if mod_be.get("ok"):
                            sl = float(mod_be.get("new_sl", pure_be_sl))
                            already_protected = True
                        else:
                            continue

                df_m15_r = df_m15_cached
                atr15_r = atr15_cached if (atr15_cached is not None and atr15_cached > 0.0) else (pip_size * 8.0)
                if df_m15_r is None:
                    try:
                        df_m15_r = self.get_ohlcv(sym, "M15", count=35)
                        if df_m15_r is not None and len(df_m15_r) >= 16:
                            atr15_s = compute_wilder_atr(df_m15_r, 14)
                            if len(atr15_s) > 0 and float(atr15_s.iloc[-1]) > 0:
                                atr15_r = float(atr15_s.iloc[-1])
                    except Exception:
                        df_m15_r = None

                min_breath_r = max(min_stop_dist, 0.35 * atr15_r, pip_size * 3.0)

                # 1b. Agotamiento extremo M15 en banda opuesta con runner >= +1.70R -> bloquear >= +1.20R
                exhaustion_lock_sl: Optional[float] = None
                if r_mult >= 1.70 and df_m15_r is not None and len(df_m15_r) >= 22:
                    try:
                        c15 = df_m15_r["close"].astype(float)
                        m15 = c15.rolling(20).mean()
                        s15 = c15.rolling(20).std(ddof=0)
                        bb_u15 = float((m15 + 2.0 * s15).iloc[-2])
                        bb_l15 = float((m15 - 2.0 * s15).iloc[-2])
                        b_prev = df_m15_r.iloc[-2]
                        h15, l15, o15, cp15 = float(b_prev["high"]), float(b_prev["low"]), float(b_prev["open"]), float(b_prev["close"])
                        rng15 = max(h15 - l15, 1e-9)
                        uw15 = max(0.0, h15 - max(o15, cp15)) / rng15
                        lw15 = max(0.0, min(o15, cp15) - l15) / rng15
                        if is_buy and (h15 >= bb_u15 or current >= bb_u15) and uw15 >= 0.50:
                            exhaustion_lock_sl = entry + 1.20 * init_risk_dist
                        elif (not is_buy) and (l15 <= bb_l15 or current <= bb_l15) and lw15 >= 0.50:
                            exhaustion_lock_sl = entry - 1.20 * init_risk_dist
                    except Exception:
                        exhaustion_lock_sl = None

                if exhaustion_lock_sl is not None:
                    ok_lvl, _ = self._validate_sltp_levels(is_buy, current, sl, tp, exhaustion_lock_sl, tp, specs)
                    valid_ex = ok_lvl and (
                        (is_buy and exhaustion_lock_sl > sl + pip_size and exhaustion_lock_sl <= current - min_breath_r)
                        or (not is_buy and (sl == 0 or exhaustion_lock_sl < sl - pip_size) and exhaustion_lock_sl >= current + min_breath_r)
                    )
                    if valid_ex:
                        mod = self.modify_position_sltp(ticket, sym, exhaustion_lock_sl, tp)
                        mod.update({
                            "action": "RUNNER_EXHAUSTION_LOCK",
                            "symbol": sym,
                            "r_multiple": r_mult,
                            "buffer_pips": round(abs(exhaustion_lock_sl - entry) / max(pip_size, 1e-9), 1),
                        })
                        actions_taken.append(mod)
                        continue

                # 1a. Trailing estructural del Runner tras superar trail_start_r
                if r_mult >= trail_start_r:
                    locked_dist = abs(current - entry) * trail_keep_frac
                    pct_sl = (entry + locked_dist) if is_buy else (entry - locked_dist)
                    struct_sl = pct_sl
                    if df_m15_r is not None and len(df_m15_r) >= 4:
                        try:
                            if is_buy:
                                sw2 = float(df_m15_r["low"].iloc[-3:-1].min()) - 0.25 * atr15_r
                                struct_sl = min(pct_sl, sw2) if sw2 > pure_be_sl else pct_sl
                            else:
                                sw2 = float(df_m15_r["high"].iloc[-3:-1].max()) + 0.25 * atr15_r
                                struct_sl = max(pct_sl, sw2) if sw2 < pure_be_sl else pct_sl
                        except Exception:
                            struct_sl = pct_sl

                    trail_sl = max(struct_sl, pure_be_sl) if is_buy else min(struct_sl, pure_be_sl)
                    ok_lvl, _ = self._validate_sltp_levels(is_buy, current, sl, tp, trail_sl, tp, specs)
                    should_update = ok_lvl and (
                        (is_buy and trail_sl > sl + pip_size and trail_sl <= current - min_breath_r)
                        or (not is_buy and (sl == 0 or trail_sl < sl - pip_size) and trail_sl >= current + min_breath_r)
                    )
                    if should_update:
                        mod = self.modify_position_sltp(ticket, sym, trail_sl, tp)
                        mod.update({
                            "action": "RUNNER_STRUCTURAL_TRAILING",
                            "symbol": sym,
                            "r_multiple": r_mult,
                            "buffer_pips": round(abs(trail_sl - entry) / max(pip_size, 1e-9), 1),
                        })
                        actions_taken.append(mod)

        return actions_taken

    def close_position(self, ticket: int) -> Dict[str, Any]:
        """Cierra una posición abierta por su ticket enviando la orden opuesta con position=ticket y retry controlado."""
        with MT5_GLOBAL_LOCK:
            self.ensure_connected()
            raw_pos = mt5.positions_get(ticket=int(ticket))
            if not raw_pos:
                return {"ok": False, "ticket": ticket, "error": "Posición no encontrada"}

            pos = raw_pos[0]
            sym = pos.symbol
            specs = self.get_symbol_specs(sym)
            is_buy = pos.type == mt5.POSITION_TYPE_BUY
            close_type = mt5.ORDER_TYPE_SELL if is_buy else mt5.ORDER_TYPE_BUY
            price = specs["bid"] if is_buy else specs["ask"]
            filling = self.get_supported_filling_mode(sym)

            request = {
                "action": mt5.TRADE_ACTION_DEAL,
                "position": int(pos.ticket),
                "symbol": sym,
                "volume": float(pos.volume),
                "type": close_type,
                "price": float(price),
                "deviation": 20,
                "magic": int(self.magic),
                "comment": "Close-AI-HedgeFund",
                "type_time": mt5.ORDER_TIME_GTC,
                "type_filling": filling,
            }
            check = self.pre_validate_order(request)
            if (not check.get("valid")) and int(check.get("retcode", 0)) in FATAL_ORDER_CHECK_RETCODES:
                return {
                    "ok": False,
                    "ticket": ticket,
                    "symbol": sym,
                    "retcode": int(check.get("retcode", -1)),
                    "comment": str(check.get("comment", "order_check_failed")),
                    "error": str(check.get("comment", "order_check_failed")),
                }
            req_to_send = check.get("request", request)

        res, _, _ = self._send_order_with_retry(req_to_send, mode="close", max_attempts=3, ticket=int(ticket))
        if res is None:
            with MT5_GLOBAL_LOCK:
                last_err = mt5.last_error()
            return {"ok": False, "ticket": ticket, "error": str(last_err)}
        ok = res.retcode in (mt5.TRADE_RETCODE_DONE, 10009)
        return {
            "ok": ok,
            "ticket": ticket,
            "symbol": sym,
            "retcode": int(res.retcode),
            "comment": res.comment,
        }

    def close_all_positions(self, symbol: Optional[str] = None) -> List[Dict[str, Any]]:
        """Cierra todas las posiciones abiertas en MT5 (o las de un símbolo específico)."""
        positions = self.get_open_positions(symbol=symbol)
        results: List[Dict[str, Any]] = []
        for p in positions:
            results.append(self.close_position(p["ticket"]))
        return results
