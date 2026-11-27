"""
learning_engine.py — Diario Cuantitativo Real, Capital Vivo y Autoaprendizaje Adaptativo
Para SUPERMETATRADER (`d:\\SUPERMETATRADER`).

Responsabilidades:
1. Normalización canónica de símbolos entre brokers (For Traders estándar/sufijos y Deriv).
2. Auto-detección de escalones de fondeo ($15K -> $100K -> $300K) y cálculo sobre Capital Vivo (`min(balance, equity)`).
3. Sincronización de operaciones cerradas reales desde MT5 (`history_deals_get`), excluyendo depósitos/retiros (`type >= 2`).
4. Estadísticas Bayesianas y telemetría real de ejecución (slippage, spread, latencia).
"""

from __future__ import annotations

import datetime as dt
import json
import os
import re
import threading
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import MetaTrader5 as mt5

STATE_DIR = Path(__file__).resolve().parent / "trader" / "state"
JOURNAL_PATH = STATE_DIR / "trade_journal.json"
LEARNING_STATS_PATH = STATE_DIR / "learning_stats.json"
TELEMETRY_PATH = STATE_DIR / "execution_telemetry.json"

PROP_FIRM_RISK_PCT_LOCK = 0.50
PROP_FIRM_TIERS = (5000.0, 10000.0, 15000.0, 25000.0, 50000.0, 100000.0, 200000.0, 300000.0)
_BROKER_SUFFIX_RE = re.compile(r"(?:micro|\.(?:0|conv|raw|r|m|ecn|pro|i|ft|std|a|b|micro))+$", re.IGNORECASE)

# Lock global reentrante único para serializar todo acceso IPC a la API C de MetaTrader 5 (no es thread-safe)
MT5_GLOBAL_LOCK: threading.RLock = threading.RLock()
# Lock global para serializar lectura-modificación-escritura de trader/config.json entre hilos (evita Lost Update de /stop)
CONFIG_FILE_LOCK: threading.RLock = threading.RLock()
_JSON_LOCKS_GUARD: threading.Lock = threading.Lock()
_JSON_PATH_LOCKS: Dict[str, threading.RLock] = {}


def _get_json_file_lock(path: Path) -> threading.RLock:
    key = str(Path(path).resolve()).lower()
    if key.endswith("config.json"):
        return CONFIG_FILE_LOCK
    with _JSON_LOCKS_GUARD:
        lk = _JSON_PATH_LOCKS.get(key)
        if lk is None:
            lk = threading.RLock()
            _JSON_PATH_LOCKS[key] = lk
        return lk


def write_json_atomic_durable(path: Path, data: Any) -> None:
    """
    Escritura atómica y durable a disco (anti-corrupción ante corte eléctrico y anti-WinError 32 en Windows):
    - Usa un lock reentrante por ruta destino
    - Crea un archivo temporal único por proceso+hilo (`<name>.<pid>.<tid>.tmp`)
    - Ejecuta `flush()` + `os.fsync()` antes de `os.replace()`
    """
    target = Path(path)
    lock = _get_json_file_lock(target)
    with lock:
        target.parent.mkdir(parents=True, exist_ok=True)
        tmp = target.parent / f"{target.name}.{os.getpid()}.{threading.get_ident()}.tmp"
        try:
            with open(tmp, "w", encoding="utf-8") as fh:
                json.dump(data, fh, indent=2, ensure_ascii=False)
                fh.write("\n")
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, target)
        except Exception:
            try:
                if tmp.exists():
                    tmp.unlink()
            except OSError:
                pass
            raise


def update_json_atomic(
    path: Path,
    mutator: Callable[[Dict[str, Any]], Any],
    default: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Ejecuta read-modify-write atómico bajo lock de archivo (evita Lost Updates entre hilos)."""
    target = Path(path)
    lock = _get_json_file_lock(target)
    with lock:
        cur = _read_json_safe(target, dict(default) if isinstance(default, dict) else {})
        if not isinstance(cur, dict):
            cur = dict(default) if isinstance(default, dict) else {}
        mutator(cur)
        write_json_atomic_durable(target, cur)
        return cur


def _write_json_atomic(path: Path, data: Any) -> None:
    write_json_atomic_durable(path, data)


def _read_json_safe(path: Path, default: Any = None) -> Any:
    target = Path(path)
    lock = _get_json_file_lock(target)
    with lock:
        if not target.exists():
            return default
        try:
            with open(target, "r", encoding="utf-8") as fh:
                return json.load(fh)
        except Exception:
            return default


def is_real_trade_close_deal(deal: Any) -> bool:
    """
    Retorna True únicamente si el deal de MT5 corresponde al cierre de una operación real (BUY/SELL),
    excluyendo movimientos de balance, depósitos, créditos o bonos (`type >= 2`).
    """
    deal_type = getattr(deal, "type", -1)
    deal_entry = getattr(deal, "entry", -1)
    symbol = str(getattr(deal, "symbol", "") or "").strip()
    return deal_type in (0, 1) and deal_entry in (1, 2) and bool(symbol)


def is_real_trade_entry_deal(deal: Any) -> bool:
    """Retorna True si el deal corresponde a la apertura de una posición real."""
    deal_type = getattr(deal, "type", -1)
    deal_entry = getattr(deal, "entry", -1)
    symbol = str(getattr(deal, "symbol", "") or "").strip()
    return deal_type in (0, 1) and deal_entry == 0 and bool(symbol)


def clean_symbol(sym: Any) -> str:
    """Normaliza un símbolo eliminando sufijos de broker (`micro`, `.0`, `.conv`, `.raw`, `.pro`, `.i`, etc.)."""
    s = str(sym or "").strip().upper()
    return _BROKER_SUFFIX_RE.sub("", s).strip()


def detect_prop_firm_tier(balance: float) -> float:
    """Detecta automáticamente el escalón nominal de cuenta de fondeo ($15K, $100K, $300K, etc.)."""
    bal = float(balance or 0.0)
    if bal < 2500.0:
        return 15000.0
    for tier in PROP_FIRM_TIERS:
        if (tier * 0.80) <= bal <= (tier * 1.18):
            return tier
    return round(bal, 2)


def get_account_badge(cfg: Optional[Dict[str, Any]] = None, balance: float = 0.0) -> str:
    """Devuelve identificador compacto de cuenta para reportes y menús (ej. FT-15K, FT-100K, DERIV)."""
    c = cfg or {}
    acc_mode = str(c.get("account_mode", "PROP_FIRM")).upper()
    slot = str(c.get("active_account_slot", "")).upper()
    if acc_mode != "PROP_FIRM" or slot == "DERIV":
        return "DERIV"
    ref = float(c.get("starting_balance_usd") or balance or 15000.0)
    tier = detect_prop_firm_tier(balance if balance > 0 else ref)
    if tier >= 1000.0:
        k_val = tier / 1000.0
        k_str = f"{int(k_val)}K" if abs(k_val - round(k_val)) < 0.05 else f"{k_val:.1f}K"
        return f"FT-{k_str}"
    return f"FT-${tier:.0f}"


class LearningEngine:
    """
    Motor de Autoaprendizaje Bayesiano + Diario Cuantitativo + Auto-Compounding Dinámico.
    """

    # Prior Bayesiano neutro y umbrales anti-overfitting (Modo Sombra hasta N>=100 trades reales)
    PRIOR_TRADES = 5.0
    PRIOR_WIN_RATE = 0.40
    PRIOR_AVG_R = 0.05
    SHADOW_MIN_TRADES = 100
    CELL_VETO_MIN_TRADES = 30

    def __init__(
        self,
        journal_path: Path = JOURNAL_PATH,
        stats_path: Path = LEARNING_STATS_PATH,
        telemetry_path: Path = TELEMETRY_PATH,
    ) -> None:
        self.journal_path = journal_path
        self.stats_path = stats_path
        self.telemetry_path = telemetry_path
        self._lock = threading.RLock()

    def record_execution_telemetry(self, fill_data: Dict[str, Any]) -> Dict[str, Any]:
        """Persiste telemetría real de slippage, spread y latencia al ejecutarse una orden en MT5."""
        with self._lock:
            doc = _read_json_safe(self.telemetry_path, {"fills": []})
            if not isinstance(doc, dict) or not isinstance(doc.get("fills"), list):
                doc = {"fills": []}

            entry = {
                "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
                "symbol": clean_symbol(fill_data.get("symbol", "")),
                "side": str(fill_data.get("side", "")).upper(),
                "order_type": str(fill_data.get("order_type", "MARKET")).upper(),
                "order_ticket": int(fill_data.get("order_ticket") or 0),
                "volume": float(fill_data.get("volume", 0.01)),
                "quoted_price": float(fill_data.get("quoted_price", 0.0)),
                "fill_price": float(fill_data.get("fill_price", 0.0)),
                "slippage_pips": round(float(fill_data.get("slippage_pips", 0.0)), 3),
                "slippage_cost_usd": round(float(fill_data.get("slippage_cost_usd", 0.0)), 4),
                "spread_points": int(fill_data.get("spread_points", 0)),
                "spread_pips": round(float(fill_data.get("spread_pips", 0.0)), 2),
                "latency_ms": round(float(fill_data.get("latency_ms", 0.0)), 1),
            }
            doc["fills"].append(entry)
            doc["fills"] = doc["fills"][-500:]
            _write_json_atomic(self.telemetry_path, doc)
            return entry

    def get_execution_telemetry_summary(self) -> Dict[str, Any]:
        """Resume la fricción real de ejecución MT5 para recalibrar TimeMachine y Walk-Forward."""
        doc = _read_json_safe(self.telemetry_path, {"fills": []})
        fills = doc.get("fills", []) if isinstance(doc, dict) else []
        n = len(fills)
        if n == 0:
            return {
                "total_fills": 0,
                "avg_slippage_pips": 0.0,
                "p95_slippage_pips": 0.0,
                "avg_spread_pips": 0.0,
                "avg_latency_ms": 0.0,
                "total_slippage_cost_usd": 0.0,
                "recommended_backtest_slippage_pips": 0.0,
                "by_symbol": {},
                "calibration_note": "Sin fills reales aún (usando spread en vivo de Deriv MT5; calibrará slippage desde el primer trade).",
            }

        slips = [float(f.get("slippage_pips", 0.0)) for f in fills]
        spreads = [float(f.get("spread_pips", 0.0)) for f in fills]
        lats = [float(f.get("latency_ms", 0.0)) for f in fills]
        costs = [float(f.get("slippage_cost_usd", 0.0)) for f in fills]
        sorted_slips = sorted(slips)
        p95_idx = min(n - 1, max(0, int(0.95 * (n - 1))))

        by_sym: Dict[str, Dict[str, Any]] = {}
        for f in fills:
            s = clean_symbol(f.get("symbol", ""))
            if not s:
                continue
            by_sym.setdefault(s, []).append(f)

        by_sym_summary: Dict[str, Dict[str, Any]] = {}
        for s, rows in by_sym.items():
            s_slips = [float(r.get("slippage_pips", 0.0)) for r in rows]
            s_sprs = [float(r.get("spread_pips", 0.0)) for r in rows]
            s_avg = sum(s_slips) / len(s_slips)
            by_sym_summary[s] = {
                "fills": len(rows),
                "avg_slippage_pips": round(s_avg, 3),
                "avg_spread_pips": round(sum(s_sprs) / len(s_sprs), 2),
                "recommended_slippage_pips": round(max(0.0, s_avg), 3) if len(rows) >= 3 else round(max(0.0, s_avg * (len(rows) / 3.0)), 3),
            }

        avg_slip = sum(slips) / n
        # Suavizado conservador con muestra pequeña antes de los 5 primeros fills reales
        calib_slip = max(0.0, avg_slip) if n >= 5 else max(0.0, avg_slip * (n / 5.0))
        return {
            "total_fills": n,
            "avg_slippage_pips": round(avg_slip, 3),
            "p95_slippage_pips": round(sorted_slips[p95_idx], 3),
            "avg_spread_pips": round(sum(spreads) / n, 2),
            "avg_latency_ms": round(sum(lats) / n, 1),
            "total_slippage_cost_usd": round(sum(costs), 2),
            "recommended_backtest_slippage_pips": round(calib_slip, 3),
            "by_symbol": by_sym_summary,
            "calibration_note": f"Calibrado sobre {n} fills reales MT5 (slippage medio={avg_slip:+.2f}p, spread medio={sum(spreads)/n:.2f}p, latencia={sum(lats)/n:.0f}ms).",
        }

    def _load_journal(self) -> Dict[str, Any]:
        data = _read_json_safe(
            self.journal_path,
            {
                "pending_contexts": [],
                "closed_trades": [],
                "high_water_mark_usd": 0.0,
                "last_sync_utc": None,
            },
        )
        if not isinstance(data, dict):
            return {
                "pending_contexts": [],
                "closed_trades": [],
                "high_water_mark_usd": 0.0,
                "last_sync_utc": None,
            }
        data.setdefault("pending_contexts", [])
        data.setdefault("closed_trades", [])
        data.setdefault("high_water_mark_usd", 0.0)
        return data

    def _save_journal(self, data: Dict[str, Any]) -> None:
        data["pending_contexts"] = data.get("pending_contexts", [])[-200:]
        data["closed_trades"] = data.get("closed_trades", [])[-1000:]
        _write_json_atomic(self.journal_path, data)

    def record_entry_context(
        self,
        symbol: str,
        side: str,
        order_ticket: int,
        deal_ticket: int = 0,
        order_type: str = "LIMIT",
        entry_price: float = 0.0,
        sl: float = 0.0,
        tp: float = 0.0,
        volume: float = 0.01,
        risk_usd: float = 1.0,
        setup: str = "orb",
        regime: str = "UNKNOWN",
        adx: float = 0.0,
        atr_ratio: float = 1.0,
        killzone: str = "UNKNOWN",
        timemachine_avg_r: float = 0.0,
        committee_confidence: float = 0.0,
        consensus_score: float = 0.0,
        sl_pips: float = 0.0,
        h4_state: str = "NEUTRAL_OR_MODERATE",
        h4_bias: str = "MIXED",
        h4_bb_pct_b: float = 0.5,
        h4_adx_14: float = 20.0,
        h1_range_pct: float = 50.0,
        rvol: float = 1.0,
        adr_consumed_pct: float = 0.0,
    ) -> None:
        """Registra la fotografía técnica exacta en el momento en que Agent08 envía una orden real."""
        with self._lock:
            journal = self._load_journal()
            now_utc = dt.datetime.now(dt.timezone.utc)
            now_ven = now_utc - dt.timedelta(hours=4)

            ctx = {
                "recorded_at_utc": now_utc.isoformat(),
                "recorded_at_venezuela": now_ven.strftime("%Y-%m-%d %H:%M:%S"),
                "hour_vnz": now_ven.hour,
                "symbol": clean_symbol(symbol),
                "raw_symbol": symbol,
                "side": side.upper(),
                "order_ticket": int(order_ticket or 0),
                "deal_ticket": int(deal_ticket or 0),
                "order_type": order_type.upper(),
                "entry_price": float(entry_price),
                "sl": float(sl),
                "tp": float(tp),
                "volume": float(volume),
                "risk_usd": max(0.25, float(risk_usd)),
                "setup": str(setup),
                "regime": str(regime),
                "adx": round(float(adx), 1),
                "atr_ratio": round(float(atr_ratio), 2),
                "killzone": str(killzone),
                "timemachine_avg_r": round(float(timemachine_avg_r), 3),
                "committee_confidence": round(float(committee_confidence), 1),
                "consensus_score": round(float(consensus_score), 1),
                "sl_pips": round(float(sl_pips), 1),
                "h4_state": str(h4_state or "NEUTRAL_OR_MODERATE"),
                "h4_bias": str(h4_bias or "MIXED"),
                "h4_bb_pct_b": round(float(h4_bb_pct_b), 3),
                "h4_adx_14": round(float(h4_adx_14), 1),
                "h1_range_pct": round(float(h1_range_pct), 1),
                "rvol": round(float(rvol), 2),
                "adr_consumed_pct": round(float(adr_consumed_pct), 1),
            }

            # Evitar duplicados por order_ticket
            existing = [
                c for c in journal["pending_contexts"]
                if int(c.get("order_ticket", 0)) != ctx["order_ticket"] or ctx["order_ticket"] == 0
            ]
            existing.append(ctx)
            journal["pending_contexts"] = existing
            self._save_journal(journal)

    def _match_context(self, pending: List[Dict[str, Any]], raw_sym: str, pos_id: int, open_order: int, open_time_ts: float) -> Optional[Dict[str, Any]]:
        sym_clean = clean_symbol(raw_sym)
        # 1. Coincidencia exacta por order_ticket / position_id
        for c in pending:
            ot = int(c.get("order_ticket", 0))
            if ot > 0 and (ot == open_order or ot == pos_id):
                return c
        # 2. Coincidencia aproximada por símbolo y ventana temporal cercana al registro (<= 3h)
        best: Optional[Dict[str, Any]] = None
        best_diff = 999999.0
        for c in pending:
            if clean_symbol(c.get("symbol", "")) != sym_clean:
                continue
            try:
                rec_dt = dt.datetime.fromisoformat(c["recorded_at_utc"])
                diff = abs(open_time_ts - rec_dt.timestamp())
                if diff <= 10800 and diff < best_diff:
                    best = c
                    best_diff = diff
            except Exception:
                continue
        return best

    def sync_from_mt5(self, engine: Optional[Any] = None, lookback_days: int = 30) -> Dict[str, Any]:
        """
        Sincroniza operaciones cerradas reales desde MT5 y recalcula métricas de autoaprendizaje.
        Totalmente seguro ante fallos de conexión (retorna caché si MT5 no responde).
        """
        with self._lock:
            return self._sync_from_mt5_locked(engine=engine, lookback_days=lookback_days)

    def _sync_from_mt5_locked(self, engine: Optional[Any] = None, lookback_days: int = 30) -> Dict[str, Any]:
        journal = self._load_journal()
        current_balance = 0.0
        srv_offset_h = 1
        srv_now_dt: Optional[dt.datetime] = None

        try:
            with MT5_GLOBAL_LOCK:
                if engine is not None:
                    acc = engine.get_account_summary()
                    if acc.get("connected"):
                        current_balance = float(acc.get("balance", 0.0))
                    if hasattr(engine, "get_server_time"):
                        srv_dt = engine.get_server_time()
                        srv_now_dt = srv_dt
                        utc_dt = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)
                        srv_offset_h = int(round((srv_dt - utc_dt).total_seconds() / 3600.0))
                elif mt5.initialize():
                    info = mt5.account_info()
                    if info:
                        current_balance = float(info.balance)
                    tick = None
                    for _sym_probe in ("EURUSD", "GBPUSD", "US100"):
                        tick = mt5.symbol_info_tick(_sym_probe)
                        if tick and getattr(tick, "time", 0) > 0:
                            break
                    if tick and getattr(tick, "time", 0) > 0:
                        srv_dt = dt.datetime.fromtimestamp(int(tick.time), tz=dt.timezone.utc).replace(tzinfo=None)
                        srv_now_dt = srv_dt
                        utc_dt = dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)
                        diff_h = int(round((srv_dt - utc_dt).total_seconds() / 3600.0))
                        if -12 <= diff_h <= 12:
                            srv_offset_h = diff_h

                if current_balance > 0:
                    hwm = float(journal.get("high_water_mark_usd", 0.0))
                    if current_balance > hwm:
                        journal["high_water_mark_usd"] = round(current_balance, 2)

                now_dt = (
                    srv_now_dt
                    if srv_now_dt is not None
                    else dt.datetime.now(dt.timezone.utc).replace(tzinfo=None)
                )
                since_dt = now_dt - dt.timedelta(days=lookback_days)
                deals = mt5.history_deals_get(since_dt, now_dt + dt.timedelta(days=1))
        except Exception:
            deals = None

        open_pids: set = set()
        try:
            with MT5_GLOBAL_LOCK:
                if engine is not None and hasattr(engine, "get_open_positions"):
                    open_pids = {int(p.get("ticket", 0)) for p in (engine.get_open_positions() or []) if int(p.get("ticket", 0)) > 0}
                else:
                    raw_open = mt5.positions_get()
                    if raw_open:
                        open_pids = {int(getattr(p, "ticket", 0) or 0) for p in raw_open if int(getattr(p, "ticket", 0) or 0) > 0}
        except Exception:
            open_pids = set()

        new_closed: List[Dict[str, Any]] = []
        if deals:
            by_pos: Dict[int, List[Any]] = {}
            seen_batch_deal_tickets: set[int] = set()
            for d in deals:
                pid = int(getattr(d, "position_id", 0) or 0)
                if pid <= 0:
                    continue
                if getattr(d, "type", -1) in (0, 1):
                    d_tkt = int(getattr(d, "ticket", 0) or 0)
                    if d_tkt > 0:
                        if d_tkt in seen_batch_deal_tickets:
                            continue
                        seen_batch_deal_tickets.add(d_tkt)
                    by_pos.setdefault(pid, []).append(d)

            known_pids: set[int] = {
                int(t.get("position_id", 0) or 0)
                for t in journal["closed_trades"]
                if int(t.get("position_id", 0) or 0) > 0
            }
            known_deal_tickets: set[int] = set()
            for t in journal["closed_trades"]:
                dtk = int(t.get("deal_ticket", 0) or 0)
                if dtk > 0:
                    known_deal_tickets.add(dtk)
                for ctk in (t.get("close_deal_tickets") or []):
                    ctk_i = int(ctk or 0)
                    if ctk_i > 0:
                        known_deal_tickets.add(ctk_i)

            for pid, p_deals in sorted(by_pos.items(), key=lambda kv: max(x.time for x in kv[1])):
                if pid in known_pids or pid in open_pids:
                    # NUNCA registrar como cerrado un ticket que ya existe o que aún tiene su runner abierto tras toma parcial
                    continue
                close_deals = [d for d in p_deals if is_real_trade_close_deal(d)]
                if not close_deals:
                    continue
                close_deal_tickets = sorted(
                    {
                        int(getattr(d, "ticket", 0) or 0)
                        for d in close_deals
                        if int(getattr(d, "ticket", 0) or 0) > 0
                    }
                )
                if close_deal_tickets and any(ctk in known_deal_tickets for ctk in close_deal_tickets):
                    # Deduplicación estricta por deal_ticket además de position_id
                    continue

                entry_deals = [d for d in p_deals if is_real_trade_entry_deal(d)]
                last_close = max(close_deals, key=lambda x: x.time)
                first_entry = min(entry_deals, key=lambda x: x.time) if entry_deals else last_close

                raw_sym = str(getattr(last_close, "symbol", "") or "")
                sym_clean = clean_symbol(raw_sym)
                gross_profit = sum(float(getattr(d, "profit", 0.0)) for d in p_deals)
                total_comm = sum(float(getattr(d, "commission", 0.0)) for d in p_deals)
                total_swap = sum(float(getattr(d, "swap", 0.0)) for d in p_deals)
                net_pnl = round(gross_profit + total_comm + total_swap, 2)

                total_close_vol = sum(float(getattr(d, "volume", 0.0) or 0.0) for d in close_deals)
                if total_close_vol > 0:
                    weighted_exit_price = sum(
                        float(getattr(d, "price", 0.0) or 0.0) * float(getattr(d, "volume", 0.0) or 0.0)
                        for d in close_deals
                    ) / total_close_vol
                else:
                    weighted_exit_price = float(getattr(last_close, "price", 0.0))
                total_vol_rec = round(total_close_vol if total_close_vol > 0 else float(getattr(last_close, "volume", 0.01)), 2)
                partial_exits_count = max(0, len(close_deals) - 1)

                entry_order_id = int(getattr(first_entry, "order", 0) or 0)
                open_ts = float(getattr(first_entry, "time", getattr(last_close, "time", 0)))
                close_ts = float(getattr(last_close, "time", 0))
                open_utc_ts = open_ts - (srv_offset_h * 3600.0)
                ctx = self._match_context(journal["pending_contexts"], raw_sym, pid, entry_order_id, open_utc_ts)

                default_risk = round(current_balance * 0.005, 2) if current_balance >= 2500.0 else (max(abs(net_pnl), 1.50) if net_pnl < 0 else 1.50)
                if ctx and float(ctx.get("risk_usd", 0.0) or 0.0) > 0:
                    est_risk = float(ctx["risk_usd"])
                elif net_pnl < -1.0:
                    est_risk = max(abs(net_pnl), default_risk * 0.5)
                else:
                    est_risk = default_risk
                realized_r = round(net_pnl / max(0.25, est_risk), 3)

                reason_code = getattr(last_close, "reason", 0)
                comment = str(getattr(last_close, "comment", "") or "").lower()
                if partial_exits_count >= 1:
                    last_profit = float(getattr(last_close, "profit", 0.0) or 0.0)
                    if reason_code == mt5.DEAL_REASON_TP or "tp" in comment:
                        close_reason = "SCALED_TP"
                    elif reason_code == mt5.DEAL_REASON_SL or "sl" in comment:
                        close_reason = "SCALED_TRAIL" if last_profit > max(1.0, est_risk * 0.20) else ("SCALED_BE" if net_pnl >= 0 else "SL")
                    elif "flat" in comment:
                        close_reason = "SCALED_FLAT_BY"
                    else:
                        close_reason = "SCALED_OTHER"
                elif reason_code == mt5.DEAL_REASON_TP or "tp" in comment:
                    close_reason = "TP"
                elif reason_code == mt5.DEAL_REASON_SL or "sl" in comment:
                    close_reason = "BE_TRAILING" if net_pnl >= 0 else "SL"
                elif "flat" in comment:
                    close_reason = "FLAT_BY"
                else:
                    close_reason = "MANUAL_OR_OTHER"

                close_ven = (
                    dt.datetime.fromtimestamp(close_ts, tz=dt.timezone.utc).replace(tzinfo=None)
                    - dt.timedelta(hours=srv_offset_h + 4)
                )

                trade_rec = {
                    "position_id": pid,
                    "deal_ticket": int(getattr(last_close, "ticket", 0) or 0),
                    "close_deal_tickets": close_deal_tickets,
                    "symbol": sym_clean,
                    "raw_symbol": raw_sym,
                    "side": ("BUY" if getattr(first_entry, "type", 0) == 0 else "SELL") if not ctx else ctx.get("side", "BUY"),
                    "volume": total_vol_rec,
                    "partial_exits_count": partial_exits_count,
                    "entry_price": float(getattr(first_entry, "price", 0.0)),
                    "exit_price": round(weighted_exit_price, 6),
                    "open_time_ts": open_ts,
                    "close_time_ts": close_ts,
                    "closed_at_venezuela": close_ven.strftime("%Y-%m-%d %H:%M:%S"),
                    "hour_vnz": ctx.get("hour_vnz", close_ven.hour) if ctx else close_ven.hour,
                    "gross_profit": round(gross_profit, 2),
                    "commission": round(total_comm, 2),
                    "swap": round(total_swap, 2),
                    "net_pnl": net_pnl,
                    "risk_usd": round(est_risk, 2),
                    "realized_r": realized_r,
                    "is_win": net_pnl > 0,
                    "close_reason": close_reason,
                    "setup": ctx.get("setup", "external_or_manual") if ctx else "external_or_manual",
                    "regime": ctx.get("regime", "UNKNOWN") if ctx else "UNKNOWN",
                    "killzone": ctx.get("killzone", "UNKNOWN") if ctx else "UNKNOWN",
                    "order_type": ctx.get("order_type", "UNKNOWN") if ctx else "UNKNOWN",
                    "timemachine_avg_r": ctx.get("timemachine_avg_r", 0.0) if ctx else 0.0,
                    "committee_confidence": ctx.get("committee_confidence", 0.0) if ctx else 0.0,
                    "h4_state": ctx.get("h4_state", "UNKNOWN") if ctx else "UNKNOWN",
                    "h4_bias": ctx.get("h4_bias", "UNKNOWN") if ctx else "UNKNOWN",
                    "h4_bb_pct_b": ctx.get("h4_bb_pct_b", 0.5) if ctx else 0.5,
                    "h4_adx_14": ctx.get("h4_adx_14", 20.0) if ctx else 20.0,
                    "h1_range_pct": ctx.get("h1_range_pct", 50.0) if ctx else 50.0,
                    "rvol": ctx.get("rvol", 1.0) if ctx else 1.0,
                    "adr_consumed_pct": ctx.get("adr_consumed_pct", 0.0) if ctx else 0.0,
                }
                new_closed.append(trade_rec)
                known_pids.add(pid)
                known_deal_tickets.update(close_deal_tickets)
                if ctx and ctx in journal["pending_contexts"]:
                    journal["pending_contexts"].remove(ctx)

            if new_closed:
                journal["closed_trades"].extend(new_closed)

        journal["last_sync_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
        self._save_journal(journal)

        stats = self._recompute_stats(journal, current_balance=current_balance)
        stats["new_trades_synced"] = len(new_closed)
        _write_json_atomic(self.stats_path, stats)
        return stats

    def _aggregate_bucket(self, trades: List[Dict[str, Any]]) -> Dict[str, Any]:
        n = len(trades)
        if n == 0:
            return {
                "trades": 0,
                "wins": 0,
                "losses": 0,
                "win_rate_pct": round(self.PRIOR_WIN_RATE * 100.0, 1),
                "avg_r": round(self.PRIOR_AVG_R, 3),
                "bayes_win_rate_pct": round(self.PRIOR_WIN_RATE * 100.0, 1),
                "bayes_avg_r": round(self.PRIOR_AVG_R, 3),
                "net_pnl_usd": 0.0,
                "score_adjustment": 0.0,
                "risk_multiplier": 1.0,
            }

        wins = sum(1 for t in trades if t.get("is_win") or float(t.get("net_pnl", 0.0)) > 0)
        losses = sum(1 for t in trades if float(t.get("net_pnl", 0.0)) < 0)
        total_r = sum(float(t.get("realized_r", 0.0)) for t in trades)
        total_pnl = sum(float(t.get("net_pnl", 0.0)) for t in trades)

        raw_wr = wins / n
        raw_avg_r = total_r / n

        # Suavizado Bayesiano con prior conservador
        bayes_wr = (wins + self.PRIOR_TRADES * self.PRIOR_WIN_RATE) / (n + self.PRIOR_TRADES)
        bayes_avg_r = (total_r + self.PRIOR_TRADES * self.PRIOR_AVG_R) / (n + self.PRIOR_TRADES)

        # Ajustes adaptativos solo cuando hay suficiente evidencia (n >= 5)
        score_adj = 0.0
        risk_mult = 1.0
        if n >= 5:
            score_adj = max(-20.0, min(14.0, (bayes_avg_r - 0.05) * 28.0))
            if bayes_avg_r >= 0.25 and bayes_wr >= 0.42:
                risk_mult = 1.25
            elif bayes_avg_r <= -0.25:
                risk_mult = 0.55
            elif bayes_avg_r < 0.0:
                risk_mult = 0.75

        return {
            "trades": n,
            "wins": wins,
            "losses": losses,
            "win_rate_pct": round(raw_wr * 100.0, 1),
            "avg_r": round(raw_avg_r, 3),
            "bayes_win_rate_pct": round(bayes_wr * 100.0, 1),
            "bayes_avg_r": round(bayes_avg_r, 3),
            "net_pnl_usd": round(total_pnl, 2),
            "score_adjustment": round(score_adj, 1),
            "risk_multiplier": round(risk_mult, 2),
        }

    def _recompute_stats(self, journal: Dict[str, Any], current_balance: float = 0.0) -> Dict[str, Any]:
        raw_trades: List[Dict[str, Any]] = journal.get("closed_trades", [])
        # En cuentas Prop Firm (>= $2,500) excluir trades heredados de cuentas Deriv micro para no contaminar la estadística real
        hwm_ref = float(journal.get("high_water_mark_usd", 0.0) or 0.0)
        is_prop_scale = max(float(current_balance or 0.0), hwm_ref) >= 2500.0
        trades = (
            [t for t in raw_trades if not str(t.get("raw_symbol", "")).lower().endswith("micro")]
            if is_prop_scale
            else list(raw_trades)
        )
        by_symbol: Dict[str, List[Dict[str, Any]]] = {}
        by_setup: Dict[str, List[Dict[str, Any]]] = {}
        by_regime: Dict[str, List[Dict[str, Any]]] = {}
        by_killzone: Dict[str, List[Dict[str, Any]]] = {}
        by_h4_state: Dict[str, List[Dict[str, Any]]] = {}

        for t in trades:
            by_symbol.setdefault(clean_symbol(t.get("symbol", "UNKNOWN")), []).append(t)
            by_setup.setdefault(str(t.get("setup", "UNKNOWN")), []).append(t)
            by_regime.setdefault(str(t.get("regime", "UNKNOWN")), []).append(t)
            by_killzone.setdefault(str(t.get("killzone", "UNKNOWN")), []).append(t)
            h4_st = str(t.get("h4_state", "UNKNOWN") or "UNKNOWN")
            if h4_st != "UNKNOWN":
                by_h4_state.setdefault(h4_st, []).append(t)

        # Calcular racha actual ignorando cierres neutros / micro-cierres BE (< 0.15R)
        streak = 0
        for t in reversed(trades):
            pnl = float(t.get("net_pnl", 0.0))
            real_r = float(t.get("realized_r", 0.0) or 0.0)
            c_reason = str(t.get("close_reason", "") or "").upper()
            if pnl == 0 or c_reason == "BE_TRAILING" or (abs(real_r) < 0.15 and pnl >= -1.0):
                continue
            if streak == 0:
                streak = 1 if pnl > 0 else -1
            elif (streak > 0 and pnl > 0) or (streak < 0 and pnl < 0):
                streak += (1 if pnl > 0 else -1)
            else:
                break

        hwm = float(journal.get("high_water_mark_usd", 0.0))
        if current_balance > hwm:
            hwm = current_balance
        dd_from_hwm_pct = round(max(0.0, ((hwm - current_balance) / hwm) * 100.0), 2) if (hwm > 0 and current_balance > 0) else 0.0

        recent_10 = trades[-10:]
        overall = self._aggregate_bucket(trades)

        return {
            "updated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
            "current_balance_usd": round(current_balance, 2),
            "high_water_mark_usd": round(hwm, 2),
            "drawdown_from_peak_pct": dd_from_hwm_pct,
            "current_streak": streak,
            "overall": overall,
            "recent_10": self._aggregate_bucket(recent_10),
            "by_symbol": {k: self._aggregate_bucket(v) for k, v in by_symbol.items()},
            "by_setup": {k: self._aggregate_bucket(v) for k, v in by_setup.items()},
            "by_regime": {k: self._aggregate_bucket(v) for k, v in by_regime.items()},
            "by_killzone": {k: self._aggregate_bucket(v) for k, v in by_killzone.items()},
            "by_h4_state": {k: self._aggregate_bucket(v) for k, v in by_h4_state.items()},
            "pending_open_contexts": len(journal.get("pending_contexts", [])),
        }

    def get_stats(self) -> Dict[str, Any]:
        stats = _read_json_safe(self.stats_path, None)
        if not isinstance(stats, dict):
            return self._recompute_stats(self._load_journal())
        return stats

    def evaluate_candidate(
        self,
        symbol: str,
        setup: str = "",
        regime: str = "",
        killzone: str = "",
        enable_learning: bool = True,
    ) -> Dict[str, Any]:
        """
        Evalúa la ventaja aprendida histórica para un candidato (symbol + setup + regime).
        Retorna score_adjustment (-20 a +14), risk_multiplier (0.5 a 1.3), should_block y razón.
        """
        stats = self.get_stats()
        n_overall = int(stats.get("overall", {}).get("trades", 0))
        if not enable_learning or n_overall < self.SHADOW_MIN_TRADES:
            return {
                "active": enable_learning,
                "mature": False,
                "shadow_mode": True,
                "score_adjustment": 0.0,
                "risk_multiplier": 1.0,
                "should_block": False,
                "block_reason": "",
                "note": f"Modo Sombra Anti-Overfitting ({n_overall}/{self.SHADOW_MIN_TRADES} trades cerrados para habilitar pesos adaptativos)",
            }

        sym_clean = clean_symbol(symbol)
        sym_b = stats.get("by_symbol", {}).get(sym_clean, {})
        setup_b = stats.get("by_setup", {}).get(setup, {})
        regime_b = stats.get("by_regime", {}).get(regime, {})

        adjs: List[float] = []
        mults: List[float] = []
        for b in (sym_b, setup_b, regime_b):
            if b and int(b.get("trades", 0)) >= 20:
                adjs.append(float(b.get("score_adjustment", 0.0)))
                mults.append(float(b.get("risk_multiplier", 1.0)))

        score_adj = round(sum(adjs) / len(adjs), 1) if adjs else 0.0
        risk_mult = round(sum(mults) / len(mults), 2) if mults else 1.0

        # Protección ante racha negativa reciente (>= 3 pérdidas seguidas -> reducir riesgo 30%)
        streak = int(stats.get("current_streak", 0))
        if streak <= -3:
            risk_mult = round(min(risk_mult, 0.70), 2)

        # Bloqueo estadístico solo si una celda alcanza N >= CELL_VETO_MIN_TRADES (30)
        # y cota superior aproximada del IC 90% de E[R] < 0.0R (para SD≈1.25R en N=30, E[R] + 1.645*SD/sqrt(N) < 0 => E[R] < -0.375R)
        should_block = False
        block_reason = ""
        min_cell = self.CELL_VETO_MIN_TRADES
        if int(sym_b.get("trades", 0)) >= min_cell and float(sym_b.get("bayes_avg_r", 0.0)) < -0.38:
            should_block = True
            block_reason = (
                f"learning_guard: {sym_clean} acumula {sym_b['trades']} trades con IC90% superior < 0R "
                f"({sym_b['bayes_avg_r']:+.2f}R). Pausado por evidencia estadística."
            )
        elif int(setup_b.get("trades", 0)) >= min_cell and float(setup_b.get("bayes_avg_r", 0.0)) < -0.38:
            should_block = True
            block_reason = (
                f"learning_guard: Setup {setup} acumula {setup_b['trades']} trades con IC90% superior < 0R "
                f"({setup_b['bayes_avg_r']:+.2f}R). Pausado por evidencia estadística."
            )
        elif int(regime_b.get("trades", 0)) >= min_cell and float(regime_b.get("bayes_avg_r", 0.0)) < -0.38:
            should_block = True
            block_reason = (
                f"learning_guard: Régimen {regime} acumula {regime_b['trades']} trades con IC90% superior < 0R "
                f"({regime_b['bayes_avg_r']:+.2f}R)."
            )

        return {
            "active": True,
            "mature": True,
            "score_adjustment": score_adj,
            "risk_multiplier": max(0.50, min(1.30, risk_mult)),
            "should_block": should_block,
            "block_reason": block_reason,
            "note": f"Autoaprendizaje activo ({stats['overall']['trades']} trades | WR={stats['overall']['win_rate_pct']}% | Racha={streak:+d})",
        }

    @staticmethod
    def compute_prop_firm_streak_risk_ladder(
        trades: List[Dict[str, Any]],
        balance: float = 15000.0,
        starting_balance: float = 15000.0,
        cfg: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Riesgo Fijo Inmutable Prop Firm (`0.50%` SIEMPRE sobre capital vivo `min(balance, equity)`):
        - Por requerimiento explícito operativo, el riesgo se mantiene en `0.50%` fijo incluso
          durante rachas perdedoras (nunca reduce a 0.25% ni escala a 1.00%).
        - La protección de cuenta se garantiza con los candados duros de Agente 07:
          DLL diario `-2.00%`, máx. `3 SL/día`, suelo estático `-8.0%` y bloqueo de correlación USD.
        """
        tier_pct = PROP_FIRM_RISK_PCT_LOCK  # 0.50% fijo siempre
        win_count = 0
        loss_count = 0
        decisive_count = 0

        for t in trades:
            if str(t.get("raw_symbol", "")).lower().endswith("micro"):
                continue
            net_pnl = float(t.get("net_pnl", 0.0) or 0.0)
            realized_r = float(t.get("realized_r", 0.0) or 0.0)
            close_reason = str(t.get("close_reason", "") or "").upper()
            if net_pnl == 0.0:
                continue
            if close_reason in ("BE_TRAILING",) or (abs(realized_r) < 0.15 and net_pnl >= -1.0):
                continue

            decisive_count += 1
            if net_pnl > 0.0:
                win_count += 1
                loss_count = 0
            else:
                loss_count += 1
                win_count = 0

        tier_name = "FIJO 0.50%"
        next_note = (
            f"Riesgo fijo 0.50% constante activo (sin recorte en rachas; racha actual: "
            f"{'+' + str(win_count) + 'W' if win_count > 0 else '-' + str(loss_count) + 'L'})"
        )

        return {
            "effective_pct": round(tier_pct, 2),
            "tier_name": tier_name,
            "win_streak_in_tier": win_count,
            "loss_streak_in_tier": loss_count,
            "decisive_trades": decisive_count,
            "next_upgrade_note": next_note,
        }

    def compute_dynamic_risk_plan(
        self,
        balance: float,
        equity: float,
        cfg: Dict[str, Any],
        symbol: str = "",
        setup: str = "",
        regime: str = "",
    ) -> Dict[str, Any]:
        """
        Calcula el presupuesto en USD para el próximo trade sobre Capital Vivo (`min(balance, equity)`):
        - Modo PROP_FIRM: Riesgo FIJO inmutable 0.50% sobre capital vivo real (incluso en racha perdedora).
        - Modo PERSONAL: Auto-Compounding (%) o Monto Fijo ($) sobre capital vivo.
        """
        bal = max(1.0, float(balance or cfg.get("starting_balance_usd", 15000.0)))
        eq = max(1.0, float(equity or bal))
        live_capital = max(1.0, min(bal, eq))
        account_mode = str(cfg.get("account_mode", "PROP_FIRM")).upper()

        journal = self._load_journal()
        stats = self.get_stats()
        hwm = max(bal, float(stats.get("high_water_mark_usd", bal)))
        dd_pct = max(0.0, ((hwm - eq) / hwm) * 100.0) if hwm > 0 else 0.0

        learn_eval = self.evaluate_candidate(
            symbol=symbol,
            setup=setup,
            regime=regime,
            enable_learning=bool(cfg.get("enable_learning", True)),
        )

        if account_mode == "PROP_FIRM":
            starting_bal = float(cfg.get("starting_balance_usd") or detect_prop_firm_tier(bal) or bal)
            trades_src = (
                list(cfg.get("_synthetic_trades", []))
                if bool(cfg.get("_is_synthetic_test", False))
                else list(journal.get("closed_trades", []))
            )
            ladder = self.compute_prop_firm_streak_risk_ladder(
                trades=trades_src,
                balance=bal,
                starting_balance=starting_bal,
                cfg=cfg,
            )
            effective_pct = PROP_FIRM_RISK_PCT_LOCK
            base_usd = round(live_capital * (effective_pct / 100.0), 2)
            phase_num = int(cfg.get("prop_firm_phase", 1) or 1)
            target_pct = 8 if phase_num == 1 else 5
            badge = get_account_badge(cfg, bal)
            phase_label = f"[{badge}] Fase {phase_num} (+{target_pct}%)"
            mode_label = (
                f"Fondeo {effective_pct:.2f}% [FIJO] "
                f"Capital Vivo (${live_capital:,.2f} = ${base_usd:,.2f})"
            )
            return {
                "use_fixed_usd_risk": False,
                "mode_label": mode_label,
                "capital_phase": phase_label,
                "live_capital_usd": round(live_capital, 2),
                "base_risk_usd": base_usd,
                "effective_pct": effective_pct,
                "streak_ladder": ladder,
                "high_water_mark_usd": round(hwm, 2),
                "drawdown_from_peak_pct": round(dd_pct, 2),
                "dd_throttle": 1.0,
                "learning_multiplier": 1.0,
                "learning_score_adj": float(learn_eval.get("score_adjustment", 0.0)),
                "learning_note": f"{ladder['next_upgrade_note']} | {learn_eval.get('note', '')}",
                "recommended_risk_usd": max(0.25, base_usd),
            }

        use_fixed = bool(cfg.get("use_fixed_usd_risk", False))
        risk_pct = float(cfg.get("risk_per_trade_pct", 2.0))
        fixed_usd = float(cfg.get("risk_per_trade_usd", 1.0))

        if live_capital < 150.0:
            phase_label = "DERIV PERSONAL ($50–$150)"
            effective_pct = risk_pct
        elif live_capital < 10000.0:
            phase_label = "CRECIMIENTO PERSONAL ($150–$10K)"
            effective_pct = risk_pct
        elif live_capital < 100000.0:
            phase_label = "ESCALA PRO ($10K–$100K)"
            effective_pct = min(risk_pct, 2.0)
        else:
            phase_label = "INSTITUCIONAL ($100K+)"
            effective_pct = min(risk_pct, 1.25)

        dd_throttle = 1.0
        if dd_pct >= 15.0:
            dd_throttle = 0.50
        elif dd_pct >= 8.0:
            dd_throttle = 0.70

        if use_fixed:
            base_usd = fixed_usd
            mode_label = f"Fijo (${fixed_usd:.2f}/trade)"
        else:
            base_usd = max(0.50, round(live_capital * (effective_pct / 100.0), 2))
            mode_label = f"Auto {effective_pct:.2f}% Capital Vivo (${live_capital:,.2f} = ${base_usd:.2f})"

        learn_mult = float(learn_eval.get("risk_multiplier", 1.0)) if not use_fixed else 1.0
        final_risk_usd = round(max(0.50, base_usd * dd_throttle * learn_mult), 2)
        return {
            "use_fixed_usd_risk": use_fixed,
            "mode_label": mode_label,
            "capital_phase": phase_label,
            "live_capital_usd": round(live_capital, 2),
            "base_risk_usd": round(base_usd, 2),
            "effective_pct": round(effective_pct, 2),
            "high_water_mark_usd": round(hwm, 2),
            "drawdown_from_peak_pct": round(dd_pct, 2),
            "dd_throttle": dd_throttle,
            "learning_multiplier": learn_mult,
            "learning_score_adj": float(learn_eval.get("score_adjustment", 0.0)),
            "learning_note": learn_eval.get("note", ""),
            "recommended_risk_usd": final_risk_usd,
        }


_global_learning_engine: Optional[LearningEngine] = None


def get_learning_engine() -> LearningEngine:
    global _global_learning_engine
    if _global_learning_engine is None:
        _global_learning_engine = LearningEngine()
    return _global_learning_engine
