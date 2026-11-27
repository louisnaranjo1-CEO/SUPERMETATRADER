"""
Módulo de Automatización Centinela y Modo Autónomo (`sentinel_automation.py` · v3.0-Quant-Scaled)
Incluye:
1. 🚀 MODO AUTÓNOMO 11 AGENTES + MÁQUINA DEL TIEMPO 10,000x (0 ms LATENCIA LLM PRE-TRADE):
   - Soporta cuentas Prop Firm For Traders ($15K -> $100K -> $300K) con candados duros
     (0.50% FIJO incluso en racha perdedora, máx 6 trades/día, DLL -2.0% / 3 SLs, suelo -8%).
   - SL/TP matemático diferenciado por caso (5 casos) + Salidas Escalonadas (50% TP1 + BE puro + Runner TP2).
   - La IA (LLM) ejecuta ÚNICAMENTE auditoría crítica post-ejecución en segundo plano (0 ms sobre MT5).
2. 🤖 MODO CENTINELA POR HORARIOS KILLZONE / DUAL DST DE VENEZUELA (UTC-4):
   - Ventana de entrada vs. duración libre del trade: las ventanas solo limitan nuevas aperturas;
     las posiciones ganadoras continúan corriendo hasta TP1/TP2 bajo salidas escalonadas y trailing estructural.
"""

from __future__ import annotations

import html
import time
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

from rich import box
from rich.console import Console
from rich.panel import Panel

from learning_engine import (
    PROP_FIRM_RISK_PCT_LOCK,
    get_account_badge,
    get_learning_engine,
)
from llm_manager import get_llm_manager
from mt5_execution_engine import MT5ExecutionEngine, get_shared_mt5_engine
from prop_firm_eleven_agents import (
    ElevenAgentsSuite,
    load_guide_config,
    save_guide_config,
    update_guide_config,
)
from strategy_spec import STRATEGY_VERSION
from telegram_notifier import (
    alert_manager,
    get_telegram_listener,
    send_telegram_message_async,
)

# ── UPGRADE TRADER MAESTRO SUPREMO ──────────────────────────────────────────
# Importación diferida para no romper el sistema si el módulo aún no existe
try:
    from economic_calendar import (
        get_dst_session_profile,
        get_economic_calendar,
        get_nyse_cash_open_window_utc,
        is_us_index_symbol,
    )
    _MASTER_MODULES_AVAILABLE = True
except ImportError:
    get_dst_session_profile = None
    get_nyse_cash_open_window_utc = None
    is_us_index_symbol = None
    _MASTER_MODULES_AVAILABLE = False
# ─────────────────────────────────────────────────────────────────────────────

# Definición de Killzones óptimas en Hora de Venezuela (UTC-4) alineadas a Majors Forex
KILLZONES_VENEZUELA_UTC4 = [
    (3, 0, 6, 30, "London Open Killzone (Bancos Europeos)", ["EURUSD", "GBPUSD", "USDCAD"]),
    (8, 0, 11, 30, "NY-London Overlap Killzone (Máxima Liquidez Mundial)", ["EURUSD", "GBPUSD", "USDCAD", "USDJPY"]),
    (13, 30, 16, 0, "NY Afternoon Institutional (Cierre Institucional)", ["EURUSD", "GBPUSD", "USDCAD", "USDJPY"]),
    (20, 0, 23, 30, "Tokyo Flow Killzone (Sesión Asiática)", ["USDJPY", "EURUSD", "GBPUSD"]),
]


class SentinelAutomator:
    """Motor autónomo 1-Clic (11 Agentes Guía 2K/Mes) y Centinela por Killzones para MetaTrader 5."""

    def __init__(
        self,
        engine: Optional[MT5ExecutionEngine] = None,
        auto_execute_orders: bool = True,
        scan_interval_seconds: int = 60,
        idle_check_interval_seconds: int = 30,
        max_open_positions: int = 3,
        min_confidence_to_trade: float = 72.0,
    ) -> None:
        self.engine = engine or get_shared_mt5_engine(auto_connect=True)
        self.llm = get_llm_manager()
        self.eleven_suite = ElevenAgentsSuite(engine=self.engine, llm=self.llm)

        # Iniciar listener interactivo de Telegram en segundo plano (para responder a 'status', 'help', etc.)
        get_telegram_listener(self.engine).start()

        self.auto_execute_orders = auto_execute_orders
        self.scan_interval_seconds = scan_interval_seconds
        self.idle_check_interval_seconds = idle_check_interval_seconds
        self.max_open_positions = max_open_positions
        self.min_confidence_to_trade = min_confidence_to_trade

        self.running: bool = False
        self._stop_requested: bool = False
        self.last_scan_time: Optional[datetime] = None
        self.history_actions: List[Dict[str, Any]] = []
        self._last_notified_kz_name: Optional[str] = None
        self._last_notified_was_in_kz: Optional[bool] = None
        self._last_bot_paused_state: Optional[bool] = None
        self._last_paused_heartbeat_time: float = 0.0
        self._active_macro_block_ids: set = set()
        self._last_macro_events: List[Dict[str, Any]] = []
        self._target_lock_notified: bool = False

    def _check_background_threads_watchdog(self, console: Optional[Console] = None) -> Dict[str, bool]:
        """
        Watchdog (H3): verifica en cada ciclo que `NeonSLWatcher` y `TelegramCommandListener`
        sigan vivos (`.is_alive()`). Si alguno murió inesperadamente, lo relanza y alerta por Telegram.
        """
        restarted = {"sl_watcher": False, "telegram_listener": False}
        try:
            from neon_quant_auditor import get_trade_close_sl_watcher, start_trade_close_sl_watcher
            w = get_trade_close_sl_watcher()
            if w is None or not w.is_alive():
                start_trade_close_sl_watcher(self.engine)
                restarted["sl_watcher"] = True
                if console is not None:
                    console.print("[bold yellow]🔁 [Watchdog] NeonSLWatcher caído — reiniciado automáticamente.[/]")
                send_telegram_message_async(
                    "⚠️ <b>WATCHDOG INFRAESTRUCTURA</b>\n"
                    "Se detectó la caída del hilo <code>NeonSLWatcher</code> y fue relanzado automáticamente."
                )
        except Exception as exc:
            if console is not None:
                console.print(f"[dim yellow][Watchdog] Aviso NeonSLWatcher: {exc}[/]")

        try:
            listener = get_telegram_listener(self.engine)
            if getattr(listener, "_owns_listener_role", False) and not listener.is_alive():
                ok_re = listener.start()
                if ok_re:
                    restarted["telegram_listener"] = True
                    if console is not None:
                        console.print("[bold yellow]🔁 [Watchdog] TelegramCommandListener caído — reiniciado automáticamente.[/]")
                    send_telegram_message_async(
                        "⚠️ <b>WATCHDOG INFRAESTRUCTURA</b>\n"
                        "Se detectó la caída del hilo <code>TelegramPoller</code> y fue relanzado automáticamente."
                    )
        except Exception as exc:
            if console is not None:
                console.print(f"[dim yellow][Watchdog] Aviso TelegramListener: {exc}[/]")
        return restarted

    @staticmethod
    def get_venezuela_time() -> datetime:
        """Devuelve la fecha y hora actual en zona horaria de Venezuela (UTC-4)."""
        now_utc = datetime.now(timezone.utc)
        return now_utc - timedelta(hours=4)

    @classmethod
    def get_current_killzone_status(cls, session_open_only: bool = True) -> Dict[str, Any]:
        """Evalúa ventana DST óptima (Post-Apertura), horario lateral VWAP MR, rollover o fin de semana."""
        now_ven = cls.get_venezuela_time()
        now_utc = datetime.now(timezone.utc)
        weekday = now_ven.weekday()  # 0=Lunes, 4=Viernes, 5=Sábado, 6=Domingo
        hour = now_ven.hour
        minute = now_ven.minute
        time_decimal = hour + minute / 60.0

        dst_prof = (
            get_dst_session_profile(now_utc)
            if (_MASTER_MODULES_AVAILABLE and get_dst_session_profile is not None)
            else None
        )
        season_lbl = str(dst_prof["season_label"]) if dst_prof else "UTC-4"
        is_rollover = bool(dst_prof["is_rollover_utc"]) if dst_prof else (now_utc.hour in (21, 22, 23))
        in_pre_open = bool(dst_prof.get("in_pre_open_block", False)) if dst_prof else (now_utc.hour in (0, 6, 12, 20))
        is_us_dst = int(dst_prof.get("ny_offset_h", -5)) == -4 if dst_prof else False
        market_boundary_vnz = 17.0 if is_us_dst else 18.0
        reopen_lbl = "5:00 PM" if is_us_dst else "6:00 PM"

        # Fin de semana sincronizado con DST real de NY (17:00 VNZ en EDT / 18:00 VNZ en EST)
        if (
            weekday == 5
            or (weekday == 4 and time_decimal >= market_boundary_vnz)
            or (weekday == 6 and time_decimal < market_boundary_vnz)
        ):
            return {
                "in_killzone": False,
                "is_weekend": True,
                "is_rollover_utc": False,
                "in_pre_open_block": False,
                "season_label": season_lbl,
                "name": "Fin de Semana / Mercados Cerrados",
                "message": f"Los mercados reanudan cotizaciones el Domingo a las {reopen_lbl} (Hora de Venezuela · {season_lbl}).",
                "priority_symbols": [],
                "venezuela_time": now_ven.strftime("%I:%M:%S %p"),
            }

        windows = (
            dst_prof["windows_vnz"]
            if (session_open_only and dst_prof)
            else (
                [
                    (3, 0, 5, 0, "London Post-Apertura (Backtest PF 1.27)", ["EURUSD", "GBPUSD", "USDCAD"]),
                    (9, 0, 11, 0, "NY Post-Apertura (Backtest PF 1.27)", ["EURUSD", "GBPUSD", "USDCAD", "USDJPY"]),
                    (21, 0, 23, 0, "Tokio Post-Apertura (Solo USDJPY ORB)", ["USDJPY"]),
                ]
                if session_open_only
                else KILLZONES_VENEZUELA_UTC4
            )
        )

        for h_ini, m_ini, h_fin, m_fin, name, syms in windows:
            start_dec = h_ini + m_ini / 60.0
            end_dec = h_fin + m_fin / 60.0
            if start_dec <= time_decimal < end_dec:
                mins_remaining = int(round((end_dec - time_decimal) * 60.0))
                return {
                    "in_killzone": True,
                    "is_weekend": False,
                    "is_rollover_utc": is_rollover,
                    "in_pre_open_block": False,
                    "season_label": season_lbl,
                    "name": name,
                    "message": f"🔥 Ventana Activa: {name} (Motor ORB DST Activo)",
                    "priority_symbols": syms,
                    "venezuela_time": now_ven.strftime("%I:%M:%S %p"),
                    "minutes_remaining": mins_remaining,
                    "end_time_str": f"{h_fin:02d}:{m_fin:02d}",
                }

        idle_name = (
            f"Rollover Bancario 21-23 UTC ({season_lbl})"
            if (session_open_only and is_rollover)
            else (
                f"Pre-Apertura 1h Bloqueada ({season_lbl} · Esperando impulso ORB)"
                if (session_open_only and in_pre_open)
                else (
                    f"Sesión Lateral/Continua DST ({season_lbl} · Motor VWAP MR ADX<20)"
                    if session_open_only
                    else "Sesión Continua MT5 (Entre Killzones)"
                )
            )
        )
        return {
            "in_killzone": False,
            "is_weekend": False,
            "is_rollover_utc": is_rollover,
            "in_pre_open_block": in_pre_open,
            "season_label": season_lbl,
            "name": idle_name,
            "message": "Vigilando motor dual (ORB DST en aperturas + VWAP Range MR en lateralidad ADX<20).",
            "priority_symbols": [],
            "venezuela_time": now_ven.strftime("%I:%M:%S %p"),
            "minutes_remaining": 0,
            "end_time_str": "",
        }

    @staticmethod
    def collect_active_macro_currencies(
        watchlist: List[str],
        open_positions: Optional[List[Dict[str, Any]]] = None,
        pending_orders: Optional[List[Dict[str, Any]]] = None,
    ) -> set:
        """
        Deriva todas las divisas macro relevantes a partir de la watchlist activa,
        las posiciones abiertas y las órdenes pendientes (incluye USD, EUR, GBP, JPY, CAD, etc.).
        """
        currs = {"USD"}
        symbols: List[str] = list(watchlist or [])
        for item in (open_positions or []):
            if item.get("symbol"):
                symbols.append(str(item["symbol"]))
        for item in (pending_orders or []):
            if item.get("symbol"):
                symbols.append(str(item["symbol"]))
        for sym in symbols:
            currs |= MT5ExecutionEngine.get_symbol_macro_currencies(sym)
        return currs

    @staticmethod
    def compute_active_window_ok(
        use_open_win_only: bool,
        in_open_win_now: bool,
        enable_range_now: bool,
        is_rollover_now: bool,
        is_pre_open_now: bool,
        in_killzone: bool,
        watchlist: List[str],
        ref_utc: Optional[datetime] = None,
    ) -> Tuple[bool, bool]:
        """
        Determina si el ciclo está en ventana activa de escaneo y si la apertura cash NYSE
        (09:30–11:30 NY DST) habilita índices US independientemente de `enable_range_strategy`.
        Retorna `(active_window_ok, in_nyse_cash_now)`.
        """
        has_us_idx = bool(
            is_us_index_symbol is not None
            and any(is_us_index_symbol(s) for s in (watchlist or []))
        )
        in_nyse_cash_now = bool(
            has_us_idx
            and get_nyse_cash_open_window_utc is not None
            and get_nyse_cash_open_window_utc(ref_utc).get("in_nyse_extended_window", False)
        )
        if use_open_win_only:
            active_ok = (
                in_open_win_now
                or in_nyse_cash_now
                or (enable_range_now and not is_rollover_now and not is_pre_open_now)
            )
        else:
            active_ok = in_killzone or in_nyse_cash_now
        return active_ok, in_nyse_cash_now

    @staticmethod
    def _build_macro_event_id(ev: Dict[str, Any]) -> str:
        cur = str(ev.get("currency") or "USD").upper()
        name = str(ev.get("event") or ev.get("title") or "MACRO").strip()
        raw_dt = str(ev.get("date_raw") or ev.get("date") or ev.get("time_utc") or "").strip()
        return f"{cur}:{name}:{raw_dt}" if raw_dt else f"{cur}:{name}"

    def process_macro_calendar_gate(
        self,
        cal_global: Dict[str, Any],
        canceled_cnt: int = 0,
    ) -> Tuple[bool, Optional[str], Optional[str]]:
        """
        Evalúa la compuerta de eventos macro ForexFactory sin spam:
        - Envía exactamente 1 mensaje al iniciar el bloqueo para un event_id no visto.
        - Silencia los ciclos intermedios mientras siga el mismo evento activo.
        - Envía exactamente 1 mensaje de reanudación cuando termina la ventana macro.
        Returns:
            (is_blocked, start_alert_msg, resume_alert_msg)
        """
        is_blocked = bool(cal_global.get("block_new_entries", False))
        imminent = list(cal_global.get("imminent_events") or [])

        if is_blocked:
            current_ids = (
                [self._build_macro_event_id(ev) for ev in imminent]
                if imminent
                else [f"MACRO:{str(cal_global.get('block_reason') or 'USD_HIGH_IMPACT')[:80]}"]
            )
            unseen = [eid for eid in current_ids if eid not in self._active_macro_block_ids]
            self._active_macro_block_ids.update(current_ids)
            if imminent:
                self._last_macro_events = imminent

            if not unseen:
                return True, None, None

            ev = imminent[0] if imminent else {
                "event": cal_global.get("block_reason") or "Evento Macro USD",
                "currency": "USD",
                "minutes_to_event": 0.0,
                "impact": "High",
            }
            mins_val = float(ev.get("minutes_to_event") or 0.0)
            timing_line = (
                f"En {mins_val:.0f} min"
                if mins_val >= 0
                else f"Hace {abs(mins_val):.0f} min (absorbiendo volatilidad)"
            )
            start_msg = (
                f"🚨 <b>BLOQUEO AUTOMÁTICO — EVENTO MACRO {html.escape(str(ev.get('currency', 'USD')))}</b>\n"
                f"━━━━━━━━━━━━━━\n"
                f"• <b>Evento:</b> {html.escape(str(ev.get('event', 'Alto Impacto')))}\n"
                f"• <b>Ventana:</b> {timing_line} | Impacto: {html.escape(str(ev.get('impact', 'High')))}\n"
                f"• <b>Órdenes LIMIT canceladas:</b> {canceled_cnt}\n"
                f"• <b>Estado:</b> Nuevas entradas pausadas hasta superar noticia."
            )
            return True, start_msg, None

        if self._active_macro_block_ids:
            cleared_ev = (
                str(self._last_macro_events[0].get("event") or "Evento Macro USD")
                if self._last_macro_events
                else "Evento Macro USD"
            )
            self._active_macro_block_ids.clear()
            self._last_macro_events = []
            resume_msg = (
                f"🟢 <b>REANUDACIÓN AUTOMÁTICA — EVENTO MACRO SUPERADO</b>\n"
                f"━━━━━━━━━━━━━━\n"
                f"• <b>Evento superado:</b> {html.escape(cleared_ev)}\n"
                f"• <b>Estado:</b> Ventana macro finalizada. Escaneo y entradas habilitados."
            )
            return False, None, resume_msg

        return False, None, None

    # ------------------------------------------------------------------
    # MODO AUTÓNOMO DE LA GUÍA (11 AGENTES + MÁQUINA DEL TIEMPO 10,000x)
    # ------------------------------------------------------------------

    def run_autonomous_guide_11_agents_loop(
        self,
        risk_per_trade_usd: Optional[float] = None,
        only_in_killzones: Optional[bool] = None,
        cycle_seconds: int = 45,
        console: Optional[Console] = None,
    ) -> None:
        """
        Modo 100% Autónomo del Bot Super Metatrader5 Pro (Prop Firm For Traders / Deriv):
        - En modo PROP_FIRM calcula el 0.50% dinámico sobre min(Balance, Equity) con candados inmutables.
        - Respeta ventanas únicamente para abrir nuevas entradas sin cerrar ganadores por horario.
        """
        if console is None:
            console = Console()

        acc = self.engine.get_account_summary()
        cfg = load_guide_config(acc.get("balance"), acc.get("equity"))
        is_prop = str(cfg.get("account_mode", "PROP_FIRM")).upper() == "PROP_FIRM"
        need_init_patch = (not is_prop and risk_per_trade_usd is not None and risk_per_trade_usd > 0) or (only_in_killzones is not None)
        if need_init_patch:
            def _patch_init(c: Dict[str, Any]) -> None:
                if not is_prop and risk_per_trade_usd is not None and risk_per_trade_usd > 0:
                    c["risk_per_trade_usd"] = round(float(risk_per_trade_usd), 2)
                    c["use_fixed_usd_risk"] = True
                if only_in_killzones is not None:
                    c["allow_24_5_killzones"] = not bool(only_in_killzones)
            update_guide_config(_patch_init)
            cfg = load_guide_config(acc.get("balance"), acc.get("equity"))

        # Sincronizar Diario Cuantitativo al arrancar el piloto autónomo
        try:
            get_learning_engine().sync_from_mt5(engine=self.engine, lookback_days=30)
        except Exception:
            pass

        bal_init = float(acc.get("balance") or cfg.get("starting_balance_usd") or 15000.0)
        eq_init = float(acc.get("equity") or bal_init)
        risk_plan_init = get_learning_engine().compute_dynamic_risk_plan(
            balance=bal_init,
            equity=eq_init,
            cfg=cfg,
        )
        acc_badge = get_account_badge(cfg, bal_init)
        open_win_init = bool(cfg.get("session_open_hours_only", True))
        range_init = bool(cfg.get("enable_range_strategy", True))
        dst_init = get_dst_session_profile() if (_MASTER_MODULES_AVAILABLE and get_dst_session_profile is not None) else None
        season_tag_init = str(dst_init["season_label"]) if dst_init else "DST"
        schedule_label = (
            "Continuo 24/5 (Días Hábiles)"
            if cfg.get("allow_24_5_killzones", False)
            else (
                f"Dual DST ({season_tag_init} · Aperturas ORB + Lateral VWAP MR)"
                if (open_win_init and range_init)
                else (f"Post-Apertura DST ({season_tag_init})" if open_win_init else "Solo Killzones (Tokio/Londres/NY)")
            )
        )
        be_r_init = cfg.get("break_even_trigger_r")
        tr_init = bool(cfg.get("enable_trailing_stop", True))
        scaled_init = bool(cfg.get("enable_scaled_exits", True))
        be_lbl_init = (
            f"Escalonado 50% TP1 + BE Puro{' + Trail M15' if tr_init else ''}"
            if scaled_init
            else (
                f"BE Puro +{float(be_r_init):.2f}R{' + Trail' if tr_init else ''}"
                if be_r_init is not None and float(be_r_init) > 0
                else "BE OFF"
            )
        )

        self.running = True
        self._stop_requested = False
        try:
            from neon_quant_auditor import start_trade_close_sl_watcher
            start_trade_close_sl_watcher(self.engine)
        except Exception as _slw_exc:
            console.print(f"[yellow][NeonQuantAuditor] Aviso: no se pudo iniciar watcher SL: {_slw_exc}[/]")

        console.print()
        console.print(
            Panel(
                f"[bold #2bd97c]🏛️  SUPER METATRADER5 PRO {STRATEGY_VERSION} · [{acc_badge}] · 0 ms LLM PRE-TRADE[/]\n"
                f"• Capital Live: [bold yellow]{risk_plan_init['mode_label']}[/] | [bold #22d3ee]{risk_plan_init['capital_phase']}[/]\n"
                f"• Tipo Orden: [bold cyan]{cfg.get('order_execution_type', 'MARKET')}[/] | Cooldown: [bold]{cfg.get('cooldown_minutes_after_close', 45)}m[/] | Horario: [bold]{schedule_label}[/]\n"
                f"• Motor Cuantitativo: [bold cyan]5 Casos SL/TP (ATR_M15 + ADR_14 + Escudo Liquidez)[/] + [bold cyan]TimeMachine 10,000x (E[R]≥+{float(cfg.get('min_timemachine_avg_r', 0.05)):.2f}R)[/]\n"
                f"• Auditoría IA (LLM): [bold]SOLO POST-EJECUCIÓN (hilo asíncrono, cero latencia al disparar en MT5)[/]\n"
                f"• Candados Agente 07: [bold #2bd97c]{be_lbl_init} · Riesgo 0.50% FIJO · Máx. {cfg.get('max_trades_per_day', 6)}/día · DLL -2.0% / {cfg.get('max_daily_losses', 3)} SLs · Margen <=35%[/]\n"
                f"[dim]Presiona Ctrl + C en cualquier momento para pausar el piloto autónomo y volver al menú.[/]",
                title=f"[bold #22d3ee]PILOTO AUTÓNOMO {STRATEGY_VERSION} · [{acc_badge}] ({self.engine.get_active_slot()})[/]",
                border_style="#2bd97c",
                box=box.DOUBLE,
            )
        )

        cycle_num = 0
        _last_scanned_m5_bucket: Optional[int] = None
        _idle_watch_sec = min(30, max(10, int(cycle_seconds or 30)))
        _active_pos_watch_sec = 3
        try:
            while not self._stop_requested:
                cycle_num += 1
                try:
                    self._check_background_threads_watchdog(console=console)
                    acc = self.engine.get_account_summary()
                    bal_now = float(acc.get("balance") or cfg.get("starting_balance_usd") or 0.0)
                    eq_now = float(acc.get("equity") or bal_now)

                    # Cargar configuración dinámica sincronizada con balance/equity en vivo
                    cfg = load_guide_config(bal_now, eq_now)
                    kz = self.get_current_killzone_status(
                        session_open_only=bool(cfg.get("session_open_hours_only", True))
                    )
                    is_paused = cfg.get("bot_paused", False)
                    live_risk_plan = get_learning_engine().compute_dynamic_risk_plan(
                        balance=bal_now,
                        equity=eq_now,
                        cfg=cfg,
                    )

                    # Notificar en PowerShell transiciones de pausa / encendido desde Telegram
                    if self._last_bot_paused_state is not None and is_paused != self._last_bot_paused_state:
                        if is_paused:
                            console.print(
                                f"\n[bold yellow]⏸️  [{kz['venezuela_time']} VNZ] BOT PAUSADO DESDE TELEGRAM.[/] "
                                f"Nuevas órdenes suspendidas. Agente 09 sigue vigilando posiciones abiertas..."
                            )
                        else:
                            console.print(
                                f"\n[bold #2bd97c]🚀 [{kz['venezuela_time']} VNZ] BOT REANUDADO DESDE TELEGRAM.[/] "
                                f"Capital activo: [bold yellow]{live_risk_plan['mode_label']}[/]."
                            )
                    self._last_bot_paused_state = is_paused

                    # Notificación a Telegram al iniciar o terminar una Killzone (solo afecta nuevas aperturas)
                    in_kz = kz["in_killzone"]
                    kz_name = kz["name"]
                    mins_rem = kz.get("minutes_remaining", 0)

                    if self._last_notified_was_in_kz is None:
                        self._last_notified_was_in_kz = in_kz
                        self._last_notified_kz_name = kz_name
                        if in_kz:
                            tg_start_msg = (
                                f"🔔 <b>VENTANA DE ENTRADA ACTIVA</b> 🚀\n"
                                f"━━━━━━━━━━━━━━\n"
                                f"• <b>Sesión:</b> {html.escape(str(kz_name))}\n"
                                f"• <b>Hora:</b> {kz['venezuela_time']} VNZ\n"
                                f"• <b>Restante:</b> {mins_rem} min\n"
                                f"• <b>Estado:</b> Escaneo activo para nuevas entradas."
                            )
                            send_telegram_message_async(tg_start_msg)
                    elif in_kz != self._last_notified_was_in_kz or (in_kz and kz_name != self._last_notified_kz_name):
                        prev_kz_name = self._last_notified_kz_name or "Ventana"
                        self._last_notified_was_in_kz = in_kz
                        self._last_notified_kz_name = kz_name
                        if in_kz:
                            tg_start_msg = (
                                f"🔔 <b>INICIA VENTANA DE ENTRADA</b> 🚀\n"
                                f"━━━━━━━━━━━━━━\n"
                                f"• <b>Sesión:</b> {html.escape(str(kz_name))}\n"
                                f"• <b>Hora:</b> {kz['venezuela_time']} VNZ\n"
                                f"• <b>Restante:</b> {mins_rem} min\n"
                                f"• <b>Estado:</b> Escaneo activo para nuevas entradas."
                            )
                            send_telegram_message_async(tg_start_msg)
                        else:
                            tg_end_msg = (
                                f"⏳ <b>FIN DE VENTANA DE ENTRADAS</b>\n"
                                f"━━━━━━━━━━━━━━\n"
                                f"• <b>Hora:</b> {kz['venezuela_time']} VNZ\n"
                                f"• <b>Sesión:</b> {html.escape(str(prev_kz_name))}\n"
                                f"• <b>Gestión:</b> Sin nuevas aperturas. Trades abiertos continúan corriendo hasta TP/SL con BE+."
                            )
                            send_telegram_message_async(tg_end_msg)

                    # 1. Consultar estado macro multi-divisa (watchlist + abiertas + pendientes) y ejecutar Agente 09
                    # para salidas escalonadas TP1 50%, BE puro, trailing M15, emergencia macro acotada por divisa y cierre selectivo 15:55 / Viernes 15:00
                    wl_active = (
                        self.engine.get_watchlist()
                        if hasattr(self.engine, "get_watchlist")
                        else list(cfg.get("watchlist_symbols") or [])
                    )
                    _open_for_macro = self.engine.get_open_positions() if hasattr(self.engine, "get_open_positions") else []
                    _pend_for_macro = self.engine.get_pending_orders() if hasattr(self.engine, "get_pending_orders") else []
                    _active_macro_currs = self.collect_active_macro_currencies(
                        wl_active, _open_for_macro, _pend_for_macro
                    )
                    _macro_halt_for_a09 = False
                    _imminent_currs_all: List[str] = []
                    _non_usd_imminent_events: List[Dict[str, Any]] = []
                    if _MASTER_MODULES_AVAILABLE:
                        try:
                            _cal_peek = get_economic_calendar().check_now(currencies=_active_macro_currs)
                            _imm_evs = list(_cal_peek.get("imminent_events") or [])
                            _imminent_currs_all = sorted(
                                {str(ev.get("currency") or "").upper() for ev in _imm_evs if ev.get("currency")}
                            )
                            _non_usd_imminent_events = [
                                ev for ev in _imm_evs if str(ev.get("currency") or "").upper() != "USD"
                            ]
                            _macro_halt_for_a09 = bool(_imminent_currs_all)
                        except Exception:
                            _macro_halt_for_a09 = False
                            _imminent_currs_all = []
                            _non_usd_imminent_events = []
                    alert_res = self.eleven_suite.agent_09_alerts.run(
                        self.engine,
                        cfg,
                        enforce_flat_by=True,
                        news_doc={
                            "emergency_halt": _macro_halt_for_a09,
                            "imminent_currencies": _imminent_currs_all,
                        },
                    )
                    for ring in alert_res.get("rings", []):
                        console.print(f"[bold #2bd97c]{ring}[/]")

                    if alert_res.get("circuit_breaker_triggered"):
                        time.sleep(3)
                        continue

                    # 0. Si el usuario pausó el bot desde Telegram, permanecer en espera receptiva
                    if is_paused:
                        now_ts = time.time()
                        if now_ts - self._last_paused_heartbeat_time >= 30.0:
                            self._last_paused_heartbeat_time = now_ts
                            console.print(
                                f"[dim yellow]⏸️  [{kz['venezuela_time']} VNZ] Bot en Pausa (Telegram / Target Lock). "
                                f"Vigilando {alert_res['open_positions_monitored']} posiciones abiertas...[/]"
                            )
                        time.sleep(3)
                        continue

                    if kz["is_weekend"]:
                        console.print(
                            f"[yellow][Ciclo #{cycle_num} · {kz['venezuela_time']} VNZ][/] {kz['name']} — "
                            f"Realizando escaneo diagnóstico con últimas velas de cierre..."
                        )

                    if not kz["is_weekend"]:
                        try:
                            from index_alpha_strategies import probe_and_log_ger30_shadow
                            _ger30_shadow = probe_and_log_ger30_shadow(
                                self.engine,
                                acc,
                                open_positions=_open_for_macro,
                            )
                            if _ger30_shadow.get("logged"):
                                _grec = _ger30_shadow.get("record") or {}
                                console.print(
                                    f"[bold #a78bfa]👁️ [GER30 SHADOW · 0$ RIESGO][/] {_grec.get('side')} @ {_grec.get('entry_ref')} "
                                    f"| SL={_grec.get('sl_price')} ({_grec.get('sl_pts')}p) | TP={_grec.get('tp_price')} (1.5R) "
                                    f"| H4={_grec.get('h4_bias')}/{_grec.get('h4_state')} | Lotes={_grec.get('lots')} "
                                    f"| Margen={_grec.get('margin_pct')}% (Total={_grec.get('projected_total_margin_pct')}%)"
                                )
                        except Exception:
                            pass

                    enforce_kz_now = not bool(cfg.get("allow_24_5_killzones", False))
                    use_open_win_only = bool(cfg.get("session_open_hours_only", True))
                    enable_range_now = bool(cfg.get("enable_range_strategy", True))
                    use_dst_now = bool(cfg.get("use_dynamic_dst_sessions", True))
                    in_open_win_now = self.eleven_suite.agent_07_risk._is_in_session_open_window(
                        self.get_venezuela_time(),
                        use_dynamic_dst=use_dst_now,
                    )
                    is_rollover_now = bool(kz.get("is_rollover_utc", datetime.now(timezone.utc).hour in (21, 22, 23)))
                    is_pre_open_now = bool(kz.get("in_pre_open_block", False))
                    active_window_ok, _ = self.compute_active_window_ok(
                        use_open_win_only=use_open_win_only,
                        in_open_win_now=in_open_win_now,
                        enable_range_now=enable_range_now,
                        is_rollover_now=is_rollover_now,
                        is_pre_open_now=is_pre_open_now,
                        in_killzone=bool(kz["in_killzone"]),
                        watchlist=wl_active,
                    )

                    _has_live_pos = int(alert_res.get("open_positions_monitored", 0) or 0) > 0
                    _early_watch_sleep = _active_pos_watch_sec if _has_live_pos else self.idle_check_interval_seconds

                    if enforce_kz_now and not active_window_ok and not kz["is_weekend"]:
                        win_desc = (
                            "Rollover Bancario (17:00-19:59 VNZ · Spreads altos bloqueados)"
                            if (use_open_win_only and is_rollover_now)
                            else (
                                f"Ventana Pre-Apertura 1h DST ({kz.get('season_label', 'DST')} · Esperando ORB)"
                                if (use_open_win_only and is_pre_open_now)
                                else (
                                    f"Ventanas Post-Apertura DST ({kz.get('season_label', 'DST')})"
                                    if use_open_win_only
                                    else "Killzones (Tokio 8:00PM, Londres 3:00AM, NY 8:00AM / 1:30PM)"
                                )
                            )
                        )
                        console.print(
                            f"[yellow]⏳ [{kz['venezuela_time']} VNZ] Fuera de {win_desc}. MODO ESPERA ACTIVO.[/]\n"
                            f"   [dim]• Agente 09 activo vigilando {alert_res['open_positions_monitored']} posiciones abiertas (Revisión en {_early_watch_sleep}s)...[/]"
                        )
                        time.sleep(_early_watch_sleep)
                        continue

                    # ── CAPA 1: CALENDARIO MACRO MULTI-DIVISA (HALT GLOBAL USD + FAIL-CLOSED PROP FIRM + CANCELACIÓN PENDIENTES NO-USD) ──
                    cal_global = {"block_new_entries": False, "block_reason": "", "imminent_events": [], "reduce_size_events": [], "size_multiplier": 1.0}
                    _is_prop_firm_cfg = str(cfg.get("account_mode", "PROP_FIRM")).upper() == "PROP_FIRM"
                    _fail_closed_cal = bool(_is_prop_firm_cfg and cfg.get("macro_fail_closed_prop_firm", True))
                    if _MASTER_MODULES_AVAILABLE:
                        try:
                            cal_global = get_economic_calendar().check_now(
                                currencies={"USD"},
                                fail_closed_if_unavailable=_fail_closed_cal,
                                post_shock_cooldown_minutes=int(cfg.get("macro_post_shock_cooldown_minutes", 90) or 90),
                            )
                            canceled_cnt = 0
                            if cal_global.get("block_new_entries"):
                                console.print(f"[bold #f87171]🛑 MAESTRO CALENDARIO USD: {cal_global.get('block_reason')}[/]")
                                if hasattr(self.engine, "get_pending_orders") and hasattr(self.engine, "cancel_pending_order"):
                                    for pend in self.engine.get_pending_orders():
                                        tk = int(pend.get("ticket", 0))
                                        if tk > 0 and self.engine.cancel_pending_order(tk).get("ok"):
                                            canceled_cnt += 1
                                            console.print(f"[yellow]🧹 Orden pendiente #{tk} ({pend.get('symbol')}) cancelada por evento macro.[/]")

                            macro_blocked, start_msg, resume_msg = self.process_macro_calendar_gate(
                                cal_global, canceled_cnt=canceled_cnt
                            )
                            if start_msg:
                                send_telegram_message_async(start_msg)
                            if resume_msg:
                                send_telegram_message_async(resume_msg)
                            if macro_blocked:
                                time.sleep(_early_watch_sleep)
                                continue

                            if _non_usd_imminent_events:
                                _nu_currs_set = {str(e.get("currency", "")).upper() for e in _non_usd_imminent_events if e.get("currency")}
                                _nu_currs = ", ".join(sorted(_nu_currs_set))
                                _nu_ev0 = _non_usd_imminent_events[0]
                                # Cancelar órdenes pendientes (LIMIT) cuya divisa esté expuesta a noticia fuerte no-USD (ECB/BoE/BoJ/BoC)
                                if hasattr(self.engine, "get_pending_orders") and hasattr(self.engine, "cancel_pending_order"):
                                    for pend in self.engine.get_pending_orders():
                                        p_sym = str(pend.get("symbol") or "")
                                        p_currs = MT5ExecutionEngine.get_symbol_macro_currencies(p_sym)
                                        tk = int(pend.get("ticket", 0))
                                        if tk > 0 and (p_currs & _nu_currs_set) and self.engine.cancel_pending_order(tk).get("ok"):
                                            console.print(
                                                f"[yellow]🧹 Orden pendiente #{tk} ({p_sym}) cancelada por evento macro {_nu_currs}.[/]"
                                            )
                                console.print(
                                    f"[bold yellow]⚠️ CALENDARIO MULTI-DIVISA ({_nu_currs}): {_nu_ev0.get('event')} "
                                    f"({_nu_ev0.get('minutes_to_event', 0):.0f} min) — protección activa en pares expuestos; resto de activos operativos.[/]"
                                )

                            if cal_global.get("reduce_size_events"):
                                _ev_w = cal_global["reduce_size_events"][0]
                                if _is_prop_firm_cfg:
                                    _pf_risk_pct = float(cfg.get("risk_per_trade_pct", PROP_FIRM_RISK_PCT_LOCK) or PROP_FIRM_RISK_PCT_LOCK)
                                    console.print(
                                        f"[bold yellow]⚠️ MAESTRO: Evento {_ev_w.get('currency', 'USD')} en {_ev_w['minutes_to_event']:.0f} min ({_ev_w['event']}). "
                                        f"Alerta macro informativa (30–60 min) — riesgo fijo {_pf_risk_pct:.2f}% mantenido.[/]"
                                    )
                                else:
                                    console.print(
                                        f"[bold yellow]⚠️ MAESTRO: Evento {_ev_w.get('currency', 'USD')} en {_ev_w['minutes_to_event']:.0f} min ({_ev_w['event']}). "
                                        f"Tamaño reducido a {cal_global.get('size_multiplier', 0.5)}x.[/]"
                                    )
                        except Exception as _mpe:
                            console.print(f"[bold #f87171]🛑 Calendario maestro error: {_mpe}[/]")
                            if _fail_closed_cal:
                                console.print("[bold #f87171]🛡️ FAIL-CLOSED PROP FIRM: Ciclo pausado por fallo en consulta de calendario macro.[/]")
                                time.sleep(_early_watch_sleep)
                                continue
                    # ─────────────────────────────────────────────────────────────────────────────

                    # 2. Sincronización exacta al cierre de vela M5 (+2s) con vigilancia adaptativa:
                    #    - 3s cuando hay posiciones abiertas (captura inmediata de TP1 50% + BE+ en spikes).
                    #    - 30s cuando no hay posiciones abiertas (cero sobrecarga IPC en reposo).
                    _has_live_pos = int(alert_res.get("open_positions_monitored", 0) or 0) > 0
                    _cur_watch_sec = _active_pos_watch_sec if _has_live_pos else _idle_watch_sec
                    _m5_bucket, _m5_sleep, _next_m5_utc = self.compute_m5_sync_wait(
                        agent09_interval_sec=_cur_watch_sec,
                        bar_offset_sec=2,
                    )
                    if _last_scanned_m5_bucket == _m5_bucket:
                        _next_m5_vnz = (_next_m5_utc - timedelta(hours=4)).strftime("%I:%M:%S %p")
                        if alert_res.get("open_positions_monitored", 0) > 0:
                            console.print(
                                f"[dim]🛡️ [{kz['venezuela_time']} VNZ] Agente 09 vigilando {alert_res['open_positions_monitored']} pos. abiertas "
                                f"| Próximo cierre M5: {_next_m5_vnz} VNZ (revisión en {_m5_sleep:.0f}s)...[/]"
                            )
                        time.sleep(_m5_sleep)
                        continue
                    # Si acabamos de cruzar :00s exactos, esperar hasta +2s para que MT5 publique la vela M5 cerrada
                    _sec_in_m5 = datetime.now(timezone.utc).timestamp() % 300.0
                    if _sec_in_m5 < 2.0:
                        time.sleep(max(0.1, 2.0 - _sec_in_m5))
                    _last_scanned_m5_bucket = _m5_bucket

                    # 2b. Ejecutar el pipeline de los 11 Agentes (A10: una sola pasada de Agent08 y reutilizando Agent09)
                    _cal_mult = 1.0 if _is_prop_firm_cfg else float(cal_global.get("size_multiplier", 1.0))
                    _can_exec_now = bool(self.auto_execute_orders and not kz["is_weekend"])
                    res = self.eleven_suite.run_full_11_agents_pipeline(
                        target_symbol=None,
                        risk_per_trade_usd=None,  # Lee dinámicamente Auto-Compounding o Fijo USD desde cfg sin pisar config.json
                        auto_execute=_can_exec_now,
                        fetch_live_news=(cycle_num == 1 or cycle_num % 5 == 0),
                        use_ai_synthesis=False,
                        size_multiplier=_cal_mult,
                        precomputed_alerts_doc=alert_res,
                    )

                    sym = res["symbol"]
                    hit = res["selected_scanner_hit"]
                    entry_doc = res["agent_03_entry"]
                    plan_doc = res["agent_04_exit"]
                    tm_doc = res["agent_05_timemachine"]
                    orders_budget = res["agent_06_budget"]
                    order_doc = orders_budget["orders"][0]
                    risk_doc = res["agent_07_risk"]
                    broker_doc = res["agent_08_broker"]
                    analyst_doc = res["agent_10_analyst"]

                    # Escudo Post-Meta: si alcanzó +8% (Fase 1) o +5% (Fase 2), pausar nuevas entradas atómicamente
                    if risk_doc.get("target_locked"):
                        if not self._target_lock_notified:
                            self._target_lock_notified = True
                            update_guide_config(lambda c: c.__setitem__("bot_paused", True))
                            cfg["bot_paused"] = True
                            _badge_tl = risk_doc.get("account_badge", "FT-15K")
                            _pct_prog = float(risk_doc.get("phase_progress_pct") or 0.0)
                            _pct_tgt = float(risk_doc.get("phase_target_pct") or 8.0)
                            console.print(
                                f"\n[bold #2bd97c]🏆 ¡META DE FASE ALCANZADA [{_badge_tl}] (+{_pct_prog:.2f}% / +{_pct_tgt:.2f}%)! Bot pausado.[/]"
                            )
                            send_telegram_message_async(
                                f"🏆 <b>¡META DE FASE ALCANZADA! [{_badge_tl}]</b>\n"
                                f"━━━━━━━━━━━━━━\n"
                                f"• <b>Progreso:</b> <b>+{_pct_prog:.2f}%</b> / +{ _pct_tgt:.2f}%\n"
                                f"• <b>Escudo Post-Meta:</b> Bot pausado automáticamente para proteger la fase aprobada."
                            )
                        time.sleep(self.idle_check_interval_seconds)
                        continue
                    self._target_lock_notified = False

                    # ── CAPA 2: RESULTADO DE EJECUCIÓN ÚNICA (0 ms LLM PRE-TRADE) ────────────────
                    # Agent08 ya se ejecutó exactamente una vez dentro del pipeline (sin doble order_check ni doble broker.json).
                    # La IA (LLM) interviene EXCLUSIVAMENTE en segundo plano POST-EJECUCIÓN.
                    order_executed_now = bool(broker_doc.get("executed"))
                    exec_mode_summary = "Esperando gatillo completo"

                    candidate_ready = (
                        risk_doc["verdict"] == "PASS"
                        and entry_doc.get("status") == "TRIGGERED"
                        and _can_exec_now
                    )

                    if order_executed_now:
                        proposed_side = str(order_doc.get("side", "")).upper()
                        case_tag = str(plan_doc.get("case_id", order_doc.get("case_id", "")))
                        console.print(
                            f"[bold #2bd97c]⚡ EJECUCIÓN DIRECTA (0 ms LLM) · {case_tag}: "
                            f"{proposed_side} {order_doc['volume']:.2f} lotes en {sym} -> Ticket #{broker_doc.get('order_ticket')}[/]"
                        )
                        exec_mode_summary = (
                            f"⚡ Ejecución Directa #{broker_doc.get('order_ticket')} · "
                            "Auditoría IA Crítica lanzada post-ejecución"
                        )
                    elif candidate_ready:
                        exec_mode_summary = f"⚠️ Broker rechazó ejecución: {broker_doc.get('execution_comment') or broker_doc.get('mt5_order_check_comment')}"
                    # ─────────────────────────────────────────────────────────────────────────────

                    # Determinar veredicto final
                    _final_pass = risk_doc["verdict"] == "PASS"
                    verdict_badge = (
                        f"[bold #2bd97c]PASS ✓[/]"
                        if _final_pass
                        else f"[bold #f87171]BLOCK ({'; '.join(risk_doc['reasons']) if risk_doc['reasons'] else 'BLOQUEADO'})[/]"
                    )

                    _budget_rp = orders_budget.get("risk_plan", {})
                    _budget_mode_str = _budget_rp.get("mode_label", f"Fijo (${order_doc['desired_risk_usd']:.2f})")
                    _sep_p = plan_doc.get("scaled_exit_plan") or {}
                    _scaled_lbl = (
                        f"TP1={_sep_p.get('tp1_price')} ({_sep_p.get('tp1_r')}R · 50%) -> TP2={plan_doc['target']} ({plan_doc['reward_risk']}R)"
                        if _sep_p.get("enabled")
                        else f"TP Único={plan_doc['target']} ({plan_doc['reward_risk']}R)"
                    )
                    _regime_line = (
                        f"• [bold #22d3ee]🧠 Régimen {sym}:[/] {hit.get('regime_es', 'Estándar')} "
                        f"(ADX={hit.get('adx', 0.0)} · ATR15={hit.get('atr_m15_pips', 0.0)}p · Z20={hit.get('zscore_20_m5', 0.0):+.2f} · ADR={hit.get('adr_consumed_pct', 0.0):.0f}%) | "
                        f"{exec_mode_summary}\n"
                    )

                    _exec_telem_str = ""
                    if broker_doc.get("executed") and _final_pass:
                        _slip_p = broker_doc.get("slippage_pips")
                        _spr_p = broker_doc.get("spread_pips")
                        _lat_ms = broker_doc.get("latency_ms")
                        _exec_telem_str = f"-> 🚀 ORDEN EJECUTADA #{broker_doc.get('order_ticket')}"
                        if _slip_p is not None and _lat_ms is not None:
                            _exec_telem_str += f" (Fill={broker_doc.get('fill_price')} | Slip={float(_slip_p):+.2f}p | Spr={_spr_p}p | {_lat_ms}ms)"

                    console.print(
                        Panel(
                            f"• [bold cyan]Ciclo #{cycle_num} ({kz['venezuela_time']} VNZ)[/] | Tiempo Pipeline 11 Agentes: [bold yellow]{res['elapsed_ms']:.0f} ms[/] (0 ms LLM)\n"
                            f"• [bold]01 Scanner + 03 Entry:[/] Mejor Activo: [bold cyan]{sym}[/] ({hit['side']} · {plan_doc.get('case_id', hit['setup'])} · Score={hit.get('score', 0)} · Estado: [bold]{entry_doc['status']}[/])\n"
                            f"• [bold]Indicadores Reales MTF:[/] Precio={hit['last_price']} | VWAP={hit['vwap']} ({hit['price_vs_vwap']}) | EMA300={hit['ema_300']} | RSI M5/M15={hit.get('rsi_14_m5', 50)}/{hit.get('rsi_14_m15', 50)} | H1={hit.get('h1_bias', 'N/A')}\n"
                            f"• [bold]04 Plan v3.0 ({plan_doc.get('case_id', 'N/A')}):[/] Ent={plan_doc['entry']} | SL={plan_doc['stop']} ({plan_doc['sl_pips']}p) | {_scaled_lbl} | Techo={plan_doc.get('tp_limiting_factor', 'N/A')}\n"
                            f"• [bold #22d3ee]05 TimeMachine (10,000x Escalonado):[/] P(TP1)=[bold #2bd97c]{tm_doc.get('p_tp1_pct', tm_doc['p_target_pct'])}%[/] | P(TP2)=[bold #2bd97c]{tm_doc['p_target_pct']}%[/] | "
                            f"P(SL)=[bold #f87171]{tm_doc['p_stop_pct']}%[/] | E[R]=[bold]{tm_doc['avg_r']:+.3f}R[/] -> {tm_doc['verdict_es']}\n"
                            f"• [bold]06 Budget ({_budget_mode_str}):[/] Lotes=[bold cyan]{order_doc['volume']:.2f}[/] | Riesgo en SL=[bold yellow]${order_doc['max_loss_usd']:.2f}[/] | Ganancia TP2=[bold #2bd97c]+${order_doc['potential_profit_usd']:.2f}[/]\n"
                            f"• [bold]07 Risk Guard:[/] {verdict_badge} | [bold]08 Broker MT5:[/] order_check={'OK' if broker_doc['mt5_order_check_valid'] else 'NO'} {_exec_telem_str}\n"
                            f"{_regime_line}"
                            f"• [bold]10 Analyst (3 Fases):[/] {analyst_doc['executive_synthesis']}",
                            title=f"[bold #22d3ee]⚡ REPORTE MAESTRO {STRATEGY_VERSION} · {sym}[/]",
                            border_style="#2bd97c" if _final_pass else "#22d3ee",
                        )
                    )

                    # Despacho de alertas a Telegram (Opción 1: Acción / Señales / Ejecuciones)
                    should_send, notify_reason = alert_manager.should_notify(res)
                    if should_send:
                        tg_msg = alert_manager.format_report_message(
                            res, cycle_num=cycle_num, vnz_time=kz["venezuela_time"], notify_reason=notify_reason
                        )
                        exec_kb = None
                        if order_executed_now and broker_doc.get("order_ticket"):
                            try:
                                _exec_t = int(broker_doc["order_ticket"])
                                _exec_sym = str(res.get("symbol", "")).replace(".0", "")
                                exec_kb = {
                                    "inline_keyboard": [
                                        [
                                            {"text": f"🤖 Analizar IA #{_exec_t} {_exec_sym}", "callback_data": f"ai_pos_{_exec_t}"},
                                            {"text": f"💬 Preguntar #{_exec_t}", "callback_data": f"ai_chat_{_exec_t}"},
                                        ],
                                        [
                                            {"text": f"❌ Cerrar #{_exec_t} {_exec_sym}", "callback_data": f"close_{_exec_t}"},
                                            {"text": "📊 Ver /status", "callback_data": "cmd_status"},
                                        ],
                                    ]
                                }
                            except Exception:
                                exec_kb = None
                        if order_executed_now and broker_doc.get("order_ticket"):
                            try:
                                from trade_chart_renderer import dispatch_open_trade_chart_telegram_async
                                dispatch_open_trade_chart_telegram_async(
                                    engine=self.engine,
                                    res=res,
                                    broker_doc=broker_doc,
                                    caption_html=tg_msg,
                                    reply_markup=exec_kb,
                                    vnz_time_str=str(kz.get("venezuela_time") or ""),
                                )
                            except Exception:
                                send_telegram_message_async(tg_msg, reply_markup=exec_kb)
                        else:
                            send_telegram_message_async(tg_msg, reply_markup=exec_kb)
                        console.print(
                            f"[bold #22d3ee]📲 [Telegram][/] Alerta enviada a tu móvil ([dim]{notify_reason}[/])."
                        )

                    if order_executed_now and broker_doc.get("order_ticket"):
                        try:
                            from neon_quant_auditor import dispatch_neon_open_audit_async
                            dispatch_neon_open_audit_async(
                                res,
                                broker_doc=broker_doc,
                                engine=self.engine,
                            )
                        except Exception as _ai_exc:
                            console.print(f"[yellow][NeonQuantAuditor] Aviso: no se pudo lanzar auditoría Neon post-ejecución: {_ai_exc}[/]")

                    if kz["is_weekend"]:
                        console.print(
                            f"[yellow]ℹ️  {kz.get('message', 'El mercado está en pausa de fin de semana.')} "
                            "Al abrir el mercado, el bot reanudará entradas automáticamente.[/]"
                        )

                    _has_live_end = bool(order_executed_now) or (int(alert_res.get("open_positions_monitored", 0) or 0) > 0)
                    _end_watch_sec = _active_pos_watch_sec if _has_live_end else _idle_watch_sec
                    _, _m5_sleep_end, _next_m5_end_utc = self.compute_m5_sync_wait(
                        agent09_interval_sec=_end_watch_sec,
                        bar_offset_sec=2,
                    )
                    _next_m5_end_vnz = (_next_m5_end_utc - timedelta(hours=4)).strftime("%I:%M:%S %p")
                    console.print(
                        f"[dim]⏳ Sincronizado M5: próximo cierre M5 a las {_next_m5_end_vnz} VNZ "
                        f"(vigilancia Agente 09 en {_m5_sleep_end:.0f}s · Ctrl+C para menú)...[/]"
                    )
                    time.sleep(_m5_sleep_end)

                except Exception as loop_err:
                    console.print(f"[bold #f87171]⚠️ [{datetime.now().strftime('%I:%M:%S %p')}] Reintento seguro de ciclo: {loop_err}[/]")
                    time.sleep(5)

        except KeyboardInterrupt:
            console.print("\n[yellow]⚠️  Modo Autónomo 1-Clic detenido por el usuario. Volviendo al Menú Principal...[/]")
            self.running = False

    @staticmethod
    def compute_m5_sync_wait(
        now_utc: Optional[datetime] = None,
        agent09_interval_sec: int = 30,
        bar_offset_sec: int = 2,
    ) -> Tuple[int, float, datetime]:
        """
        Sincroniza el escaneo de los 11 Agentes al cierre exacto de cada vela M5 (`+bar_offset_sec`),
        mientras mantiene despertares cortos (`<= agent09_interval_sec`) para que Agente 09 vigile
        posiciones abiertas, cierres por reloj (15:55 NY / Viernes 15:00 VNZ) y eventos macro.
        """
        now_u = now_utc or datetime.now(timezone.utc)
        if now_u.tzinfo is None:
            now_u = now_u.replace(tzinfo=timezone.utc)
        ts = now_u.timestamp()
        m5_bucket = int(ts // 300)
        next_m5_ts = (m5_bucket + 1) * 300 + int(bar_offset_sec)
        secs_to_next_m5 = max(1.0, next_m5_ts - ts)
        sleep_sec = min(float(max(2, int(agent09_interval_sec))), secs_to_next_m5)
        next_m5_utc = datetime.fromtimestamp(next_m5_ts, tz=timezone.utc)
        return m5_bucket, round(sleep_sec, 2), next_m5_utc

    # ------------------------------------------------------------------
    # Ciclo Centinela Clásico por Killzones (Comité 7 Agentes)
    # ------------------------------------------------------------------

    def run_sentinel_loop(self, console: Optional[Console] = None) -> None:
        if console is None:
            console = Console()
        acc = self.engine.get_account_summary()
        cfg = load_guide_config(acc.get("balance"), acc.get("equity"))
        fixed_usd = (
            None
            if str(cfg.get("account_mode", "PROP_FIRM")).upper() == "PROP_FIRM"
            else (float(cfg.get("risk_per_trade_usd", 1.0)) if cfg.get("use_fixed_usd_risk", False) else None)
        )
        self.run_autonomous_guide_11_agents_loop(
            risk_per_trade_usd=fixed_usd,
            only_in_killzones=(not bool(cfg.get("allow_24_5_killzones", False))),
            cycle_seconds=45,
            console=console,
        )


_global_automator: Optional[SentinelAutomator] = None


def get_sentinel_automator() -> SentinelAutomator:
    global _global_automator
    if _global_automator is None:
        _global_automator = SentinelAutomator()
    return _global_automator
