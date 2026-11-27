"""
FASE 6 (SUPER METATRADER5 PRO · PROP FIRM FOR TRADERS & DERIV MT5):
Interfaz Visual TUI en Terminal (`virattt/ai-hedge-fund` + `TauricResearch/TradingAgents` + `Jakeschincariol/day-trader-skill`)
Conectada en Tiempo Real a MetaTrader 5 Multi-Instancia ($15K -> $100K -> $300K y Deriv).
Incluye:
- Opción 1: ⚡ MODO AUTÓNOMO v3.0 (0.50% FIJO, 0 ms LLM pre-trade, 11 Agentes + Escalonado 50% TP1 + IA Post-Ejecución)
- Opción 2: 📅 Calendario Macroeconómico ForexFactory + Detector de Régimen ADX/ATR/Bollinger por par
- Opción 3: 🚀 Análisis Individual Comité 7 Agentes
- Opción 4: 🕰️ Suite de 11 Agentes + Máquina del Tiempo 10,000x
- Opción 5: 🛡️ Gestión Activa (Break-Even+ con Fee-Buffer y Time-Decay 120m, Cierre Global)
- Opción 6: 🎛️ Parámetros Pro (Sensibilidad BE+ 1.0R/0.8R, Cuenta Vista FT-15K/Deriv, Horario Dual DST)
- Opción 7: 🔍 Auditoría Integral de 12 Pruebas de Integridad
"""

from __future__ import annotations

import argparse
import sys
from typing import Any, Dict, List, Optional

import questionary
from rich import box
from rich.console import Console, Group
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from agents import (
    MultiAgentCommitteeResult,
    MultiAgentTradingCommittee,
)
from audit_and_verify import run_full_audit
from learning_engine import get_learning_engine
from llm_manager import LLMManager, get_llm_manager
from mt5_execution_engine import MT5ExecutionEngine, WATCHLIST_SYMBOLS, get_shared_mt5_engine
from prop_firm_eleven_agents import (
    ElevenAgentsSuite,
    PropFirmExpectancyEngine,
    load_guide_config,
    save_guide_config,
    update_guide_config,
)
from sentinel_automation import get_sentinel_automator
from telegram_notifier import get_telegram_listener

# Paleta oficial inspirada en virattt/ai-hedge-fund/hedge_fund/tui/palette.py
GREEN = "#2bd97c"
CYAN = "#22d3ee"
RED = "#f87171"
YELLOW = "#fbbf24"
TEXT = "#d9e6e0"
BRIGHT = "#f2f7f4"
MUTED = "#5f7268"

VERDICT_STYLE = {
    "BULLISH": ("▲", GREEN),
    "BEARISH": ("▼", RED),
    "NEUTRAL": ("–", YELLOW),
    "BUY": ("▲", GREEN),
    "SELL": ("▼", RED),
    "WAIT": ("–", YELLOW),
}


class TradingDeskTUI:
    """Interfaz TUI interactiva para el ecosistema de 11 Agentes (Guía 2K/Mes) + Comité 7 Agentes en MT5."""

    def __init__(self) -> None:
        self.console = Console()
        self.engine = get_shared_mt5_engine(auto_connect=True)
        self.llm: LLMManager = get_llm_manager()
        acc = self.engine.get_account_summary()
        self.guide_cfg = load_guide_config(acc.get("balance"), acc.get("equity"))
        self.risk_pct: float = float(self.guide_cfg.get("risk_per_trade_pct", 0.5))
        self.min_rr: float = float(self.guide_cfg.get("min_reward_risk", 1.25))
        self.primary_timeframe: str = "M5 (ORB + VWAP + EMA300) & M15/H1/H4"
        # Iniciar listener bidireccional de Telegram en segundo plano
        get_telegram_listener(self.engine).start()
        self.committee = MultiAgentTradingCommittee(
            engine=self.engine,
            llm=self.llm,
            risk_pct=self.risk_pct,
            min_rr=self.min_rr,
        )
        self.eleven_suite = ElevenAgentsSuite(engine=self.engine, llm=self.llm)

    def _sync_committee_params(self) -> None:
        self.committee.risk_pct = self.risk_pct
        self.committee.min_rr = self.min_rr

    # ------------------------------------------------------------------
    # Cabecera en Tiempo Real (Estado MT5, Cuenta, P&L y Configuración Guía 2K)
    # ------------------------------------------------------------------

    def render_header(self) -> Panel:
        acc = self.engine.get_account_summary()
        open_positions = self.engine.get_open_positions() if acc.get("connected") else []
        self.guide_cfg = load_guide_config(acc.get("balance"), acc.get("equity"))
        watchlist = self.engine.get_watchlist()

        title_text = Text.assemble(
            ("🏛️  SUPERMETATRADER · TRADER MAESTRO SUPREMO (11 + 7 AGENTES) ", f"bold {BRIGHT}"),
            ("× MT5 LIVE", f"bold {CYAN}"),
        )

        grid = Table.grid(expand=True, padding=(0, 2))
        grid.add_column(justify="left", ratio=1)
        grid.add_column(justify="center", ratio=1)
        grid.add_column(justify="right", ratio=1)

        if acc.get("connected"):
            status_badge = Text.assemble(("● CONECTADO ", f"bold {GREEN}"), (f"{acc['server']}", TEXT))
            acct_line = Text.assemble(
                ("Cuenta: ", MUTED),
                (f"#{acc['login']} ", f"bold {CYAN}"),
                (f"({acc['margin_mode']} · 1:{acc['leverage']})", MUTED),
            )
            pnl = acc["profit"]
            pnl_color = GREEN if pnl >= 0 else RED
            fin_line = Text.assemble(
                ("Balance: ", MUTED),
                (f"${acc['balance']:,.2f}  ", f"bold {BRIGHT}"),
                ("Equidad: ", MUTED),
                (f"${acc['equity']:,.2f}  ", f"bold {CYAN}"),
                ("P&L Flotante: ", MUTED),
                (f"${pnl:+,.2f}", f"bold {pnl_color}"),
            )
        else:
            status_badge = Text("● DESCONECTADO DE MT5", style=f"bold {RED}")
            acct_line = Text("Verifica terminal64.exe", style=YELLOW)
            fin_line = Text("Balance: N/A | Equidad: N/A", style=MUTED)

        if self.llm.get_api_key():
            ai_line = Text.assemble(
                ("Motor IA: ", MUTED),
                (f"{self.llm.provider.upper()} ", f"bold {GREEN}"),
                ("· Modelo: ", MUTED),
                (f"{self.llm.get_model_display_label()}", f"bold {CYAN}"),
            )
        else:
            ai_line = Text.assemble(
                ("Motor: ", MUTED),
                ("AUTÓNOMO QUANT ", f"bold {GREEN}"),
                ("· ", MUTED),
                ("10,000x Simulador", f"bold {CYAN}"),
            )
        bal_for_plan = float(acc.get("balance") or self.guide_cfg.get("starting_balance_usd") or 50.0)
        eq_for_plan = float(acc.get("equity") or bal_for_plan)
        r_plan = get_learning_engine().compute_dynamic_risk_plan(bal_for_plan, eq_for_plan, self.guide_cfg)
        risk_display = (
            f"${r_plan['recommended_risk_usd']:,.2f} (Fijo)"
            if r_plan["use_fixed_usd_risk"]
            else f"{r_plan['effective_pct']:.1f}%=${r_plan['recommended_risk_usd']:,.2f}"
        )
        order_mode = str(self.guide_cfg.get("order_execution_type", "LIMIT")).upper()
        sched_short = "24/5" if self.guide_cfg.get("allow_24_5_killzones", False) else "Killzones"
        risk_line = Text.assemble(
            ("Modo: ", MUTED),
            (f"{order_mode}/{sched_short}  ", f"bold {CYAN}"),
            ("Riesgo: ", MUTED),
            (f"{risk_display}  ", f"bold {YELLOW}"),
            ("Target: ", MUTED),
            (f"{self.guide_cfg.get('default_target_r', 2.0):.1f}R  ", f"bold {GREEN}"),
            ("Abiertas: ", MUTED),
            (f"{len(open_positions)}", f"bold {BRIGHT}"),
        )

        grid.add_row(status_badge, acct_line, ai_line)
        grid.add_row(fin_line, Text("v3.0 Escalonado · 0 ms LLM Pre-Trade", style=f"bold {GREEN}"), risk_line)

        return Panel(
            grid,
            title=title_text,
            subtitle=f"[dim]Activos en Observación ({len(watchlist)}): {', '.join(watchlist)}[/]",
            border_style=CYAN,
            box=box.HEAVY,
        )

    # ------------------------------------------------------------------
    # OPCIÓN 1: ⚡ MODO AUTÓNOMO 1-CLIC (Solo configuras $ por transacción)
    # ------------------------------------------------------------------

    def autonomous_one_click_guide_flow(self) -> None:
        acc = self.engine.get_account_summary()
        balance = float(acc.get("balance") or 15000.0)
        equity = float(acc.get("equity") or balance)
        cfg = load_guide_config(balance, equity)
        is_prop = str(cfg.get("account_mode", "PROP_FIRM")).upper() == "PROP_FIRM"
        current_usd = float(cfg.get("risk_per_trade_usd", 75.0))
        current_pct = float(cfg.get("risk_per_trade_pct", 0.5))
        plan_now = get_learning_engine().compute_dynamic_risk_plan(balance, equity, cfg)

        order_mode_now = str(cfg.get("order_execution_type", "MARKET")).upper()
        be_r_now = cfg.get("break_even_trigger_r")
        tr_now = bool(cfg.get("enable_trailing_stop", True))
        scaled_now = bool(cfg.get("enable_scaled_exits", True))
        open_win_now = bool(cfg.get("session_open_hours_only", True))
        be_desc = (
            f"Salidas Escalonadas 50% TP1 + BE Puro{' · Trailing M15' if tr_now else ''}"
            if scaled_now
            else (f"BE Puro +{float(be_r_now):.2f}R{' · Trailing' if tr_now else ''}" if be_r_now is not None else "Break-Even OFF")
        )
        sched_hint = (
            "Dual DST (Aperturas ORB + Lateral VWAP MR ADX<20)"
            if (open_win_now and bool(cfg.get("enable_range_strategy", True)))
            else ("Ventanas Post-Apertura DST Óptimas" if open_win_now else "Solo Killzones (Londres/NY/Tokio VNZ)")
        )

        wl_now = cfg.get("watchlist_symbols", WATCHLIST_SYMBOLS)
        self.console.print(
            Panel(
                f"[bold {GREEN}]⚡ SUPER METATRADER5 PRO v3.0-Quant-Scaled · {plan_now['capital_phase']}[/]\n"
                f"• Cuenta MT5 (`#{acc.get('login')}` · Slot: [cyan]{self.engine.get_active_slot()}[/]): Balance=[bold cyan]${balance:,.2f}[/] | Eq=[bold cyan]${equity:,.2f}[/] (Live: [bold]${min(balance, equity):,.2f}[/])\n"
                f"• Activos normalizados: [bold #2bd97c]{', '.join(wl_now)}[/]\n"
                f"• Gestión de Riesgo: [bold yellow]{plan_now['mode_label']}[/] | Horario: [bold]{sched_hint}[/]\n"
                f"• Candados Agente 07: [bold]0.50% FIJO | Máx {cfg.get('max_trades_per_day', 6)}/día | DLL -2.00% / {cfg.get('max_daily_losses', 3)} SLs | Suelo -8% | Margen <=35%[/]\n"
                f"• Ejecución: **{order_mode_now}** (0 ms LLM pre-trade · Auditoría IA Post-Ejecución) · **{be_desc}** · SL/TP Matemático 5 Casos.",
                title="[bold #22d3ee]MODO AUTÓNOMO PROP FIRM / MULTI-INSTANCIA v3.0[/]",
                border_style=GREEN,
            )
        )

        fixed_risk_arg: Optional[float] = None
        if is_prop:
            self.console.print(
                f"[bold cyan]🔒 Modo Prop Firm Activo: Riesgo fijado en 0.50% sobre capital vivo (${plan_now['recommended_risk_usd']:.2f} USD).[/]"
            )
        else:
            sizing_choice = questionary.select(
                "¿Cómo deseas gestionar el tamaño de inversión en tu cuenta personal?",
                choices=[
                    f"a) 📈 Porcentaje Dinámico (% sobre capital vivo) [Actual: {current_pct:.2f}%]",
                    f"b) 💵 Monto Fijo en Dólares ($ por operación) [Actual: ${current_usd:.2f}]",
                ],
            ).ask()
            if not sizing_choice:
                return

            use_fixed = sizing_choice.startswith("b)")
            if use_fixed:
                usd_input = questionary.text(
                    f"¿Cuánto dinero en Dólares ($) deseas arriesgar por operación? (Actual: ${current_usd:.2f}):",
                    default=f"{current_usd:.2f}",
                ).ask()
                if not usd_input:
                    return
                try:
                    risk_usd = max(0.50, float(usd_input.replace("$", "").replace(",", "").strip()))
                except ValueError:
                    risk_usd = current_usd
                cfg["risk_per_trade_usd"] = round(risk_usd, 2)
                cfg["use_fixed_usd_risk"] = True
                fixed_risk_arg = risk_usd
            else:
                pct_input = questionary.text(
                    f"Porcentaje (%) de capital vivo por operación (0.5 a 3.0%) [Actual: {current_pct:.2f}%]:",
                    default=f"{current_pct:.2f}",
                ).ask()
                if not pct_input:
                    return
                try:
                    pct_val = max(0.5, min(3.0, float(pct_input.replace("%", "").replace(",", "").strip())))
                except ValueError:
                    pct_val = current_pct
                cfg["risk_per_trade_pct"] = round(pct_val, 2)
                cfg["use_fixed_usd_risk"] = False

        mode_schedule = questionary.select(
            "¿En qué horario deseas que opere el Bot Maestro Supremo?",
            choices=[
                f"a) 🕒 {sched_hint} (Recomendado)",
                "b) 🔥 Operar Inmediatamente en Continuo 24/5 (Todos los días hábiles en MT5)",
            ],
        ).ask()
        if not mode_schedule:
            return

        only_kz = mode_schedule.startswith("a)")
        cfg["allow_24_5_killzones"] = (not only_kz)
        save_guide_config(cfg)

        automator = get_sentinel_automator()
        automator.run_autonomous_guide_11_agents_loop(
            risk_per_trade_usd=fixed_risk_arg,
            only_in_killzones=only_kz,
            cycle_seconds=45,
            console=self.console,
        )

    # ------------------------------------------------------------------
    # OPCIÓN 2: 🕰️ EJECUTAR SUITE DE 11 AGENTES + MÁQUINA DEL TIEMPO 10,000x
    # ------------------------------------------------------------------

    def render_eleven_agents_dashboard(self, res: Dict[str, Any]) -> None:
        sym = res["symbol"]
        cfg = res["config"]
        hit = res["selected_scanner_hit"]
        a02 = res["agent_02_news"]
        a03 = res["agent_03_entry"]
        a04 = res["agent_04_exit"]
        a05 = res["agent_05_timemachine"]
        a06 = res["agent_06_budget"]["orders"][0]
        a07 = res["agent_07_risk"]
        a08 = res["agent_08_broker"]
        a09 = res["agent_09_alerts"]
        a10 = res["agent_10_analyst"]
        a11 = res["agent_11_pelosi"]

        table = Table(
            title=f"[bold {BRIGHT}]🏛️  PANEL DE LOS 11 AGENTES OFICIALES (`day-trader-skill` · Guía 2K/Mes) · {sym} ({res['elapsed_ms']:.0f} ms)[/]",
            box=box.ROUNDED,
            border_style=CYAN,
            header_style=f"bold {CYAN}",
            expand=True,
            show_lines=True,
        )
        table.add_column("#", width=4, justify="center", style=f"bold {CYAN}")
        table.add_column("Agente / Skill Oficial", ratio=2, style=f"bold {BRIGHT}")
        table.add_column("Estado / Veredicto", width=22, justify="center")
        table.add_column("Datos Matemáticos y Salida en Vivo (MT5 Deriv)", ratio=4)

        be_cfg = res.get("config", {}).get("break_even_trigger_r")
        be_label = f"Auto Break-Even en +{be_cfg}R" if (be_cfg is not None and float(be_cfg) > 0) else "Break-Even OFF (Máx Esperanza)"
        a11_badge = f"{a11.get('dxy_bias', a11.get('ptr_filings_indexed', 0))}"

        rows_data = [
            (
                "01",
                "/trader-scanner\n(ORB 15m + VWAP + EMA300)",
                f"[bold {GREEN if hit['side']=='BUY' else RED}]{hit['side']} · Score {hit['score']}[/]",
                f"Setup: {hit['setup']} | Precio={hit['last_price']} | OR High={hit['or_high']} / Low={hit['or_low']} / Mid={hit['or_mid']}\n"
                f"Session VWAP={hit['vwap']} ({hit['price_vs_vwap']}) | EMA 300 M5={hit['ema_300']} ({hit['price_vs_ema300']}) | RVOL={hit['rvol']}x",
            ),
            (
                "02",
                "/trader-news\n(Catalizadores & RSS)",
                f"[bold {YELLOW if a02['high_impact_macro_warning'] else GREEN}]{'ALERTA MACRO' if a02['high_impact_macro_warning'] else 'ESTABLE'}[/]",
                a02["summary"],
            ),
            (
                "03",
                "/trader-entry\n(Gatillo M5 Vela a Vela)",
                f"[bold {GREEN if a03['status']=='TRIGGERED' else YELLOW}]{a03['status']}[/]",
                f"{a03['rule_description']} | Precio de entrada evaluado: {a03['entry']} ({a03['now_venezuela']} VNZ)",
            ),
            (
                "04",
                "/trader-exit\n(Stop, Target R y Flat-By)",
                f"[bold {CYAN}]R:R 1:{a04['reward_risk']}[/]",
                f"Stop Loss={a04['stop']} ({a04['stop_label']} · {a04['sl_pips']} pips) | "
                f"Take Profit={a04['target']} ({a04['target_label']}) | Cierre Horario Flat-By={a04['flat_by']} VNZ",
            ),
            (
                "05",
                "/trader-timemachine\n(Máquina del Tiempo 10,000x)",
                f"[bold {GREEN if a05['avg_r']>=0 else RED}]E[R] = {a05['avg_r']:+.3f}R[/]",
                f"{a05['replays']:,} sesiones simuladas (seed={a05['seed']}, spread={a05.get('spread_points_modeled', 0):.0f}pts) con {a05['m5_bars_analyzed']} barras M5:\n"
                f"P(TP)={a05['p_target_pct']}% | P(SL)={a05['p_stop_pct']}% | P(BE)={a05.get('p_be_pct', 0.0)}% | {a05['verdict_es']}",
            ),
            (
                "06",
                "/trader-budget\n(Lotaje por $ en Riesgo)",
                f"[bold {CYAN}]{a06['volume']:.2f} Lotes[/]",
                f"Presupuesto de riesgo configurado: ${a06['desired_risk_usd']:.2f} USD -> "
                f"Pérdida exacta en SL: ${a06['max_loss_usd']:.2f} | Ganancia en TP: +${a06['potential_profit_usd']:.2f}",
            ),
            (
                "07",
                "/trader-risk\n(Guardaespaldas Drawdown)",
                f"[bold {GREEN if a07['verdict']=='PASS' else RED}]{a07['verdict']}[/]",
                (
                    f"APROBADO (Fingerprint SHA-256: {a07['fingerprint']}). " + "; ".join(a07["info"])
                    if a07["verdict"] == "PASS"
                    else f"BLOQUEADO: {'; '.join(a07['reasons'])}"
                ),
            ),
            (
                "08",
                "/trader-broker\n(Ticket MT5 & order_check)",
                f"[bold {GREEN if a08['mt5_order_check_valid'] else RED}]{'READY (OK)' if a08['mt5_order_check_valid'] else 'RECHAZADO'}[/]",
                f"Pre-validación servidor Deriv / MT5 `mt5.order_check()`: retcode={a08['mt5_order_check_retcode']} "
                f"({a08['mt5_order_check_comment']}) | Margen Requerido=${a08['margin_required_usd']:,.2f}",
            ),
            (
                "09",
                "/trader-alerts\n(Gestión & Limpieza Macro)",
                f"[bold {GREEN}]ACTIVO[/]",
                f"Vigilando {a09['open_positions_monitored']} posición(es) abierta(s) | {be_label} | Cierre Horario a las {a09['flat_by_time']} VNZ",
            ),
            (
                "10",
                "/trader-analyst\n(Esperanza & Escalado)",
                f"[bold {CYAN}]P={a10['gamblers_ruin_survival_prob_pct']}%[/]",
                f"{a10['executive_synthesis']}",
            ),
            (
                "11",
                "/trader-pelosi\n(Fuerza Forex DXY / Flujo)",
                f"[bold {GREEN}]{a11_badge}[/]",
                f"{a11['summary']}",
            ),
        ]

        for num, name, status_markup, detail in rows_data:
            table.add_row(num, name, Text.from_markup(status_markup), Text(detail, style=TEXT))

        self.console.print(table)

        # Panel destacado de la Máquina del Tiempo (10,000 simulaciones)
        self.console.print(
            Panel(
                f"🕰️  [bold {CYAN}]RESULTADO DE LA MÁQUINA DEL TIEMPO (`/trader-timemachine` · 10,000 REPLAYS MONTE CARLO)[/]\n"
                f"• Activo: [bold]{sym}[/] ({a04['side']}) | Entrada: [bold]{a04['entry']}[/] | Stop: [bold {RED}]{a04['stop']}[/] | Target: [bold {GREEN}]{a04['target']}[/] (R:R 1:{a04['reward_risk']})\n"
                f"• Probabilidad de tocar Take Profit primero: [bold {GREEN}]{a05['p_target_pct']}%[/] | "
                f"Probabilidad de tocar Stop Loss primero: [bold {RED}]{a05['p_stop_pct']}%[/] | "
                f"Cierre por hora ({a04['flat_by']}): [bold yellow]{a05['p_neither_pct']}%[/]\n"
                f"• Sesiones que terminan en verde: [bold {GREEN}]{a05['p_green_pct']}%[/] | "
                f"Esperanza Matemática Promedio: [bold {GREEN if a05['avg_r']>=0 else RED}]{a05['avg_r']:+.3f}R[/] "
                f"(P10={a05['p10_r']:+.2f}R · Mediana={a05['median_r']:+.2f}R · P90={a05['p90_r']:+.2f}R)\n"
                f"• Veredicto Estadístico: [bold]{a05['verdict_es']}[/]",
                border_style=GREEN if a05["avg_r"] >= 0 else YELLOW,
                box=box.DOUBLE,
            )
        )

    def run_eleven_agents_interactive_flow(self) -> None:
        acc = self.engine.get_account_summary()
        cfg = load_guide_config(acc.get("balance"), acc.get("equity"))
        symbols = ["🔍 ESCANEAR TODOS Y ELEGIR EL MEJOR AUTOMÁTICAMENTE"] + self.engine.get_watchlist()

        choice = questionary.select(
            "Selecciona un activo o deja que el Agente 01 (/trader-scanner) y la Máquina del Tiempo elijan el mejor:",
            choices=symbols,
        ).ask()
        if not choice:
            return

        target_sym = None if choice.startswith("🔍") else choice
        with self.console.status(
            "[bold cyan]Ejecutando los 11 Agentes (`day-trader-skill`) + 10,000 simulaciones en la Máquina del Tiempo...[/]",
            spinner="dots",
        ):
            diag_fixed_usd = (
                float(cfg.get("risk_per_trade_usd", 1.0))
                if cfg.get("use_fixed_usd_risk", False)
                else None
            )
            res = self.eleven_suite.run_full_11_agents_pipeline(
                target_symbol=target_sym,
                risk_per_trade_usd=diag_fixed_usd,
                auto_execute=False,
                fetch_live_news=True,
                use_ai_synthesis=False,
            )

        self.render_eleven_agents_dashboard(res)

        risk_doc = res["agent_07_risk"]
        order_doc = res["agent_06_budget"]["orders"][0]
        sym = res["symbol"]

        if risk_doc["verdict"] != "PASS":
            self.console.print(
                f"[bold {RED}]🛑 El Agente 07 (/trader-risk) bloqueó la orden: {'; '.join(risk_doc['reasons'])}[/]"
            )
            return

        action = questionary.select(
            f"El Agente 07 (/trader-risk) dio PASS para {sym}. ¿Deseas enviar esta orden a MetaTrader 5?",
            choices=[
                f"🚀 Ejecutar {order_doc['side']} {order_doc['volume']:.2f} Lotes en {sym} (Riesgo SL=${order_doc['max_loss_usd']:.2f} | TP=+${order_doc['potential_profit_usd']:.2f})",
                "❌ No enviar orden ahora (Volver al menú)",
            ],
        ).ask()

        if action and action.startswith("🚀"):
            broker_res = self.eleven_suite.agent_08_broker.run(
                res["agent_06_budget"],
                risk_doc,
                self.engine,
                auto_execute=True,
            )
            if broker_res.get("executed"):
                fill_px = broker_res.get("fill_price") or broker_res.get("quoted_price") or order_doc["entry"]
                self.console.print(
                    Panel(
                        f"[bold {GREEN}]✓ ORDEN EJECUTADA EN METATRADER 5 (VÍA AGENTE 08 CON SNAPSHOT)[/]\n"
                        f"• Ticket: #{broker_res['order_ticket']} | {sym} {order_doc['side']} {broker_res['volume']} Lotes @ {fill_px}\n"
                        f"• Stop Loss: {order_doc['sl']} | Take Profit: {order_doc['tp']}",
                        border_style=GREEN,
                    )
                )
            else:
                err_c = broker_res.get("execution_comment") or broker_res.get("mt5_order_check_comment") or "Rechazado"
                err_rc = broker_res.get("mt5_order_check_retcode")
                self.console.print(
                    Panel(
                        f"[bold {RED}]✗ ORDEN NO EJECUTADA POR EL SERVIDOR MT5[/]\n"
                        f"• Respuesta: {err_c} (retcode={err_rc})",
                        border_style=RED,
                    )
                )

    # ------------------------------------------------------------------
    # OPCIÓN 3: 🧮 SIMULADOR MATEMÁTICO DE CASAS DE FONDEO (GUÍA 2K/MES)
    # ------------------------------------------------------------------

    def prop_firm_simulator_flow(self) -> None:
        acc = self.engine.get_account_summary()
        bal = float(acc.get("balance") or 200.0)

        preset_choice = questionary.select(
            "Selecciona el perfil de Cuenta de Fondeo o Cuenta Propia para simular 10,000 cuentas (Monte Carlo):",
            choices=[
                "a) 🏆 For Traders Classic 15K (2-Step - Fase 1 +8% $1,200 / DD -8% $1,200 / DLL -4% $600 / Riesgo 0.50%)",
                "b) 🌍 For Traders Classic 100K (2-Step - Fase 1 +8% $8,000 / DD -8% $8,000 / DLL -4% $4,000 / Riesgo 0.50%)",
                f"c) 💼 Tu Cuenta Actual MT5 ({self.engine.get_active_slot()} · Balance ${bal:,.2f})",
                "d) ✏️  Personalizar todos los parámetros manualmente",
            ],
        ).ask()
        if not preset_choice:
            return

        if preset_choice.startswith("a)"):
            target_g, dd_b, dll, risk_u = 1200.0, 1200.0, 600.0, 75.0
            title_name = "For Traders Classic 15K (Fase 1)"
        elif preset_choice.startswith("b)"):
            target_g, dd_b, dll, risk_u = 8000.0, 8000.0, 4000.0, 500.0
            title_name = "For Traders Classic 100K (Fase 1)"
        elif preset_choice.startswith("c)"):
            target_g = round(bal * 0.08, 2)
            dd_b = round(bal * 0.08, 2)
            dll = round(bal * 0.04, 2)
            risk_u = round(bal * 0.005, 2)
            title_name = f"Cuenta MT5 {self.engine.get_active_slot()} (${bal:,.2f})"
        else:
            target_g = float(questionary.text("Objetivo de Ganancia ($):", default="3000").ask() or 3000)
            dd_b = float(questionary.text("Drawdown Máximo ($):", default="2000").ask() or 2000)
            dll = float(questionary.text("Daily Loss Limit ($):", default="1200").ask() or 1200)
            risk_u = float(questionary.text("Riesgo por Operación ($):", default="250").ask() or 250)
            title_name = "Simulación Personalizada"

        mc = PropFirmExpectancyEngine.run_prop_firm_monte_carlo(
            profit_target_usd=target_g,
            max_drawdown_usd=dd_b,
            daily_loss_limit_usd=dll,
            risk_per_trade_usd=risk_u,
            reward_risk_ratio=2.0,
            win_rate_pct=40.0,
            n_simulations=10000,
        )

        self.console.print(
            Panel(
                f"[bold {CYAN}]📊 RESULTADOS MATEMÁTICOS ({mc['n_simulations']:,} CUENTAS SIMULADAS) · {title_name}[/]\n\n"
                f"1. [bold]Fórmula de la Ruina del Jugador (Pág. 16 de la Guía):[/]\n"
                f"   • Probabilidad pura por estructura ($P = B / (G + B)$ con Target ${target_g:,.2f} y Drawdown ${dd_b:,.2f}): "
                f"[bold {GREEN}]{mc['gamblers_ruin_random_walk_static_pct']}%[/]\n"
                f"   • Aproximación teórica con Trailing Intradía ($P \\approx e^{{-G/D}}$): "
                f"[bold {YELLOW}]{mc['intraday_trailing_random_walk_approx_pct']}%[/]\n\n"
                f"2. [bold]Tasa de Aprobación Simulada (10,000 cuentas con R:R 1:2, WinRate 40%, Riesgo ${risk_u:,.2f}/trade):[/]\n"
                f"   • Con [bold {GREEN}]Drawdown Estático[/] (la línea nunca sube): [bold {GREEN}]{mc['simulated_pass_rate_static_pct']}%[/] (Media: {mc['avg_days_to_pass_static']} días)\n"
                f"   • Con [bold {CYAN}]Drawdown Trailing EOD[/] (sube al cierre del día): [bold {CYAN}]{mc['simulated_pass_rate_trailing_eod_pct']}%[/] (Media: {mc['avg_days_to_pass_eod']} días)\n"
                f"   • Con [bold {RED}]Drawdown Trailing Intradía[/] (sube tick a tick): [bold {YELLOW}]{mc['simulated_pass_rate_intraday_pct']}%[/] (Media: {mc['avg_days_to_pass_intraday']} días)\n\n"
                f"3. [bold]Regla de Consistencia (50% con margen de seguridad del 3.3% -> 46.7% máx/día):[/]\n"
                f"   • Tope seguro de ganancia diaria para no invalidar el retiro: [bold yellow]${mc['daily_consistency_safe_cap_usd']:,.2f} / día[/]\n\n"
                f"4. [bold]Las 3 Fases del Dinero (Pág. 29 de la Guía):[/]\n"
                f"   • [bold]Fase 1 (Evaluación):[/] Ganar [bold]${mc['three_phases_plan']['phase_1_evaluation_target_usd']:,.2f}[/]\n"
                f"   • [bold]Fase 2 (Colchón + 1er Retiro):[/] Acumular [bold]${mc['three_phases_plan']['phase_2_buffer_plus_first_payout_usd']:,.2f}[/] antes de pedir el primer pago\n"
                f"   • [bold]Fase 3 (Retiros Siguientes):[/] Extraer [bold {GREEN}]${mc['three_phases_plan']['phase_3_recurring_payout_usd']:,.2f}[/] recurrentes manteniendo el colchón intacto.",
                title="[bold #2bd97c]MOTOR MATEMÁTICO ROBOTEDGE · CASAS DE FONDEO[/]",
                border_style=CYAN,
                box=box.DOUBLE,
            )
        )

    # ------------------------------------------------------------------
    # Panel Animado del Comité de 7 Agentes en Tiempo Real
    # ------------------------------------------------------------------

    @staticmethod
    def _build_live_roster_panel(symbol: str, agent_states: Dict[int, Dict[str, Any]]) -> Panel:
        table = Table(
            show_header=True,
            header_style=f"bold {CYAN}",
            box=box.SIMPLE_HEAD,
            expand=True,
            padding=(0, 1),
        )
        table.add_column("#", width=3, justify="center")
        table.add_column("Agente del Comité Institucional", ratio=2, no_wrap=True)
        table.add_column("Estado", width=16, no_wrap=True)
        table.add_column("Señal / Veredicto", width=20, no_wrap=True)
        table.add_column("Síntesis en Tiempo Real", ratio=3, overflow="ellipsis", no_wrap=True)

        for idx in range(1, 8):
            st = agent_states[idx]
            status = st["status"]
            out = st.get("output")

            if status == "done" and out is not None:
                sig_word = getattr(out, "decision", None) or getattr(out, "signal", "NEUTRAL")
                glyph, color = VERDICT_STYLE.get(sig_word, ("·", MUTED))
                conf = getattr(out, "confidence", 0.0)
                verdict_txt = Text.assemble((f"{glyph} {sig_word} ", f"bold {color}"), (f"({conf:.0f}%)", color))
                reason_clean = " ".join((getattr(out, "reasoning", "") or "").split())[:95]
                table.add_row(
                    Text(f"0{idx}", style=f"bold {GREEN}"),
                    Text(st["name"], style=f"bold {BRIGHT}"),
                    Text("✓ Completado", style=f"bold {GREEN}"),
                    verdict_txt,
                    Text(reason_clean, style=TEXT),
                )
            elif status == "working":
                table.add_row(
                    Text(f"0{idx}", style=f"bold {YELLOW}"),
                    Text(st["name"], style=f"bold {YELLOW}"),
                    Text("⋯ Analizando MT5", style=f"bold {YELLOW}"),
                    Text(f"[{symbol}]", style=CYAN),
                    Text("Procesando estructura OHLCV, ticks e inferencia LLM...", style=YELLOW),
                )
            else:
                table.add_row(
                    Text(f"0{idx}", style=MUTED),
                    Text(st["name"], style=MUTED),
                    Text("· En cola", style=MUTED),
                    Text("—", style=MUTED),
                    Text("Esperando turno en el pipeline...", style=MUTED),
                )

        return Panel(
            table,
            title=f"[bold {CYAN}]⚡ MESA DE ANÁLISIS MULTI-AGENTE EN VIVO · {symbol}[/]",
            border_style=CYAN,
            box=box.ROUNDED,
        )

    def render_committee_results(self, result: MultiAgentCommitteeResult) -> None:
        sym = result.symbol
        consensus_table = Table(
            title=f"[bold {BRIGHT}]📊 TABLA DE CONSENSO DEL COMITÉ MULTI-AGENTE · {sym} ({result.timestamp_utc})[/]",
            box=box.ROUNDED,
            border_style=CYAN,
            header_style=f"bold {CYAN}",
            expand=True,
            show_lines=True,
        )
        consensus_table.add_column("Agente", style=f"bold {BRIGHT}", ratio=2)
        consensus_table.add_column("Señal", justify="center", width=12, no_wrap=True)
        consensus_table.add_column("Conf.", justify="right", width=7, no_wrap=True)
        consensus_table.add_column("Niveles (S1/R1/Eq)", justify="center", ratio=2)
        consensus_table.add_column("Tesis Resumida", ratio=4)

        all_rows = [
            result.agent_1_smc,
            result.agent_2_mtf,
            result.agent_3_quant,
            result.agent_4_macro,
            result.agent_5_debate,
            result.agent_6_risk,
            result.agent_7_portfolio,
        ]

        for ag in all_rows:
            sig = getattr(ag, "signal", "NEUTRAL")
            glyph, col = VERDICT_STYLE.get(sig, ("–", YELLOW))
            sig_cell = Text(f"{glyph} {sig}", style=f"bold {col}")
            conf_cell = Text(f"{ag.confidence:.1f}%", style=f"bold {col}")
            kl = ag.key_levels
            lvl_str = f"S1:{kl.support_1} | R1:{kl.resistance_1}\nEq:{kl.equilibrium}"
            consensus_table.add_row(
                ag.agent_name,
                sig_cell,
                conf_cell,
                Text(lvl_str, style=CYAN),
                Text(ag.reasoning, style=TEXT),
            )

        self.console.print(consensus_table)

        deb = result.agent_5_debate
        debate_grid = Table.grid(expand=True, padding=(0, 2))
        debate_grid.add_column(ratio=1)
        debate_grid.add_column(ratio=1)
        debate_grid.add_row(
            Panel(
                Text(deb.bull_case, style=TEXT),
                title=f"[bold {GREEN}]🐂 TESIS ALCISTA MÁS FUERTE (BULL CASE)[/]",
                border_style=GREEN,
            ),
            Panel(
                Text(deb.bear_case, style=TEXT),
                title=f"[bold {RED}]🐻 TESIS BAJISTA / RIESGO DE TRAMPA (BEAR CASE)[/]",
                border_style=RED,
            ),
        )
        self.console.print(
            Panel(
                Group(
                    debate_grid,
                    Text.assemble(
                        ("\n⚠️  Alerta Anti-Fakeout: ", f"bold {YELLOW}"),
                        (deb.fakeout_trap_warning, TEXT),
                    ),
                ),
                title=f"[bold {CYAN}]⚖️  CONTRAPUNTO DIALÉCTICO (ESTILO TRADINGAGENTS) · {sym}[/]",
                border_style=CYAN,
                box=box.ROUNDED,
            )
        )

        rk = result.agent_6_risk
        pm = result.agent_7_portfolio

        risk_border = RED if rk.veto else GREEN
        risk_status = (
            f"[bold {RED}]🛑 VETO ACTIVO ({'; '.join(rk.veto_reasons)})[/]"
            if rk.veto
            else f"[bold {GREEN}]✅ FIRMA INSTITUCIONAL APROBADA (SIN VETO)[/]"
        )

        risk_table = Table.grid(expand=True, padding=(0, 3))
        risk_table.add_column(ratio=1)
        risk_table.add_column(ratio=1)
        risk_table.add_column(ratio=1)

        risk_table.add_row(
            Text.assemble(("Estado Risk Manager: ", MUTED), Text.from_markup(risk_status)),
            Text.assemble(("Lote Calculado: ", MUTED), (f"{rk.calculated_lots:.2f} Lotes", f"bold {CYAN}")),
            Text.assemble(("Capital en Riesgo: ", MUTED), (f"${rk.risk_usd:,.2f} ({rk.risk_pct:.2f}%)", f"bold {YELLOW}")),
        )
        risk_table.add_row(
            Text.assemble(("Dirección Evaluada: ", MUTED), (f"{rk.proposed_side} @ {rk.entry_price}", f"bold {BRIGHT}")),
            Text.assemble(("Stop Loss Técnico: ", MUTED), (f"{rk.stop_loss} ({rk.sl_pips:.1f} pips)", f"bold {RED}")),
            Text.assemble(("Spread en Vivo: ", MUTED), (f"{rk.spread_points} pts (Máx {rk.max_allowed_spread_points} pts)", TEXT)),
        )
        risk_table.add_row(
            Text.assemble(("Take Profit 1: ", MUTED), (f"{rk.take_profit_1} (+{rk.tp1_pips:.1f} pips · +${rk.potential_profit_tp1_usd:,.2f})", f"bold {GREEN}")),
            Text.assemble(("Take Profit 2: ", MUTED), (f"{rk.take_profit_2} (+{rk.tp2_pips:.1f} pips · +${rk.potential_profit_tp2_usd:,.2f})", f"bold {GREEN}")),
            Text.assemble(("Ratio Riesgo/Beneficio: ", MUTED), (f"TP1 1:{rk.rr_ratio_tp1:.2f} | TP2 1:{rk.rr_ratio_tp2:.2f}", f"bold {CYAN}")),
        )

        self.console.print(
            Panel(
                risk_table,
                title=f"[bold {BRIGHT}]🛡️  TARJETA DEL RISK MANAGER INSTITUCIONAL · {sym}[/]",
                border_style=risk_border,
                box=box.DOUBLE,
            )
        )

        dec_glyph, dec_col = VERDICT_STYLE.get(pm.decision, ("–", YELLOW))
        self.console.print(
            Panel(
                Group(
                    Text.assemble(
                        ("DECISIÓN EJECUTIVA FINAL: ", MUTED),
                        (f"{dec_glyph} {pm.decision} ", f"bold {dec_col}"),
                        (f"({pm.signal} · Confianza {pm.confidence:.1f}% · Score {pm.consensus_score:+.1f})", TEXT),
                    ),
                    Text.assemble(
                        ("Parámetros de Orden: ", MUTED),
                        (f"{pm.calculated_lots:.2f} Lotes {sym} @ {pm.entry_price} ", f"bold {CYAN}"),
                        (f"| SL: {pm.stop_loss} | TP1: {pm.take_profit_1} | TP2: {pm.take_profit_2}", TEXT),
                    ),
                    Text(f"\nJustificación: {pm.reasoning}", style=TEXT),
                ),
                title=f"[bold {dec_col}]🎯 DIRECTOR DE CARTERA Y EJECUCIÓN (PORTFOLIO MANAGER)[/]",
                border_style=dec_col,
                box=box.HEAVY,
            )
        )

    def analyze_single_pair_flow(self, symbol: Optional[str] = None, interactive: bool = True) -> MultiAgentCommitteeResult:
        symbols_available = self.engine.get_watchlist()
        if symbol is None:
            symbol = questionary.select(
                "Selecciona el símbolo derivado/CFD/Índice a analizar en tiempo real:",
                choices=symbols_available,
            ).ask()
            if not symbol:
                raise KeyboardInterrupt

        self._sync_committee_params()
        agent_names = [
            (1, self.committee.agent_1.name),
            (2, self.committee.agent_2.name),
            (3, self.committee.agent_3.name),
            (4, self.committee.agent_4.name),
            (5, self.committee.agent_5.name),
            (6, self.committee.agent_6.name),
            (7, self.committee.agent_7.name),
        ]
        states: Dict[int, Dict[str, Any]] = {
            idx: {"name": name, "status": "queued", "output": None}
            for idx, name in agent_names
        }

        with Live(self._build_live_roster_panel(symbol, states), console=self.console, refresh_per_second=8) as live:
            def _progress(idx: int, name: str, status: str, output: Any) -> None:
                states[idx]["status"] = status
                if output is not None:
                    states[idx]["output"] = output
                live.update(self._build_live_roster_panel(symbol, states))

            result = self.committee.run_cycle(symbol, on_agent_progress=_progress)

        self.render_committee_results(result)

        rk = result.agent_6_risk
        pm = result.agent_7_portfolio
        order_side = pm.decision if pm.decision in ("BUY", "SELL") else rk.proposed_side
        sim_req = self.engine.build_order_request(
            symbol=result.symbol,
            side=order_side,
            volume=rk.calculated_lots,
            sl=rk.stop_loss,
            tp=rk.take_profit_1,
        )
        check_res = self.engine.pre_validate_order(sim_req)
        chk_color = GREEN if check_res["valid"] else RED
        self.console.print(
            Panel(
                f"• Estado Pre-Validación `mt5.order_check()`: [bold {chk_color}]{'VÁLIDA' if check_res['valid'] else 'RECHAZADA'}[/] "
                f"(retcode={check_res['retcode']} · {check_res['comment']})\n"
                f"• Orden Preparada: [bold cyan]{order_side} {sim_req['volume']} Lotes {result.symbol}[/] @ {sim_req['price']} "
                f"| SL={sim_req['sl']} | TP={sim_req['tp']} | Margen Requerido=${check_res.get('margin', 0.0):,.2f}",
                title=f"[bold {CYAN}]🔍 PRE-VALIDACIÓN DEL SERVIDOR MT5 (mt5.order_check)[/]",
                border_style=chk_color,
            )
        )

        if not interactive:
            return result

        if rk.veto:
            self.console.print(
                f"[bold {RED}]⚠️  El Agente 6 (Risk Manager) ejerció su PODER DE VETO ABSOLUTO. "
                f"La ejecución en mercado está bloqueada por seguridad institucional.[/]"
            )
        else:
            exec_choices = [
                f"🚀 Ejecutar {order_side} {rk.calculated_lots:.2f} Lotes en {result.symbol} con TP1 ({rk.take_profit_1})",
                f"🎯 Ejecutar {order_side} {rk.calculated_lots:.2f} Lotes en {result.symbol} con TP2 ({rk.take_profit_2})",
                "❌ No enviar orden ahora (Volver al menú)",
            ]
            action = questionary.select(
                f"Decisión del Comité: {pm.decision} ({pm.confidence:.1f}%). ¿Deseas enviar la orden a MetaTrader 5?",
                choices=exec_choices,
            ).ask()

            if action and (action.startswith("🚀") or action.startswith("🎯")):
                chosen_tp = rk.take_profit_1 if action.startswith("🚀") else rk.take_profit_2
                exec_res = self.engine.execute_market_order(
                    symbol=result.symbol,
                    side=order_side,
                    volume=rk.calculated_lots,
                    sl=rk.stop_loss,
                    tp=chosen_tp,
                )
                if exec_res["executed"]:
                    self.console.print(
                        Panel(
                            f"[bold {GREEN}]✓ ORDEN EJECUTADA EN METATRADER 5 (ICMarketsSC-Demo)[/]\n"
                            f"• Ticket Orden: [bold cyan]#{exec_res['order_ticket']}[/] | Deal: #{exec_res['deal_ticket']}\n"
                            f"• Símbolo: {result.symbol} | Dirección: {order_side} | Volumen: {exec_res['volume']} Lotes\n"
                            f"• Precio Fill: {exec_res['price']} | SL: {rk.stop_loss} | TP: {chosen_tp}\n"
                            f"• Magic Number: {sim_req['magic']} | Comentario: {sim_req['comment']}",
                            border_style=GREEN,
                            box=box.DOUBLE,
                        )
                    )
                else:
                    self.console.print(
                        Panel(
                            f"[bold {RED}]✗ ORDEN NO EJECUTADA[/]\n"
                            f"• Etapa: {exec_res['stage']} | Retcode: {exec_res['retcode']} ({exec_res['comment']})",
                            border_style=RED,
                        )
                    )

        return result

    def multi_pair_scanner_flow(self) -> None:
        self._sync_committee_params()
        symbols_to_scan = self.engine.get_watchlist()
        self.console.print(
            Panel(
                f"[bold {CYAN}]🔄 ESCÁNER CUANTITATIVO MULTI-PAR EN VIVO[/]\n"
                f"Evaluando {len(symbols_to_scan)} activos (Forex, Metales e Índices) con el Comité de 7 Agentes...",
                border_style=CYAN,
            )
        )

        scan_results: List[MultiAgentCommitteeResult] = []
        for idx, sym in enumerate(symbols_to_scan, start=1):
            with self.console.status(
                f"[cyan][{idx}/{len(symbols_to_scan)}] Analizando {sym} (M15/H1/H4 + Comité IA)...[/]",
                spinner="dots",
            ):
                try:
                    res = self.committee.run_cycle(sym)
                    scan_results.append(res)
                except Exception as exc:
                    self.console.print(f"[red]Error analizando {sym}: {exc}[/]")

        if not scan_results:
            self.console.print("[red]No se pudieron obtener resultados del escáner.[/]")
            return

        scan_results.sort(
            key=lambda r: (
                not r.agent_6_risk.veto,
                r.agent_7_portfolio.decision in ("BUY", "SELL"),
                abs(r.agent_7_portfolio.consensus_score),
                r.agent_7_portfolio.confidence,
            ),
            reverse=True,
        )

        table = Table(
            title=f"[bold {BRIGHT}]🏆 RANKING DE OPORTUNIDADES MULTI-PAR EN TIEMPO REAL[/]",
            box=box.ROUNDED,
            border_style=CYAN,
            header_style=f"bold {CYAN}",
            expand=True,
        )
        table.add_column("Rank", justify="center", width=6)
        table.add_column("Símbolo", style=f"bold {CYAN}", width=10)
        table.add_column("Decisión PM", justify="center", width=13)
        table.add_column("Confianza", justify="right", width=10)
        table.add_column("Score Comité", justify="right", width=13)
        table.add_column("Lotes", justify="right", width=8)
        table.add_column("Entrada / SL / TP1", justify="center", width=32)
        table.add_column("R:R", justify="right", width=8)
        table.add_column("Estado Risk Manager", ratio=1)

        for rank, r in enumerate(scan_results, start=1):
            pm = r.agent_7_portfolio
            rk = r.agent_6_risk
            glyph, col = VERDICT_STYLE.get(pm.decision, ("–", YELLOW))
            risk_txt = (
                Text("✓ APROBADO", style=f"bold {GREEN}")
                if not rk.veto
                else Text(f"🛑 VETO: {rk.veto_reasons[0]}", style=RED)
            )
            table.add_row(
                f"#{rank}",
                r.symbol,
                Text(f"{glyph} {pm.decision}", style=f"bold {col}"),
                f"{pm.confidence:.1f}%",
                f"{pm.consensus_score:+.1f}",
                f"{rk.calculated_lots:.2f}",
                f"{rk.entry_price} / {rk.stop_loss} / {rk.take_profit_1}",
                f"1:{rk.rr_ratio_tp1:.2f}",
                risk_txt,
            )

        self.console.print(table)

        best = scan_results[0]
        self.console.print(
            Panel(
                f"🥇 [bold {GREEN}]Mejor Oportunidad Detectada:[/] [bold cyan]{best.symbol}[/] -> "
                f"[bold]{best.agent_7_portfolio.decision}[/] ({best.agent_7_portfolio.confidence:.1f}% confianza, "
                f"Score {best.agent_7_portfolio.consensus_score:+.1f}, R:R 1:{best.agent_6_risk.rr_ratio_tp1:.2f})",
                border_style=GREEN,
            )
        )

        inspect = questionary.confirm(
            f"¿Deseas abrir el informe detallado y tarjeta de ejecución de {best.symbol}?",
            default=True,
        ).ask()
        if inspect:
            self.render_committee_results(best)
            rk = best.agent_6_risk
            pm = best.agent_7_portfolio
            order_side = pm.decision if pm.decision in ("BUY", "SELL") else rk.proposed_side

            if rk.veto:
                self.console.print(
                    f"\n[bold {RED}]🛑 El Risk Manager tiene veto activo para {best.symbol}: {'; '.join(rk.veto_reasons)}[/]"
                )
            else:
                exec_action = questionary.select(
                    f"\n¿Deseas enviar la orden de {best.symbol} ({order_side} {rk.calculated_lots:.2f} lotes) a MetaTrader 5 ahora?",
                    choices=[
                        f"🚀 Ejecutar {order_side} {rk.calculated_lots:.2f} Lotes en {best.symbol} con TP1 ({rk.take_profit_1})",
                        f"🎯 Ejecutar {order_side} {rk.calculated_lots:.2f} Lotes en {best.symbol} con TP2 ({rk.take_profit_2})",
                        "❌ No enviar orden (Volver al menú principal)",
                    ],
                ).ask()

                if exec_action and (exec_action.startswith("🚀") or exec_action.startswith("🎯")):
                    chosen_tp = rk.take_profit_1 if exec_action.startswith("🚀") else rk.take_profit_2
                    exec_res = self.engine.execute_market_order(
                        symbol=best.symbol,
                        side=order_side,
                        volume=rk.calculated_lots,
                        sl=rk.stop_loss,
                        tp=chosen_tp,
                    )
                    if exec_res["executed"]:
                        self.console.print(
                            Panel(
                                f"[bold {GREEN}]✓ ORDEN EJECUTADA EN METATRADER 5 (ICMarketsSC-Demo)[/]\n"
                                f"• Ticket Orden: [bold cyan]#{exec_res['order_ticket']}[/] | Deal: #{exec_res['deal_ticket']}\n"
                                f"• Símbolo: {best.symbol} | Dirección: {order_side} | Volumen: {exec_res['volume']} Lotes\n"
                                f"• Precio Fill: {exec_res['price']} | SL: {rk.stop_loss} | TP: {chosen_tp}",
                                border_style=GREEN,
                                box=box.DOUBLE,
                            )
                        )
                    else:
                        self.console.print(
                            Panel(
                                f"[bold {RED}]✗ ORDEN NO EJECUTADA POR EL BROKER[/]\n"
                                f"• Motivo: {exec_res['comment']} (Código {exec_res['retcode']})\n"
                                f"• [yellow]Si el mercado está cerrado (fin de semana en Forex), el broker no acepta operaciones hasta la apertura del domingo.[/]",
                                border_style=RED,
                            )
                        )

    def manage_positions_flow(self) -> None:
        while True:
            positions = self.engine.get_open_positions()
            table = Table(
                title=f"[bold {CYAN}]🛡️  POSICIONES ABIERTAS EN METATRADER 5 ({len(positions)})[/]",
                box=box.ROUNDED,
                border_style=CYAN,
                expand=True,
            )
            table.add_column("Ticket", style=f"bold {CYAN}")
            table.add_column("Símbolo", style="bold")
            table.add_column("Lado", justify="center")
            table.add_column("Lotes", justify="right")
            table.add_column("Apertura", justify="right")
            table.add_column("Actual", justify="right")
            table.add_column("SL", justify="right")
            table.add_column("TP", justify="right")
            table.add_column("Múltiplo R", justify="right")
            table.add_column("Break-Even", justify="center")
            table.add_column("P&L ($)", justify="right")

            if not positions:
                self.console.print(
                    Panel("[dim]No hay posiciones abiertas actualmente en la cuenta MT5.[/]", border_style=MUTED)
                )
            else:
                for p in positions:
                    side_col = GREEN if p["side"] == "BUY" else RED
                    pnl_col = GREEN if p["profit"] >= 0 else RED
                    r_col = GREEN if p["r_multiple"] >= 1.0 else (YELLOW if p["r_multiple"] >= 0 else RED)
                    be_txt = Text("✓ PROTEGIDO", style=f"bold {GREEN}") if p["is_at_break_even"] else Text("Pendiente", style=MUTED)
                    table.add_row(
                        str(p["ticket"]),
                        p["symbol"],
                        Text(p["side"], style=f"bold {side_col}"),
                        f"{p['volume']:.2f}",
                        str(p["price_open"]),
                        str(p["price_current"]),
                        str(p["sl"]),
                        str(p["tp"]),
                        Text(f"{p['r_multiple']:+.2f}R", style=f"bold {r_col}"),
                        be_txt,
                        Text(f"${p['profit']:+,.2f}", style=f"bold {pnl_col}"),
                    )
                self.console.print(table)

            choice = questionary.select(
                "Gestión Activa de Posiciones en MT5:",
                choices=[
                    "a) 🛡️ Ejecutar Auto Break-Even (+1R) y Trailing Stop (+1.8R) ahora",
                    "b) 🔒 Mover una posición específica a Break-Even (Cero Pérdidas)",
                    "c) ❌ Cerrar una posición específica por Ticket",
                    "d) 🚨 CERRAR TODAS LAS POSICIONES ABIERTAS (Emergencia / Liquidación)",
                    "e) 🔄 Actualizar tabla en tiempo real",
                    "f) 🔙 Volver al Menú Principal",
                ],
            ).ask()

            if not choice or choice.startswith("f)"):
                break

            if choice.startswith("a)"):
                actions = self.engine.apply_break_even_and_trailing(trigger_r=1.0, enable_trailing=True)
                if actions:
                    for act in actions:
                        self.console.print(
                            f"[bold {GREEN}]✓ {act['action']}[/] en Ticket #{act['ticket']} ({act['symbol']} @ {act['r_multiple']}R) -> Nuevo SL: {act.get('new_sl')}"
                        )
                else:
                    self.console.print("[yellow]Ninguna posición abierta requería ajuste de Break-Even (+1R) en este instante.[/]")

            elif choice.startswith("b)") and positions:
                pos_choices = [
                    questionary.Choice(
                        title=f"#{p['ticket']} {p['symbol']} {p['side']} ({p['r_multiple']:+.2f}R | P&L: ${p['profit']:+,.2f})",
                        value=p,
                    )
                    for p in positions
                ]
                sel = questionary.select("Selecciona la posición para mover SL a Break-Even:", choices=pos_choices).ask()
                if sel:
                    specs = self.engine.get_symbol_specs(sel["symbol"])
                    buf = specs["pip_size"] * 0.5
                    new_sl = (sel["price_open"] + buf) if sel["side"] == "BUY" else (sel["price_open"] - buf)
                    res = self.engine.modify_position_sltp(sel["ticket"], sel["symbol"], new_sl, sel["tp"])
                    if res.get("ok"):
                        self.console.print(f"[bold {GREEN}]✓ Stop Loss movido a Break-Even ({res['new_sl']}) para Ticket #{sel['ticket']}.[/]")
                    else:
                        self.console.print(f"[bold {RED}]✗ No se pudo mover SL a BE (el precio actual debe estar a favor): {res}[/]")

            elif choice.startswith("c)") and positions:
                pos_choices = [
                    questionary.Choice(
                        title=f"#{p['ticket']} {p['symbol']} {p['side']} {p['volume']} Lotes (P&L: ${p['profit']:+,.2f})",
                        value=p["ticket"],
                    )
                    for p in positions
                ]
                ticket_to_close = questionary.select("Selecciona la posición a cerrar:", choices=pos_choices).ask()
                if ticket_to_close:
                    res = self.engine.close_position(ticket_to_close)
                    if res.get("ok"):
                        self.console.print(f"[bold {GREEN}]✓ Posición #{ticket_to_close} cerrada exitosamente.[/]")
                    else:
                        self.console.print(f"[bold {RED}]✗ Error al cerrar #{ticket_to_close}: {res}[/]")

            elif choice.startswith("d)") and positions:
                confirm = questionary.confirm(
                    f"¿Estás seguro de cerrar TODAS las {len(positions)} posiciones abiertas en MT5?",
                    default=False,
                ).ask()
                if confirm:
                    closed = self.engine.close_all_positions()
                    ok_cnt = sum(1 for c in closed if c.get("ok"))
                    self.console.print(f"[bold {GREEN}]✓ Se cerraron {ok_cnt}/{len(closed)} posiciones en MT5.[/]")

    def _show_learning_journal_flow(self, cfg: Dict[str, Any]) -> None:
        learn = get_learning_engine()
        sync_res = learn.sync_from_mt5(engine=self.engine, lookback_days=30)
        stats = learn.get_stats()
        ov = stats.get("overall", {})

        ov_pnl = float(ov.get("net_pnl_usd") if ov.get("net_pnl_usd") is not None else ov.get("total_pnl_usd", 0.0))
        cur_streak = int(stats.get("current_streak") if stats.get("current_streak") is not None else stats.get("recent_streak", 0))
        self.console.print()
        self.console.print(
            Panel(
                f"• Motor Autoaprendizaje Bayesiano: [{'bold ' + GREEN if cfg.get('enable_learning', True) else 'bold ' + RED}]"
                f"{'ACTIVO' if cfg.get('enable_learning', True) else 'PAUSADO'}[/]\n"
                f"• Trades Registrados (30d): [bold cyan]{ov.get('trades', 0)}[/] "
                f"(Nuevos sincronizados: {sync_res.get('new_trades_synced', 0)}) | "
                f"Win Rate: [bold]{ov.get('win_rate_pct', 0.0)}%[/] | "
                f"Promedio R: [bold yellow]{ov.get('avg_r', 0.0):+.2f}R[/] | "
                f"P&L Neto: [bold]{ov_pnl:+.2f} USD[/]\n"
                f"• High Water Mark (Pico): [bold cyan]${stats.get('high_water_mark_usd', 0.0):,.2f} USD[/] | "
                f"Racha Actual: [bold]{cur_streak:+d}[/]",
                title="[bold #22d3ee]🧠 DIARIO CUANTITATIVO & MOTOR DE AUTOAPRENDIZAJE BAYESIANO[/]",
                border_style=CYAN,
            )
        )

        by_sym = stats.get("by_symbol", {})
        if by_sym:
            tbl = Table(title="Rendimiento Bayesiano por Par (MT5 Real)", box=box.ROUNDED, border_style=CYAN)
            tbl.add_column("Par", style="bold cyan")
            tbl.add_column("Trades", justify="right")
            tbl.add_column("Win Rate Real", justify="right")
            tbl.add_column("Win Rate Bayes", justify="right")
            tbl.add_column("Avg R", justify="right")
            tbl.add_column("P&L Neto", justify="right")
            for s, d in sorted(by_sym.items()):
                sym_pnl = float(d.get("net_pnl_usd") if d.get("net_pnl_usd") is not None else d.get("total_pnl_usd", 0.0))
                tbl.add_row(
                    s,
                    str(d.get("trades", 0)),
                    f"{d.get('win_rate_pct', 0.0)}%",
                    f"{d.get('bayes_win_rate_pct', 50.0)}%",
                    f"{d.get('avg_r', 0.0):+.2f}R",
                    f"${sym_pnl:+.2f}",
                )
            self.console.print(tbl)

        action = questionary.select(
            "Acción del Motor de Autoaprendizaje:",
            choices=[
                f"{'🔴 Desactivar' if cfg.get('enable_learning', True) else '🟢 Activar'} Autoaprendizaje Bayesiano en Vivo",
                "🔙 Volver a Parámetros Pro",
            ],
        ).ask()
        if action and not action.startswith("🔙"):
            cfg["enable_learning"] = not bool(cfg.get("enable_learning", True))
            save_guide_config(cfg)
            self.console.print(
                f"[bold {GREEN}]✓ Autoaprendizaje Bayesiano {'ACTIVADO' if cfg['enable_learning'] else 'DESACTIVADO'}.[/]"
            )

    def configure_risk_params_flow(self) -> None:
        acc = self.engine.get_account_summary()
        balance = float(acc.get("balance") or 15000.0)
        equity = float(acc.get("equity") or balance)
        cfg = load_guide_config(balance, equity)

        while True:
            cur_be = float(cfg.get("break_even_trigger_r") or 1.0)
            cur_order_type = str(cfg.get("order_execution_type", "MARKET")).upper()
            cur_cooldown = int(cfg.get("cooldown_minutes_after_close", 30))
            allow_24_5 = bool(cfg.get("allow_24_5_killzones", False))
            open_win_only = bool(cfg.get("session_open_hours_only", True))
            learn_on = bool(cfg.get("enable_learning", True))
            plan_live = get_learning_engine().compute_dynamic_risk_plan(balance, equity, cfg)
            is_prop = str(cfg.get("account_mode", "PROP_FIRM")).upper() == "PROP_FIRM"
            active_slot = self.engine.get_active_slot() if hasattr(self.engine, "get_active_slot") else "FOR_TRADERS"

            sched_label = (
                "Continuo 24/5 (Días Hábiles)"
                if allow_24_5
                else ("Dual DST (Aperturas ORB + Lateral VWAP MR)" if open_win_only else "Solo Killzones Alta Liquidez")
            )

            self.console.print()
            self.console.print(
                Panel(
                    f"• Slot MT5 Activo: [bold cyan]{active_slot}[/] | Modalidad: [bold cyan]{'🏢 Prop Firm (Candados Final)' if is_prop else '👤 Cuenta Personal'}[/]\n"
                    f"• Riesgo Live: [bold yellow]{plan_live['mode_label']}[/] (HWM: ${plan_live['high_water_mark_usd']:,.2f})\n"
                    f"• Ejecución MT5: [bold cyan]{cur_order_type}[/] | Salidas: [bold green]Escalonado 50% TP1 + BE Puro (+{cur_be:.2f}R fallback) + Trail M15[/] | Cooldown: [bold]{cur_cooldown}m[/]\n"
                    f"• Candados Agente 07: [bold]0.50% FIJO | Máx {cfg.get('max_trades_per_day', 6)}/día | DLL -2.00% / {cfg.get('max_daily_losses', 3)} SLs | Suelo -8.0% | Margen <=35%[/]\n"
                    f"• Horario Ventanas de Entrada: [bold cyan]{sched_label}[/] | Autoaprendizaje: [bold]{'ACTIVO' if learn_on else 'OFF'}[/]",
                    title="[bold #22d3ee]🎛️  CONFIGURACIÓN SEGURA · SUPER METATRADER5 PRO[/]",
                    border_style=CYAN,
                )
            )

            choices = [
                f"1. 🛡️ Sensibilidad Break-Even+ (+1.0R ⇄ +0.8R) [Actual: +{cur_be:.1f}R]",
                f"2. 🔄 Cambiar Cuenta Vista / Slot MT5 (FOR_TRADERS ⇄ DERIV) [Actual: {active_slot}]",
                f"3. ⏸️ Pausar / Reanudar Entradas [{'PAUSADO' if cfg.get('bot_paused') else 'OPERANDO'}]",
                f"4. 📋 Tipo de Orden & Cooldown [Actual: {cur_order_type} / {cur_cooldown}m]",
                f"5. 🕒 Horario Ventana de Entradas [Actual: {sched_label}]",
                f"6. 🧠 Diario Cuantitativo & Autoaprendizaje Bayesiano [{'ON' if learn_on else 'OFF'}]",
                "7. 🎯 Fase Prop Firm (+8% Fase 1 / +5% Fase 2)" if is_prop else "7. 🏢 Activar Modo Prop Firm (For Traders 0.50%)",
                "8. 🔙 Guardar y Volver al Menú Principal",
            ]

            choice = questionary.select(
                "Selecciona una opción segura (los candados Final de Prop Firm están protegidos por código):",
                choices=choices,
            ).ask()

            if not choice or choice.startswith("8."):
                break

            if choice.startswith("1."):
                from telegram_notifier import _format_be_label, _next_be_value, _parse_be_value
                new_be_v = _next_be_value(_parse_be_value(cfg.get("break_even_trigger_r")))
                cfg = update_guide_config(lambda c: c.__setitem__("break_even_trigger_r", new_be_v))
                self.console.print(f"[bold {GREEN}]✓ Sensibilidad BE+ ajustada a {_format_be_label(new_be_v)}.[/]")
            elif choice.startswith("2."):
                sw = self.engine.switch_account_slot()
                cfg = load_guide_config(sw.get("balance"), sw.get("equity"))
                self.console.print(f"[bold {CYAN}]🔄 Slot activo: {sw.get('slot')} | {sw.get('message')}[/]")
            elif choice.startswith("3."):
                cfg = update_guide_config(lambda c: c.__setitem__("bot_paused", not bool(c.get("bot_paused", False))))
                self.console.print(f"[bold yellow]✓ Bot {'PAUSADO' if cfg['bot_paused'] else 'OPERANDO'}.[/]")
            elif choice.startswith("4."):
                ot_choice = questionary.select(
                    "Tipo de ejecución:",
                    choices=["MARKET", "LIMIT"],
                ).ask()
                if ot_choice:
                    cfg = update_guide_config(lambda c: c.__setitem__("order_execution_type", ot_choice))
            elif choice.startswith("5."):
                sch_choice = questionary.select(
                    "Horario operativo (solo afecta apertura de nuevos trades):",
                    choices=[
                        "a) Dual DST (Aperturas ORB + Lateral VWAP MR)",
                        "b) Todas las Killzones",
                        "c) Continuo 24/5",
                    ],
                ).ask()
                if sch_choice:
                    def _mut_tui_sched(c: Dict[str, Any]) -> None:
                        if sch_choice.startswith("a)"):
                            c["allow_24_5_killzones"] = False
                            c["session_open_hours_only"] = True
                        elif sch_choice.startswith("b)"):
                            c["allow_24_5_killzones"] = False
                            c["session_open_hours_only"] = False
                        else:
                            c["allow_24_5_killzones"] = True
                            c["session_open_hours_only"] = False
                    cfg = update_guide_config(_mut_tui_sched)
            elif choice.startswith("6."):
                self._show_learning_journal_flow(cfg)
            elif choice.startswith("7."):
                if is_prop:
                    ph_choice = questionary.select(
                        "Selecciona fase For Traders Classic:",
                        choices=["1 (Meta +8.0%)", "2 (Meta +5.0%)"],
                    ).ask()
                    if ph_choice:
                        ph = 1 if ph_choice.startswith("1") else 2
                        tgt_pct = 8.0 if ph == 1 else 5.0
                        def _mut_tui_ph(c: Dict[str, Any]) -> None:
                            c["prop_firm_phase"] = ph
                            c["profit_target_usd"] = round(float(c.get("starting_balance_usd", 15000.0)) * (tgt_pct / 100.0), 2)
                        cfg = update_guide_config(_mut_tui_ph)
                        self.console.print(f"[bold {GREEN}]✓ Fase {ph} activada (Meta +{tgt_pct:.1f}%).[/]")
                else:
                    update_guide_config(lambda c: c.__setitem__("account_mode", "PROP_FIRM"))
                    cfg = load_guide_config(balance, equity)
                    self.console.print(f"[bold {GREEN}]✓ Modo Prop Firm activado con candados v3.0 (0.50% FIJO / 6 trades / 3 SL).[/]")

        self.guide_cfg = cfg
        self._sync_committee_params()
        self.console.print(f"[bold {GREEN}]✓ Todos los parámetros guardados correctamente.[/]")

    # ------------------------------------------------------------------
    # Calendario Macroeconómico en Vivo y Detector de Régimen (Maestro)
    # ------------------------------------------------------------------

    def show_calendar_and_regime_flow(self) -> None:
        from economic_calendar import get_economic_calendar, get_regime_detector
        cal = get_economic_calendar()
        c_res = cal.check_now(force_refresh=True)
        upcoming = c_res.get("upcoming_events", [])

        cal_table = Table(
            title="[bold #22d3ee]📅 CALENDARIO MACROECONÓMICO EN VIVO (FOREXFACTORY · PRÓXIMAS 6H)[/]",
            box=box.ROUNDED,
            border_style=CYAN,
        )
        cal_table.add_column("Divisa", style="bold cyan", justify="center")
        cal_table.add_column("Evento de Alto Impacto", style=BRIGHT)
        cal_table.add_column("Tiempo", justify="right")
        cal_table.add_column("Pronóstico / Anterior", style=MUTED)

        if upcoming:
            for ev in upcoming:
                m = ev["minutes_to_event"]
                t_str = f"en {m:.0f} min" if m >= 0 else f"hace {abs(m):.0f} min"
                t_style = f"bold {RED}" if -20 <= m <= 20 else f"bold {YELLOW}"
                fp = f"{ev.get('forecast') or '-'} / {ev.get('previous') or '-'}"
                cal_table.add_row(ev["currency"], ev["event"], Text(t_str, style=t_style), fp)
        else:
            cal_table.add_row("-", "Sin eventos críticos en las próximas 6 horas (USD/EUR/GBP/JPY/CAD)", Text("DESPEJADO", style=f"bold {GREEN}"), "-")

        self.console.print()
        self.console.print(cal_table)
        if c_res.get("block_new_entries"):
            self.console.print(f"[bold {RED}]🚨 {c_res['block_reason']}[/]")
        else:
            self.console.print(f"[bold {GREEN}]✅ Ventana Macro Despejada (±20 min sin bloqueos).[/]")

        det = get_regime_detector()
        wl = self.engine.get_watchlist()
        reg_table = Table(
            title="\n[bold #22d3ee]🧠 DETECTOR DE RÉGIMEN DE MERCADO (M5 · ADX + ATR + BOLLINGER)[/]",
            box=box.ROUNDED,
            border_style=CYAN,
        )
        reg_table.add_column("Par", style="bold cyan")
        reg_table.add_column("Régimen Actual", style=BRIGHT)
        reg_table.add_column("ADX", justify="right")
        reg_table.add_column("ATR Rel.", justify="right")
        reg_table.add_column("Tamaño", justify="center")
        reg_table.add_column("Acción Recomendada", style=MUTED)

        for sym in wl:
            df = self.engine.get_ohlcv(sym, "M5", count=120)
            if df is not None and len(df) >= 30:
                r = det.detect(df, symbol=sym)
                mult_str = f"{r['size_multiplier']}x"
                m_color = GREEN if r["size_multiplier"] == 1.0 else (YELLOW if r["size_multiplier"] > 0 else RED)
                reg_table.add_row(
                    sym,
                    r["regime_es"],
                    f"{r['adx']:.1f}",
                    f"{r['atr_ratio']:.2f}x",
                    Text(mult_str, style=f"bold {m_color}"),
                    r["recommended_action"],
                )

        self.console.print(reg_table)

    # ------------------------------------------------------------------
    # Benchmark Walk-Forward Histórico Real (MT5 Deriv)
    # ------------------------------------------------------------------

    def run_walk_forward_backtest_flow(self) -> None:
        from backtest_engine import run_strategy_benchmark, print_benchmark_report

        acc = self.engine.get_account_summary()
        cfg = load_guide_config(acc.get("balance"), acc.get("equity"))
        bal = float(acc.get("balance") or 15000.0)
        risk_pct = float(cfg.get("risk_per_trade_pct", 0.5))

        with self.console.status(
            f"[bold cyan]Descargando velas M5/M15 reales de {acc.get('server', 'MT5')} y simulando Walk-Forward...[/]",
            spinner="dots",
        ):
            bench = run_strategy_benchmark(
                engine=self.engine,
                symbols=self.engine.get_watchlist(),
                initial_balance=bal,
                risk_pct=risk_pct,
            )
        self.console.print()
        print_benchmark_report(bench, self.console)

    # ------------------------------------------------------------------
    # Bucle Principal del Menú Interactivo TUI
    # ------------------------------------------------------------------

    def run_interactive_loop(self) -> None:
        while True:
            self.console.print()
            self.console.print(self.render_header())

            menu_choice = questionary.select(
                "Selecciona una operación en la Mesa Cuantitativa (Trader Maestro Supremo):",
                choices=[
                    "1. ⚡ ENCENDER BOT MAESTRO SUPREMO v3.0 (Autónomo 0 ms LLM: 11 Agentes + Escalonado + IA Post-Trade)",
                    "2. 📅 Ver Calendario Económico en Vivo (ForexFactory) y Régimen de Mercado (ADX/ATR)",
                    "3. 🚀 Analizar un Par con el Comité Institucional de 7 Agentes (SMC + Quant + Debate)",
                    "4. 🕰️ Ejecutar Diagnóstico Rápido de los 11 Agentes + Máquina del Tiempo (10,000x)",
                    "5. 🛡️ Gestionar Posiciones Abiertas en MT5 (Break-Even / Trailing / Cerrar Todo)",
                    "6. 🎛️ Parámetros Pro (Sensibilidad BE+, Cuenta Vista FT-15K/Deriv, Horario Dual DST)",
                    "7. 🔍 Ejecutar Auditoría Completa del Sistema (12 Pruebas de Integridad Prop Firm)",
                    "8. 📊 Benchmark Walk-Forward Histórico Real (MT5 Live · Validar Estrategia)",
                    "9. 🚪 Salir",
                ],
            ).ask()

            if not menu_choice or menu_choice.startswith("9."):
                self.console.print(f"\n[bold {CYAN}]Cerrando sesión de SUPERMETATRADER. ¡Buen trading![/]")
                break

            try:
                if menu_choice.startswith("1."):
                    self.autonomous_one_click_guide_flow()
                elif menu_choice.startswith("2."):
                    self.show_calendar_and_regime_flow()
                elif menu_choice.startswith("3."):
                    self.analyze_single_pair_flow(interactive=True)
                elif menu_choice.startswith("4."):
                    self.run_eleven_agents_interactive_flow()
                elif menu_choice.startswith("5."):
                    self.manage_positions_flow()
                elif menu_choice.startswith("6."):
                    self.configure_risk_params_flow()
                elif menu_choice.startswith("7."):
                    run_full_audit(self.console)
                elif menu_choice.startswith("8."):
                    self.run_walk_forward_backtest_flow()
            except KeyboardInterrupt:
                self.console.print("\n[yellow]Acción cancelada por el usuario.[/]")
            except Exception as exc:
                self.console.print(f"\n[bold {RED}]Error durante la operación: {exc}[/]")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="SUPERMETATRADER - Guía 2K/Mes (11 Agentes + Máquina del Tiempo 10,000x) × AI Hedge Fund para MT5"
    )
    parser.add_argument("--audit", action="store_true", help="Ejecutar la auditoría integral (11 Agentes + 7 Agentes + MT5) y salir")
    parser.add_argument("--sentinel", action="store_true", help="Iniciar directamente en Modo Autónomo Centinela")
    parser.add_argument("--auto-usd", type=float, help="Iniciar directamente el Bot Autónomo de 11 Agentes arriesgando este monto en $ por trade")
    parser.add_argument("--auto-pct", type=float, help="Iniciar directamente el Bot Autónomo con Auto-Compounding (%%) y Dual DST (ej. --auto-pct 2.0)")
    parser.add_argument("--symbol", type=str, help="Analizar un símbolo específico (ej. EURUSD, XAUUSD, US500) con los 11 Agentes")
    args = parser.parse_args()

    if args.audit:
        res = run_full_audit()
        sys.exit(0 if res.get("all_passed") else 1)

    tui = TradingDeskTUI()
    if args.auto_pct is not None:
        acc_now = tui.engine.get_account_summary()
        cfg_now = load_guide_config(acc_now.get("balance"), acc_now.get("equity"))
        is_prop_cli = str(cfg_now.get("account_mode", "PROP_FIRM")).upper() == "PROP_FIRM"
        target_risk_pct = 0.5 if is_prop_cli else round(float(args.auto_pct), 2)
        def _mut_cli_auto(c: Dict[str, Any]) -> None:
            c["use_fixed_usd_risk"] = False
            c["risk_per_trade_pct"] = target_risk_pct
            c["allow_24_5_killzones"] = False
            c["session_open_hours_only"] = True
            c["enable_range_strategy"] = True
            c["use_dynamic_dst_sessions"] = True
        update_guide_config(_mut_cli_auto)
        tui.console.print(tui.render_header())
        automator = get_sentinel_automator()
        automator.run_autonomous_guide_11_agents_loop(
            risk_per_trade_usd=None,
            only_in_killzones=True,
            cycle_seconds=45,
            console=tui.console,
        )
        return

    if args.auto_usd is not None:
        acc_now = tui.engine.get_account_summary()
        cfg_now = load_guide_config(acc_now.get("balance"), acc_now.get("equity"))
        is_prop_cli = str(cfg_now.get("account_mode", "PROP_FIRM")).upper() == "PROP_FIRM"
        tui.console.print(tui.render_header())
        automator = get_sentinel_automator()
        automator.run_autonomous_guide_11_agents_loop(
            risk_per_trade_usd=None if is_prop_cli else args.auto_usd,
            only_in_killzones=True,
            cycle_seconds=45,
            console=tui.console,
        )
        return

    if args.sentinel:
        tui.console.print(tui.render_header())
        automator = get_sentinel_automator()
        automator.run_sentinel_loop(tui.console)
        return

    if args.symbol:
        tui.console.print(tui.render_header())
        res = tui.eleven_suite.run_full_11_agents_pipeline(
            target_symbol=args.symbol,
            auto_execute=False,
            fetch_live_news=True,
            use_ai_synthesis=True,
        )
        tui.render_eleven_agents_dashboard(res)
        return

    tui.run_interactive_loop()


if __name__ == "__main__":
    main()
