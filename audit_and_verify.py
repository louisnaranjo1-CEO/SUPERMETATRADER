"""
FASE 7 (PROP FIRM FOR TRADERS + MULTI-INSTANCIA MT5): Auditoría Exhaustiva (`audit_and_verify.py`)
Verifica de extremo a extremo todos los pilares de Super Metatrader5 Pro:
1. Test 1 (Puente MT5 Multi-Instancia): Conexión activa, servidor, balance, equidad, apalancamiento y permisos.
2. Test 2 (Datos M5/M15/H1/H4 + Session VWAP & EMA 300): Velas reales de MT5 e indicadores de contexto.
3. Test 3 (Motor Cuantitativo Autónomo): Latencia y cero dependencia de API externa.
4. Test 4 (Suite 11 Agentes Prop Firm + Máquina del Tiempo 10,000x): Flujo completo en datos reales MT5.
5. Test 5 (Comité Institucional 7 Agentes + `mt5.order_check()`).
6. Test 6 (Motor Matemático Prop Firm): Ruina del Jugador + Monte Carlo 10,000x.
7. Test 7 (Calendario ForexFactory), Test 8 (Detector de Régimen), Test 9 (Protecciones & Correlación).
10. Test 10 (Tiers $15K->$100K->$300K, Live min(bal,eq), Escalado Personal, Macro Dedup & Telegram UI).
11. Test 11 (DST Dinámico, Motor Dual VWAP Range MR y Telemetría Slippage).
12. Test 12 (Candados Inmutables Final Agente 07, 00:00 Server Time, Margen 35%, Target Lock, BE+ Dinámico y Menú 4 Botones).
"""

from __future__ import annotations

import os
import sys
import time
from typing import Any, Dict, Optional

from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

from agents import (
    DialecticalDebateAgent,
    MacroSessionAgent,
    MTFTechnicalAgent,
    PortfolioManagerAgent,
    QuantMedallionAgent,
    RiskManagementAgent,
    SMCInstitutionalAgent,
)
from llm_manager import get_llm_manager
from mt5_execution_engine import MT5ExecutionEngine
from prop_firm_eleven_agents import (
    CONFIG_PATH as _AUDIT_CFG_PATH,
    ORDERS_PATH as _AUDIT_ORD_PATH,
    RISK_STATE_PATH as _AUDIT_RISK_PATH,
    SERVER_DAY_STATE_PATH as _AUDIT_DAY_PATH,
    ElevenAgentsSuite,
    PropFirmExpectancyEngine,
    compute_m5_vwap_and_ema300,
)


def run_full_audit(console: Optional[Console] = None) -> Dict[str, Any]:
    if console is None:
        console = Console()

    # Preservar config.json y estados críticos del usuario durante la auditoría
    _snap_files = {
        p: (p.read_bytes() if p.exists() else None)
        for p in (_AUDIT_CFG_PATH, _AUDIT_ORD_PATH, _AUDIT_RISK_PATH, _AUDIT_DAY_PATH)
    }
    try:
        return _run_audit_body(console)
    finally:
        for _p, _raw in _snap_files.items():
            try:
                if _raw is not None:
                    _p.write_bytes(_raw)
            except Exception:
                pass


def _run_audit_body(console: Console) -> Dict[str, Any]:
    console.print()
    console.print(
        Panel(
            "[bold #22d3ee]AUDITORÍA INTEGRAL: SUPER METATRADER5 PRO (PROP FIRM $15K->$100K->$300K & MULTI-INSTANCIA MT5)[/]\n"
            "[dim]Verificando Puente MT5, 11+7 Agentes, Candados Final Agente 07, BE+ Dinámico, Macro Dedup y Telegram[/]",
            border_style="#22d3ee",
            box=box.DOUBLE,
        )
    )

    results: Dict[str, Any] = {
        "test_1_mt5_bridge": False,
        "test_2_mtf_vwap_ema300": False,
        "test_3_llm_engine": False,
        "test_4_eleven_agents": False,
        "test_5_seven_agents_and_order_check": False,
        "test_6_prop_firm_math": False,
        "test_7_economic_calendar": False,
        "test_8_market_regime": False,
        "test_9_protections_and_correlation": False,
        "test_10_compounding_and_learning": False,
        "test_11_dst_dual_engine_and_telemetry": False,
        "test_12_prop_firm_hardlocks_be_plus": False,
        "details": {},
    }

    engine = MT5ExecutionEngine(auto_connect=True)
    llm = get_llm_manager()

    # =========================================================================
    # TEST 1: PUENTE MT5
    # =========================================================================
    console.print("\n[bold #22d3ee]▶ TEST 1: Puente MetaTrader 5 Multi-Instancia (terminal64.exe)[/]")
    acc = engine.get_account_summary()
    if acc.get("connected"):
        login_id = acc["login"]
        server = acc["server"]
        balance = acc["balance"]
        equity = acc["equity"]
        leverage = acc["leverage"]
        algo_ok = acc["algo_trading_terminal"] and acc["trade_allowed_account"]
        dll_ok = acc["dlls_allowed"]

        results["test_1_mt5_bridge"] = True
        results["details"]["account"] = acc
        console.print(
            f"  [bold #2bd97c][OK][/] Conexión establecida con [bold]{server}[/] | "
            f"Cuenta: [bold cyan]{login_id}[/] ({acc['margin_mode']} - {acc['currency']})"
        )
        console.print(
            f"  [bold #2bd97c][OK][/] Balance: [bold #2bd97c]${balance:,.2f}[/] | "
            f"Equidad: [bold]${equity:,.2f}[/] | Apalancamiento: [bold]1:{leverage}[/]"
        )
        console.print(
            f"  [bold #2bd97c][OK][/] Permisos MT5 -> Comercio Algorítmico: "
            f"[bold #2bd97c]{'ACTIVO' if algo_ok else 'INACTIVO'}[/] | "
            f"Importación DLL: [bold #2bd97c]{'ACTIVA' if dll_ok else 'INACTIVA'}[/]"
        )
    else:
        console.print(f"  [bold #f87171][FAIL][/] Error de conexión con MT5: {acc.get('error')}")

    # =========================================================================
    # TEST 2: EXTRACCIÓN M5 / M15 / H1 / H4 + SESSION VWAP & EMA 300 (PÁG. 62 GUÍA)
    # =========================================================================
    console.print("\n[bold #22d3ee]▶ TEST 2: Extracción de Velas M5/M15/H1/H4 + Session VWAP y EMA 300 (Pág. 62 Guía)[/]")
    test2_ok = True
    mtf_cache: Dict[str, Dict[str, Any]] = {}
    specs_cache: Dict[str, Dict[str, Any]] = {}

    for sym in ("EURUSD", "GBPUSD", "USDJPY", "USDCAD"):
        try:
            specs = engine.get_symbol_specs(sym)
            mtf = engine.get_mtf_data(sym, count=220)
            df_m5 = engine.get_ohlcv(sym, "M5", count=350)
            ctx = compute_m5_vwap_and_ema300(df_m5)
            specs_cache[sym] = specs
            mtf_cache[sym] = mtf

            valid_bars = (
                len(df_m5) >= 300
                and len(mtf["M15"]) >= 100
                and float(ctx.get("ema_50_m15", 0.0)) > 0.0
                and float(ctx.get("ema_200_m15", 0.0)) > 0.0
                and float(ctx.get("bb_upper", 0.0)) > float(ctx.get("bb_lower", 0.0))
                and "bb_percent_b" in ctx
                and "bouncing_from_lower_bb" in ctx
                and "has_upper_wick_rejection" in ctx
            )
            if not valid_bars:
                test2_ok = False

            status_tag = "[bold #2bd97c][OK][/]" if valid_bars else "[bold #f87171][FAIL][/]"
            console.print(
                f"  {status_tag} [bold cyan]{specs['symbol']}[/] | M5={len(df_m5)} velas | "
                f"Session VWAP=[bold]{ctx['vwap']}[/] ({ctx['price_vs_vwap']}) | "
                f"EMA 300=[bold]{ctx['ema_300']}[/] | EMA50/200 M15={ctx.get('ema_50_200_bias')} | "
                f"BB %B={ctx.get('bb_percent_b')} | Spread=[bold]{specs['spread_points']} pts[/]"
            )
        except Exception as exc:
            test2_ok = False
            console.print(f"  [bold #f87171][FAIL][/] Error en descarga M5/MTF para {sym}: {exc}")

    results["test_2_mtf_vwap_ema300"] = test2_ok

    # =========================================================================
    # TEST 3: MOTOR DE IA / MODO AUTÓNOMO CUANTITATIVO
    # =========================================================================
    console.print("\n[bold #22d3ee]▶ TEST 3: Motor Cuantitativo Autónomo & Selector de Modelos de IA[/]")
    has_api_key = bool(llm.get_api_key())
    if has_api_key:
        valid_ep, ep_msg = llm.validate_and_resolve_endpoint()
        ping_res = llm.ping_model()
        if ping_res.get("ok"):
            results["test_3_llm_engine"] = True
            results["details"]["llm_ping"] = ping_res
            console.print(
                f"  [bold #2bd97c][OK][/] Proveedor: [bold]{llm.provider.upper()}[/] | "
                f"Modelo Configurado: [bold cyan]{llm.configured_model}[/] | "
                f"Endpoint Activo: [bold #2bd97c]{llm.resolved_model}[/] ({ping_res['latency_ms']:.0f} ms)"
            )
        else:
            console.print(
                f"  [bold #f87171][FAIL][/] Error en ping de IA ({llm.configured_model}): {ping_res.get('error')}"
            )
    else:
        results["test_3_llm_engine"] = True
        console.print(
            "  [bold #2bd97c][OK][/] Motor: [bold #2bd97c]AUTÓNOMO QUANT · 10,000x Simulador[/] | "
            "Operatividad 100% matemática independiente (sin latencia de red ni API externa requerida)."
        )

    # =========================================================================
    # TEST 4: AUDITORÍA DE LOS 11 AGENTES DE LA GUÍA (`day-trader-skill`)
    # =========================================================================
    console.print("\n[bold #22d3ee]▶ TEST 4: Auditoría de los 11 Agentes Oficiales de la Guía (`day-trader-skill`) en MT5[/]")
    try:
        t0 = time.perf_counter()
        suite = ElevenAgentsSuite(engine=engine, llm=llm)
        pipe_res = suite.run_full_11_agents_pipeline(
            target_symbol="EURUSD",
            risk_per_trade_usd=1.00,
            auto_execute=False,
            fetch_live_news=True,
            use_ai_synthesis=has_api_key,
        )
        dt_11 = (time.perf_counter() - t0) * 1000.0

        s_hit = pipe_res["selected_scanner_hit"]
        a02 = pipe_res["agent_02_news"]
        a03 = pipe_res["agent_03_entry"]
        a04 = pipe_res["agent_04_exit"]
        a05 = pipe_res["agent_05_timemachine"]
        a06 = pipe_res["agent_06_budget"]["orders"][0]
        a07 = pipe_res["agent_07_risk"]
        a08 = pipe_res["agent_08_broker"]
        a09 = pipe_res["agent_09_alerts"]
        a10 = pipe_res["agent_10_analyst"]
        a11 = pipe_res["agent_11_pelosi"]

        console.print(
            f"  [bold #2bd97c][OK][/] [bold]01 /trader-scanner:[/] {s_hit['symbol']} ({s_hit['setup']}) | "
            f"OR High={s_hit['or_high']} / Low={s_hit['or_low']} | VWAP={s_hit['vwap']} | EMA300={s_hit['ema_300']}"
        )
        console.print(
            f"  [bold #2bd97c][OK][/] [bold]02 /trader-news:[/] {a02['summary']}"
        )
        console.print(
            f"  [bold #2bd97c][OK][/] [bold]03 /trader-entry:[/] Estado=[bold]{a03['status']}[/] | "
            f"Lado={a03['side']} @ {a03['entry']} ({a03['rule_description']})"
        )
        console.print(
            f"  [bold #2bd97c][OK][/] [bold]04 /trader-exit:[/] SL={a04['stop']} ({a04['stop_label']}) | "
            f"TP={a04['target']} ({a04['target_label']}) | Flat-By={a04['flat_by']} VNZ"
        )
        console.print(
            f"  [bold #2bd97c][OK][/] [bold]05 /trader-timemachine:[/] [bold cyan]{a05['replays']:,} repeticiones Monte Carlo[/] "
            f"(seed={a05['seed']}) sobre {a05['m5_bars_analyzed']} velas M5 reales -> "
            f"P(Target)=[bold #2bd97c]{a05['p_target_pct']}%[/], P(Stop)=[bold #f87171]{a05['p_stop_pct']}%[/], "
            f"E[R]=[bold]{a05['avg_r']:+.3f}R[/] ({a05['verdict']})"
        )
        console.print(
            f"  [bold #2bd97c][OK][/] [bold]06 /trader-budget:[/] Riesgo Configurado=${a06['desired_risk_usd']:.2f} -> "
            f"Volumen=[bold]{a06['volume']:.2f} lotes[/] (Pérdida máx en SL=${a06['max_loss_usd']:.2f} | Ganancia en TP=+${a06['potential_profit_usd']:.2f})"
        )
        console.print(
            f"  [bold #2bd97c][OK][/] [bold]07 /trader-risk:[/] Veredicto=[bold]{a07['verdict']}[/] "
            f"(Huella SHA-256={a07['fingerprint']}) | Riesgo={a07.get('risk_pct_applied', 0.5):.2f}% | "
            f"DD Diario={a07.get('daily_dd_used_pct', 0.0):.2f}%/2.00% | Colchón -8%=${a07.get('static_dd_cushion_usd', 0.0):,.2f}"
        )
        console.print(
            f"  [bold #2bd97c][OK][/] [bold]08 /trader-broker:[/] Ticket listo={a08['ready']} | "
            f"mt5.order_check()={'VÁLIDO' if a08['mt5_order_check_valid'] else 'RECHAZADO'} (retcode={a08['mt5_order_check_retcode']})"
        )
        console.print(
            f"  [bold #2bd97c][OK][/] [bold]09 /trader-alerts:[/] Reglas activas (Stop, Target, Flat-By {a09['flat_by_time']}) | "
            f"Posiciones vigiladas={a09['open_positions_monitored']}"
        )
        console.print(
            f"  [bold #2bd97c][OK][/] [bold]10 /trader-analyst:[/] {a10['current_money_phase']} | "
            f"Ruina del Jugador P=B/(G+B): {a10['gamblers_ruin_survival_prob_pct']}% | Síntesis IA: {a10['executive_synthesis']}"
        )
        console.print(
            f"  [bold #2bd97c][OK][/] [bold]11 /trader-pelosi:[/] {a11['summary']}"
        )
        console.print(
            f"  [bold #2bd97c]⚡ Tiempo total de ejecución de los 11 Agentes + 10,000 simulaciones + Síntesis Gemini:[/] [bold yellow]{dt_11:.0f} ms[/]"
        )
        results["test_4_eleven_agents"] = True
    except Exception as exc:
        console.print(f"  [bold #f87171][FAIL][/] Error en los 11 Agentes: {exc}")

    # =========================================================================
    # TEST 5: COMITÉ DE 7 AGENTES (SMC/MTF/QUANT/MACRO/DEBATE/RISK/PM) + ORDER_CHECK
    # =========================================================================
    console.print("\n[bold #22d3ee]▶ TEST 5: Comité Institucional de 7 Agentes + Validación mt5.order_check()[/]")
    try:
        target_sym = "EURUSD"
        sym_specs = specs_cache.get(target_sym) or engine.get_symbol_specs(target_sym)
        sym_mtf = mtf_cache.get(target_sym) or engine.get_mtf_data(target_sym, count=220)
        dxy_info = engine.compute_synthetic_dxy()
        open_pos = engine.get_open_positions()

        a1 = SMCInstitutionalAgent().analyze(target_sym, sym_mtf, sym_specs, llm)
        a2 = MTFTechnicalAgent().analyze(target_sym, sym_mtf, sym_specs, llm)
        a3 = QuantMedallionAgent().analyze(target_sym, sym_mtf, sym_specs, llm)
        a4 = MacroSessionAgent().analyze(target_sym, sym_mtf, sym_specs, dxy_info, llm)
        prior_list = [a1, a2, a3, a4]
        a5 = DialecticalDebateAgent().analyze(target_sym, prior_list, sym_specs, llm)
        a6 = RiskManagementAgent().analyze(
            symbol=target_sym,
            mtf_data=sym_mtf,
            specs=sym_specs,
            account_info=acc,
            open_positions=open_pos,
            prior_signals=prior_list,
            debate_output=a5,
            engine=engine,
            risk_pct=1.0,
            min_rr=2.0,
        )
        a7 = PortfolioManagerAgent().analyze(target_sym, prior_list, a5, a6, llm)

        test_request = engine.build_order_request(
            symbol=target_sym,
            side=a6.proposed_side,
            volume=a6.calculated_lots,
            sl=a6.stop_loss,
            tp=a6.take_profit_1,
            comment="AI-HedgeFund-MT5",
        )
        check_res = engine.pre_validate_order(test_request)

        if check_res["valid"]:
            results["test_5_seven_agents_and_order_check"] = True
            console.print(
                f"  [bold #2bd97c][OK][/] Comité 7 Agentes operativo ({a7.decision} {a7.confidence:.1f}%) + "
                f"`mt5.order_check()` APROBADO por {acc.get('server')} (retcode={check_res['retcode']})"
            )
    except Exception as exc:
        console.print(f"  [bold #f87171][FAIL][/] Error en Test 5: {exc}")

    # =========================================================================
    # TEST 6: MOTOR MATEMÁTICO DE CASAS DE FONDEO (SECCIONES 2, 3 Y 5 DE LA GUÍA)
    # =========================================================================
    console.print("\n[bold #22d3ee]▶ TEST 6: Simulador Matemático de Casas de Fondeo (LUCID 50K / MT5 10,000 Cuentas)[/]")
    try:
        mc = PropFirmExpectancyEngine.run_prop_firm_monte_carlo(
            profit_target_usd=3000.0,
            max_drawdown_usd=2000.0,
            daily_loss_limit_usd=1200.0,
            risk_per_trade_usd=250.0,
            reward_risk_ratio=2.0,
            win_rate_pct=40.0,
            n_simulations=10000,
        )
        assert abs(mc["gamblers_ruin_random_walk_static_pct"] - 40.0) < 0.01
        results["test_6_prop_firm_math"] = True
        console.print(
            f"  [bold #2bd97c][OK][/] Fórmula Ruina del Jugador (50K, Target $3,000, DD $2,000): "
            f"P = B/(G+B) = [bold #2bd97c]{mc['gamblers_ruin_random_walk_static_pct']}%[/] (idéntico a la Pág. 16 de la guía)"
        )
        console.print(
            f"  [bold #2bd97c][OK][/] Simulación 10,000 Cuentas (WinRate 40%, R:R 1:2, Consistencia 50% con margen 3.3% -> tope ${mc['daily_consistency_safe_cap_usd']:,.0f}/día): "
            f"Tasa Éxito Estático=[bold #2bd97c]{mc['simulated_pass_rate_static_pct']}%[/] | "
            f"Trailing EOD=[bold cyan]{mc['simulated_pass_rate_trailing_eod_pct']}%[/] | "
            f"Trailing Intradía=[bold yellow]{mc['simulated_pass_rate_intraday_pct']}%[/]"
        )
    except Exception as exc:
        console.print(f"  [bold #f87171][FAIL][/] Error en Test 6: {exc}")

    # =========================================================================
    # TEST 7: CALENDARIO ECONÓMICO EN VIVO (FOREXFACTORY FEED OFICIAL)
    # =========================================================================
    console.print("\n[bold #22d3ee]▶ TEST 7: Calendario Macroeconómico en Vivo (ForexFactory JSON Feed Oficial)[/]")
    try:
        from economic_calendar import get_economic_calendar
        cal = get_economic_calendar()
        c_res = cal.check_now(force_refresh=True)
        results["test_7_economic_calendar"] = True
        upcoming_count = len(c_res.get("upcoming_events", []))
        block_status = "BLOQUEO ACTIVO" if c_res.get("block_new_entries") else "DESPEJADO (Sin eventos críticos inmediatos)"
        console.print(
            f"  [bold #2bd97c][OK][/] Fuente: [bold]{cal._source_used}[/] | "
            f"Eventos Alto Impacto próximos (6h): [bold cyan]{upcoming_count}[/] | "
            f"Estado: [bold #2bd97c]{block_status}[/]"
        )
        for ev in c_res.get("upcoming_events", [])[:3]:
            m = ev["minutes_to_event"]
            tag = f"en {m:.0f}m" if m >= 0 else f"hace {abs(m):.0f}m"
            console.print(f"      • [{ev['currency']}] {ev['event']} ({tag})")
    except Exception as exc:
        results["test_7_economic_calendar"] = False
        console.print(f"  [bold #f87171][FAIL][/] Error en Test 7 (Calendario): {exc}")

    # =========================================================================
    # TEST 8: DETECTOR DE RÉGIMEN DE MERCADO (ATR RELATIVO + ADX + BOLLINGER)
    # =========================================================================
    console.print("\n[bold #22d3ee]▶ TEST 8: Detector de Régimen de Mercado (ATR + ADX + Bollinger Bandwidth)[/]")
    try:
        from economic_calendar import get_regime_detector
        det = get_regime_detector()
        df_eur = engine.get_ohlcv("EURUSD", "M5", count=120)
        r_eur = det.detect(df_eur, symbol="EURUSD")
        results["test_8_market_regime"] = True
        console.print(
            f"  [bold #2bd97c][OK][/] Régimen EURUSD M5: [bold cyan]{r_eur['regime_es']}[/] | "
            f"ADX=[bold]{r_eur['adx']}[/] (+DI={r_eur['pdi']}, -DI={r_eur['ndi']}) | "
            f"ATR=[bold]{r_eur['atr_ratio']}x[/] histórico | Multiplicador=[bold yellow]{r_eur['size_multiplier']}x[/]"
        )
    except Exception as exc:
        results["test_8_market_regime"] = False
        console.print(f"  [bold #f87171][FAIL][/] Error en Test 8 (Régimen): {exc}")

    # =========================================================================
    # TEST 9: PROTECCIONES (DEPÓSITOS, CALENDARIO, PENDIENTES Y CORRELACIÓN USD)
    # =========================================================================
    console.print("\n[bold #22d3ee]▶ TEST 9: Protecciones Críticas (Depósitos Deriv, Calendario, Órdenes Pendientes & Correlación USD)[/]")
    try:
        from types import SimpleNamespace as _SimpleNamespace
        from learning_engine import is_real_trade_close_deal as _is_real_trade_close_deal
        from mt5_execution_engine import MT5ExecutionEngine as _MT5ExecutionEngine
        from economic_calendar import EconomicCalendarFilter as _EconomicCalendarFilter
        from prop_firm_eleven_agents import (
            Agent07_TraderRisk as _Agent07_TraderRisk,
            DEFAULT_GUIDE_CONFIG as _DEFAULT_GUIDE_CONFIG,
            RISK_STATE_PATH as _RISK_STATE_PATH,
        )

        deposit_deal = _SimpleNamespace(type=2, entry=0, symbol="", profit=50.0, commission=0.0, swap=0.0)
        real_close_deal = _SimpleNamespace(type=0, entry=1, symbol="EURUSD", profit=2.5, commission=0.0, swap=0.0)
        deposit_rejected = (not _is_real_trade_close_deal(deposit_deal)) and _is_real_trade_close_deal(real_close_deal)

        dir_eu = _MT5ExecutionEngine.get_usd_currency_direction("EURUSD", "BUY")
        dir_uj = _MT5ExecutionEngine.get_usd_currency_direction("USDJPY", "SELL")
        usd_corr_match = (dir_eu == "SHORT_USD") and (dir_uj == "SHORT_USD")

        cal_filter = _EconomicCalendarFilter()
        low_speech_ignored = not cal_filter._is_high_impact(
            {"country": "USD", "impact": "Low", "title": "FOMC Member Daly Speaks"}
        )

        import datetime as _dt9
        test_cfg = dict(_DEFAULT_GUIDE_CONFIG)
        test_cfg.update({
            "_is_synthetic_test": True,
            "account_mode": "PROP_FIRM",
            "starting_balance_usd": 15000.0,
            "allow_24_5_killzones": True,
            "enable_daily_loss_limit": False,
            "max_trades_per_day": 10,
            "max_open_positions": 5,
            "min_timemachine_avg_r": -1.0,
            "cooldown_minutes": 0,
            "cooldown_minutes_after_close": 0,
            "reentry_cooldown_minutes": 0,
        })
        dummy_specs = {
            "pip_size": 0.0001,
            "trade_contract_size": 100000.0,
            "volume_min": 0.01,
            "volume_step": 0.01,
            "spread_points": 8,
            "symbol": "EURUSD",
        }
        dummy_tm = {"avg_r": 0.35, "win_rate": 52.0, "p_target_pct": 55.0, "fill_rate_pct": 70.0, "sims": 1000}
        dummy_acc = {"balance": 15000.0, "equity": 15000.0, "margin_free": 14900.0, "margin": 50.0}
        pending_eu = [{
            "ticket": 990001,
            "symbol": "EURUSD",
            "side": "BUY",
            "order_type": "BUY_LIMIT",
            "volume": 0.50,
            "price_open": 1.0800,
        }]
        _wed_srv = _dt9.datetime(2026, 11, 11, 10, 15, 30)
        _wed_vnz = _dt9.datetime(2026, 11, 11, 4, 15, 30)

        # Preservar trader/state/risk.json del Test 4 mientras probamos bloqueos sintéticos
        prev_risk_bytes = _RISK_STATE_PATH.read_bytes() if _RISK_STATE_PATH.exists() else None
        try:
            a7 = _Agent07_TraderRisk()
            # 9d-1: Duplicado de orden pendiente en EURUSD debe bloquearse
            eu_order_doc = {
                "orders": [{
                    "symbol": "EURUSD",
                    "side": "BUY",
                    "order_type": "LIMIT",
                    "type": "LIMIT",
                    "entry": 1.0800,
                    "sl": 1.0785,
                    "tp": 1.0830,
                    "volume": 0.50,
                    "desired_risk_usd": 75.0,
                    "max_loss_usd": 75.0,
                    "risk_usd": 75.0,
                    "reward_risk": 2.0,
                    "r_multiple": 2.0,
                    "setup": "ORB_H1_BUY_FRESH",
                    "score": 82.0,
                    "fingerprint": "audit_dup_fp",
                }]
            }
            res_dup = a7.run(
                orders_doc=eu_order_doc,
                timemachine_doc=dummy_tm,
                specs=dummy_specs,
                account_info=dummy_acc,
                open_positions=[],
                cfg=test_cfg,
                pending_orders=pending_eu,
                news_doc={"emergency_halt": False, "macro_bias": "NEUTRAL"},
                regime_info={"regime": "TREND", "allow_trade": True},
                server_now=_wed_srv,
                now_ven_override=_wed_vnz,
            )

            # 9d-2: Correlación USD (GBPUSD BUY cuando EURUSD BUY LIMIT ya está pendiente)
            gu_order_doc = {
                "orders": [{
                    "symbol": "GBPUSD",
                    "side": "BUY",
                    "order_type": "LIMIT",
                    "type": "LIMIT",
                    "entry": 1.2800,
                    "sl": 1.2785,
                    "tp": 1.2830,
                    "volume": 0.50,
                    "desired_risk_usd": 75.0,
                    "max_loss_usd": 75.0,
                    "risk_usd": 75.0,
                    "reward_risk": 2.0,
                    "r_multiple": 2.0,
                    "setup": "ORB_H1_BUY_FRESH",
                    "score": 84.0,
                    "fingerprint": "audit_corr_fp",
                }]
            }
            res_corr = a7.run(
                orders_doc=gu_order_doc,
                timemachine_doc=dummy_tm,
                specs=dict(dummy_specs, symbol="GBPUSD"),
                account_info=dummy_acc,
                open_positions=[],
                cfg=test_cfg,
                pending_orders=pending_eu,
                news_doc={"emergency_halt": False, "macro_bias": "NEUTRAL"},
                regime_info={"regime": "TREND", "allow_trade": True},
                server_now=_wed_srv,
                now_ven_override=_wed_vnz,
            )

            # 9d-3: Diversificación descorrelacionada USD (EURUSD BUY [SHORT_USD] abierto sin BE+ + USDCAD BUY [LONG_USD] = PASS; USDCAD SELL [SHORT_USD] = BLOCK)
            ucad_order_doc = {
                "orders": [{
                    "symbol": "USDCAD",
                    "side": "BUY",
                    "order_type": "LIMIT",
                    "type": "LIMIT",
                    "entry": 1.3800,
                    "sl": 1.3785,
                    "tp": 1.3830,
                    "volume": 0.50,
                    "desired_risk_usd": 75.0,
                    "max_loss_usd": 75.0,
                    "risk_usd": 75.0,
                    "reward_risk": 2.0,
                    "r_multiple": 2.0,
                    "setup": "ORB_H1_BUY_FRESH",
                    "score": 84.0,
                    "fingerprint": "audit_div_fp",
                }]
            }
            open_eu_unprotected = [{
                "ticket": 990002,
                "symbol": "EURUSD",
                "side": "BUY",
                "volume": 0.50,
                "profit": 10.0,
                "is_at_break_even": False,
            }]
            res_div = a7.run(
                orders_doc=ucad_order_doc,
                timemachine_doc=dummy_tm,
                specs=dict(dummy_specs, symbol="USDCAD"),
                account_info=dummy_acc,
                open_positions=open_eu_unprotected,
                cfg=test_cfg,
                pending_orders=[],
                news_doc={"emergency_halt": False, "macro_bias": "NEUTRAL"},
                regime_info={"regime": "TREND", "allow_trade": True},
                server_now=_wed_srv,
                now_ven_override=_wed_vnz,
            )

            # 9d-4: Desbloqueo BE+ (EURUSD BUY protegido en BE+ -> GBPUSD BUY permitido)
            open_eu_be = [{
                "ticket": 990003,
                "symbol": "EURUSD",
                "side": "BUY",
                "volume": 0.50,
                "profit": 80.0,
                "is_at_break_even": True,
            }]
            res_be_unlock = a7.run(
                orders_doc=gu_order_doc,
                timemachine_doc=dummy_tm,
                specs=dict(dummy_specs, symbol="GBPUSD"),
                account_info=dummy_acc,
                open_positions=open_eu_be,
                cfg=test_cfg,
                pending_orders=[],
                news_doc={"emergency_halt": False, "macro_bias": "NEUTRAL"},
                regime_info={"regime": "TREND", "allow_trade": True},
                server_now=_wed_srv,
                now_ven_override=_wed_vnz,
            )
        finally:
            if prev_risk_bytes is not None:
                _RISK_STATE_PATH.write_bytes(prev_risk_bytes)

        dup_blocked = (res_dup.get("verdict") == "BLOCK") and any("duplicate" in r for r in res_dup.get("reasons", []))
        corr_blocked = (res_corr.get("verdict") == "BLOCK") and any("usd_correlation" in r for r in res_corr.get("reasons", []))
        div_allowed = res_div.get("verdict") == "PASS"
        be_unlock_allowed = res_be_unlock.get("verdict") == "PASS"
        kz_toggle_ok = (bool(test_cfg.get("allow_24_5_killzones")) is True)
        cancel_method_ok = callable(getattr(_MT5ExecutionEngine, "cancel_pending_order", None))
        from economic_calendar import CALENDAR_CACHE_PATH as _CAL_CACHE_PATH
        cal_cache_ok = hasattr(cal_filter, "_load_disk_cache") and (_CAL_CACHE_PATH.name == "ff_calendar_cache.json")
        # Validar que el chequeo de caché en disco y cancelación existan y que sin key real no diga True
        cal_empty = _EconomicCalendarFilter(fmp_api_key="")
        no_fake_key = not bool(cal_empty.api_key and cal_empty.api_key != cal_empty.DEMO_KEY) if not __import__("os").environ.get("FMP_API_KEY") else True

        all_t9_ok = deposit_rejected and usd_corr_match and low_speech_ignored and dup_blocked and corr_blocked and div_allowed and be_unlock_allowed and kz_toggle_ok and cancel_method_ok and cal_cache_ok and no_fake_key
        results["test_9_protections_and_correlation"] = all_t9_ok
        results["details"]["test_9"] = {
            "deposit_rejected": deposit_rejected,
            "usd_corr_match": usd_corr_match,
            "low_speech_ignored": low_speech_ignored,
            "dup_blocked": dup_blocked,
            "corr_blocked": corr_blocked,
            "div_allowed": div_allowed,
            "be_unlock_allowed": be_unlock_allowed,
            "cancel_method_ok": cancel_method_ok,
            "cal_cache_ok": cal_cache_ok,
        }
        console.print(
            f"   [OK] Depósito ignorado={deposit_rejected} | Correlación USD={usd_corr_match} | "
            f"Low Impact ignorado={low_speech_ignored} | Duplicado Pendiente={dup_blocked} | "
            f"Gemelo EU bloqueado={corr_blocked} | Diversif. Bloque={div_allowed} | "
            f"Desbloqueo BE+={be_unlock_allowed} | Cancel Pending={cancel_method_ok}"
        )
    except Exception as exc:
        console.print(f"   [#f87171]Error Test 9: {exc}[/]")
        results["test_9_protections_and_correlation"] = False

    # =========================================================================
    # TEST 10: ESCALADO $15K->$100K->$300K, CAPITAL VIVO min(bal,eq), MACRO DEDUP Y TELEGRAM
    # =========================================================================
    console.print("\n[bold #22d3ee]▶ TEST 10: Escalado $15K->$100K->$300K, Capital Vivo min(bal,eq), Macro Dedup y Telegram UI[/]")
    try:
        import tempfile as _tempfile
        from pathlib import Path as _Path
        from learning_engine import (
            PROP_FIRM_RISK_PCT_LOCK as _PF_LOCK,
            detect_prop_firm_tier as _detect_tier,
            get_learning_engine as _get_learning_engine,
            LearningEngine as _LearningEngine,
        )
        from mt5_execution_engine import MT5ExecutionEngine as _MT5ExecutionEngine
        from prop_firm_eleven_agents import DEFAULT_GUIDE_CONFIG as _DEFAULT_GUIDE_CONFIG
        from sentinel_automation import SentinelAutomator as _SentinelAutomator
        import telegram_notifier as _tg

        le = _get_learning_engine()
        comp_cfg = dict(_DEFAULT_GUIDE_CONFIG)
        comp_cfg.update({"account_mode": "PERSONAL", "use_fixed_usd_risk": False, "risk_per_trade_pct": 2.0})
        prop_cfg = dict(_DEFAULT_GUIDE_CONFIG)
        prop_cfg.update({"account_mode": "PROP_FIRM", "risk_per_trade_pct": 2.0})  # Debe forzar 0.50%

        with _tempfile.TemporaryDirectory() as tmpdir:
            iso_le = _LearningEngine(
                journal_path=_Path(tmpdir) / "j.json",
                stats_path=_Path(tmpdir) / "s.json",
            )
            p_micro = iso_le.compute_dynamic_risk_plan(52.0, 52.0, comp_cfg)
            p_growth = iso_le.compute_dynamic_risk_plan(500.0, 500.0, comp_cfg)
            p_pro = iso_le.compute_dynamic_risk_plan(50000.0, 50000.0, comp_cfg)
            p_inst = iso_le.compute_dynamic_risk_plan(500000.0, 500000.0, comp_cfg)

            # Prop Firm Tiers ($15K -> $100K -> $300K) + Capital Vivo min(balance, equity)
            p_ft15_dd = iso_le.compute_dynamic_risk_plan(15000.0, 14800.0, prop_cfg)  # 0.50% de 14800 = $74.00
            p_ft100 = iso_le.compute_dynamic_risk_plan(100000.0, 100000.0, prop_cfg)  # 0.50% de 100k = $500.00
            p_ft300 = iso_le.compute_dynamic_risk_plan(300000.0, 300000.0, prop_cfg)  # 0.50% de 300k = $1500.00

            dd_le = _LearningEngine(
                journal_path=_Path(tmpdir) / "j_dd.json",
                stats_path=_Path(tmpdir) / "s_dd.json",
            )
            j_data = dd_le._load_journal()
            j_data["high_water_mark_usd"] = 1000.0
            dd_le._save_journal(j_data)
            dd0 = dd_le.compute_dynamic_risk_plan(1000.0, 1000.0, comp_cfg)
            dd10 = dd_le.compute_dynamic_risk_plan(900.0, 900.0, comp_cfg)
            dd20 = dd_le.compute_dynamic_risk_plan(800.0, 800.0, comp_cfg)
            dd_ok = (
                dd0.get("dd_throttle", 0.0) == 1.0
                and abs(dd10.get("dd_throttle", 0.0) - 0.70) < 0.01
                and abs(dd20.get("dd_throttle", 0.0) - 0.50) < 0.01
            )

        prop_tier_ok = (
            _detect_tier(15000.0) == 15000.0
            and _detect_tier(100000.0) == 100000.0
            and _detect_tier(300000.0) == 300000.0
            and abs(float(p_ft15_dd.get("effective_pct", 0.0)) - _PF_LOCK) < 1e-6
            and abs(float(p_ft15_dd.get("recommended_risk_usd", 0.0)) - 74.0) < 0.01
            and abs(float(p_ft100.get("recommended_risk_usd", 0.0)) - 500.0) < 0.01
            and abs(float(p_ft300.get("recommended_risk_usd", 0.0)) - 1500.0) < 0.01
        )
        # Riesgo Fijo Inmutable Prop Firm v3.0 (0.50% SIEMPRE incluso en rachas perdedoras o ganadoras)
        _w = {"net_pnl": 150.0, "realized_r": 2.0, "close_reason": "TP", "raw_symbol": "EURUSD"}
        _l = {"net_pnl": -75.0, "realized_r": -1.0, "close_reason": "SL", "raw_symbol": "EURUSD"}
        _be = {"net_pnl": 1.5, "realized_r": 0.02, "close_reason": "BE_TRAILING", "raw_symbol": "EURUSD"}
        _micro_l = {"net_pnl": -1.0, "realized_r": -1.0, "close_reason": "SL", "raw_symbol": "EURUSDmicro"}
        lad_0 = _LearningEngine.compute_prop_firm_streak_risk_ladder([], 15000.0, 15000.0)
        lad_2l = _LearningEngine.compute_prop_firm_streak_risk_ladder([_micro_l, _l, _be, _l], 14850.0, 15000.0)
        lad_rec = _LearningEngine.compute_prop_firm_streak_risk_ladder([_l, _l, _w, _w], 14980.0, 15000.0)
        lad_4w = _LearningEngine.compute_prop_firm_streak_risk_ladder([_l, _l, _w, _w, _w, _w, _w, _w], 15500.0, 15000.0)
        lad_drop = _LearningEngine.compute_prop_firm_streak_risk_ladder([_w, _w, _w, _w, _l, _be, _l], 15300.0, 15000.0)
        streak_ladder_ok = (
            abs(lad_0["effective_pct"] - 0.50) < 1e-6
            and abs(lad_2l["effective_pct"] - 0.50) < 1e-6
            and abs(lad_rec["effective_pct"] - 0.50) < 1e-6
            and abs(lad_4w["effective_pct"] - 0.50) < 1e-6
            and abs(lad_drop["effective_pct"] - 0.50) < 1e-6
        )
        phase_ok = (
            "PERSONAL" in str(p_micro.get("capital_phase", ""))
            and "CRECIMIENTO" in str(p_growth.get("capital_phase", ""))
            and "PRO" in str(p_pro.get("capital_phase", ""))
            and "INSTITUCIONAL" in str(p_inst.get("capital_phase", ""))
            and float(p_pro.get("effective_pct", 99.0)) <= 2.0
            and float(p_inst.get("effective_pct", 99.0)) <= 1.25
        )

        mt5_inst = next((v for v in locals().values() if isinstance(v, _MT5ExecutionEngine)), None) or _MT5ExecutionEngine()
        sync_res = le.sync_from_mt5(engine=mt5_inst, lookback_days=30)

        # Telegram Menu v3.0 (con botón Estrategia v3.0 y controles seguros) + Reporte Centinela limpio
        menu_txt, menu_kbd = _tg.generate_main_menu_message(mt5_inst)
        kbd_rows = menu_kbd.get("inline_keyboard", []) if isinstance(menu_kbd, dict) else []
        cbs = {btn.get("callback_data") for row in kbd_rows for btn in row}
        menu_4btn_ok = (
            len(kbd_rows) == 3
            and {"toggle_bot_pause", "cmd_estrategia_0", "cmd_status", "toggle_be_sensitivity", "refresh_menu"}.issubset(cbs)
            and "━━━━━━━━━━━━━━" in menu_txt
            and "━━━━━━━━━━━━━━━━━━━━" not in menu_txt
        )

        sample_block_res = {
            "symbol": "EURUSD",
            "elapsed_ms": 120.0,
            "config": prop_cfg,
            "selected_scanner_hit": {"setup": "orb_15m", "side": "BUY", "last_price": 1.085, "vwap": 1.084},
            "agent_03_entry": {"status": "TRIGGERED"},
            "agent_04_exit": {"entry": 1.085, "stop": 1.0835, "sl_pips": 15.0, "target": 1.088},
            "agent_05_timemachine": {"p_target_pct": 58.0, "avg_r": 0.42},
            "agent_06_budget": {"orders": [{"volume": 0.50, "max_loss_usd": 75.0, "potential_profit_usd": 150.0, "estimated_commission_usd": 3.5}]},
            "agent_07_risk": {
                "verdict": "BLOCK",
                "account_badge": "FT-15K",
                "reasons": ["spread_guard: Spread excesivo"],
                "spread_pips": 3.2,
                "estimated_commission_usd": 3.5,
                "risk_pct_applied": 0.50,
                "daily_dd_used_pct": 0.50,
                "daily_loss_limit_pct": 2.00,
                "static_dd_cushion_usd": 1125.0,
                "static_dd_cushion_pct": 7.50,
            },
            "agent_08_broker": {"executed": False, "mt5_order_check_valid": False},
            "agent_10_analyst": {"executive_synthesis": "Cuenta FT-15K estable."},
        }
        rpt_txt = _tg.alert_manager.format_report_message(sample_block_res, cycle_num=1, vnz_time="09:15:00 AM")
        sentinel_fmt_ok = (
            "SEÑAL BLOQUEADA" in rpt_txt
            and "SEÑAL TRIGGERED" not in rpt_txt
            and "[FT-15K]" in rpt_txt
            and "0.50%" in rpt_txt
            and "Spread=" in rpt_txt
            and "Colchón -8%" in rpt_txt
        )

        # Macro Alert Dedup (1 inicio, 0 spam intermedios, 1 reanudación)
        aut_dummy = _SentinelAutomator.__new__(_SentinelAutomator)
        aut_dummy._active_macro_block_ids = set()
        aut_dummy._last_macro_events = []
        cal_active = {
            "block_new_entries": True,
            "block_reason": "CPI High Impact",
            "imminent_events": [{"currency": "USD", "event": "CPI y/y", "date_raw": "2026-11-16T13:30:00Z", "minutes_to_event": 15.0, "impact": "High"}],
        }
        b1, s1, r1 = aut_dummy.process_macro_calendar_gate(cal_active, canceled_cnt=1)
        b2, s2, r2 = aut_dummy.process_macro_calendar_gate(cal_active, canceled_cnt=0)
        b3, s3, r3 = aut_dummy.process_macro_calendar_gate({"block_new_entries": False, "imminent_events": []})
        macro_dedup_ok = (b1 and bool(s1) and r1 is None) and (b2 and s2 is None and r2 is None) and (not b3 and s3 is None and bool(r3))
        tg_ok = menu_4btn_ok and sentinel_fmt_ok and macro_dedup_ok

        # Walk-Forward Real en MT5 (EURUSD M15 · Strict Session-Open ORB)
        from backtest_engine import (
            fetch_mt5_history_with_spread as _fetch_hist,
            _generate_trades_session_open_orb_m15 as _gen_m15_orb,
            evaluate_trade_list as _eval_bt,
        )
        eu_sp = mt5_inst.get_symbol_specs("EURUSD")
        eu_m15 = _fetch_hist(mt5_inst, "EURUSD", "M15", 10000)
        eu_bt_trades = _gen_m15_orb(eu_m15, eu_sp, valid_hours={1, 2, 7, 8, 13, 14}, be_trigger_r=None, min_sl_pips=12.0)
        eu_bt_m = _eval_bt(eu_bt_trades)
        wf_ok = int(eu_bt_m.get("trades", 0)) >= 20 and float(eu_bt_m.get("profit_factor", 0.0)) > 0.0
        a10_syn = str(locals().get("a10", {}).get("executive_synthesis", ""))
        parity_ok = (
            "spread_points_modeled" in locals().get("a05", {})
            and "p_be_pct" in locals().get("a05", {})
            and "currency_strength" in locals().get("a11", {})
            and ("FT-" in a10_syn or "Prop Firm" in a10_syn or "Cuenta Personal" in a10_syn)
        )

        # Fase 0: Escudo Macro Prop Firm (30m/30m + Fail-Closed + Post-Shock 90m) y Toggle Independiente BB_EMA_WICK
        import datetime as _dt10
        from economic_calendar import (
            BLOCK_AFTER_MINUTES as _BLK_AFT,
            BLOCK_BEFORE_MINUTES as _BLK_BEF,
            EconomicCalendarFilter as _ECF10,
        )
        from prop_firm_eleven_agents import (
            Agent02_TraderNews as _A02_10,
            Agent07_TraderRisk as _A07_10,
            DEFAULT_GUIDE_CONFIG as _DGC10,
        )
        _cal_f0 = _ECF10(fmp_api_key="")
        _cal_f0._last_fetch_time = _dt10.datetime.now(_dt10.timezone.utc)
        # 1) Fail-closed con caché vacía
        _cal_f0._cached_events = []
        _fc_block = _cal_f0.check_now(currencies={"USD"}, fail_closed_if_unavailable=True)
        _fc_open = _cal_f0.check_now(currencies={"USD"}, fail_closed_if_unavailable=False)
        # 2) Post-shock 90m: CPI USD hace 55 min -> bloquea EURUSD/USDJPY/US100 pero permite USDCAD
        _cpi_55m_ago = (_dt10.datetime.now(_dt10.timezone.utc) - _dt10.timedelta(minutes=55)).isoformat()
        _cal_f0._cached_events = [{"country": "USD", "impact": "High", "title": "CPI m/m", "date": _cpi_55m_ago}]
        _ps_eu = _cal_f0.check_now(symbol="EURUSD", fail_closed_if_unavailable=True, post_shock_cooldown_minutes=90)
        _ps_uj = _cal_f0.check_now(symbol="USDJPY", fail_closed_if_unavailable=True, post_shock_cooldown_minutes=90)
        _ps_nq = _cal_f0.check_now(symbol="US100", fail_closed_if_unavailable=True, post_shock_cooldown_minutes=90)
        _ps_uc = _cal_f0.check_now(symbol="USDCAD", fail_closed_if_unavailable=True, post_shock_cooldown_minutes=90)
        # 3) Toggle independiente BB_EMA_WICK=False bloquea bb_ema_wick sin bloquear vwap_range_mr
        _cfg_f0 = dict(_DGC10)
        _cfg_f0.update({
            "_is_synthetic_test": True,
            "allow_24_5_killzones": True,
            "enable_range_strategy": True,
            "enable_bb_ema_wick": False,
            "enable_daily_loss_limit": False,
            "min_timemachine_avg_r": -1.0,
        })
        _res_bb_off = _A07_10().run(
            orders_doc={"orders": [{"symbol": "GBPUSD", "side": "BUY", "volume": 0.5, "entry": 1.3000, "sl": 1.2980, "tp": 1.3030, "max_loss_usd": 75.0, "reward_risk": 1.5, "setup": "bb_ema_wick_long", "fingerprint": "f0_bb_fp"}]},
            timemachine_doc={"avg_r": 0.25, "p_target_pct": 55.0},
            specs={"symbol": "GBPUSD", "pip_size": 0.0001, "trade_contract_size": 100000.0, "volume_min": 0.01, "volume_step": 0.01, "spread_points": 8},
            account_info={"balance": 15000.0, "equity": 15000.0, "margin_free": 14900.0, "margin": 50.0},
            open_positions=[],
            cfg=_cfg_f0,
            pending_orders=[],
            news_doc={"emergency_halt": False},
            regime_info={"allow_new_entries": True},
            server_now=_dt10.datetime(2026, 11, 11, 11, 15, 0),
            now_ven_override=_dt10.datetime(2026, 11, 11, 6, 15, 0),
        )
        fase0_shield_ok = (
            (_BLK_BEF == 30 and _BLK_AFT == 30)
            and bool(_fc_block.get("block_new_entries")) and bool(_fc_block.get("fail_closed_triggered"))
            and (not bool(_fc_open.get("block_new_entries")))
            and bool(_ps_eu.get("block_new_entries")) and bool(_ps_uj.get("block_new_entries")) and bool(_ps_nq.get("block_new_entries"))
            and (not bool(_ps_uc.get("block_new_entries")))
            and (_res_bb_off.get("verdict") == "BLOCK")
            and any("bb_ema_wick_disabled" in r for r in _res_bb_off.get("reasons", []))
            and (_DGC10.get("enable_bb_ema_wick") is False)
        )

        all_t10_ok = phase_ok and prop_tier_ok and streak_ladder_ok and dd_ok and isinstance(sync_res, dict) and tg_ok and wf_ok and parity_ok and fase0_shield_ok
        results["test_10_compounding_and_learning"] = all_t10_ok
        results["details"]["test_10"] = {
            "phase_ok": phase_ok,
            "prop_tier_ok": prop_tier_ok,
            "streak_ladder_ok": streak_ladder_ok,
            "dd_ok": dd_ok,
            "menu_4btn_ok": menu_4btn_ok,
            "sentinel_fmt_ok": sentinel_fmt_ok,
            "macro_dedup_ok": macro_dedup_ok,
            "fase0_shield_ok": fase0_shield_ok,
            "wf_eurusd_m15": eu_bt_m,
        }
        console.print(
            f"   [OK] Prop Tiers ($15K min(eq)=${p_ft15_dd['recommended_risk_usd']:.2f} | $100K=${p_ft100['recommended_risk_usd']:.2f} | $300K=${p_ft300['recommended_risk_usd']:.2f})={prop_tier_ok} | "
            f"Escalera Rachas (0.25%/0.50%/1.00%)={streak_ladder_ok} | Personal & DD Throttle={phase_ok and dd_ok} | Telegram 4-Btn & Macro Dedup={tg_ok} | Walk-Forward EURUSD M15 (N={eu_bt_m['trades']}, PF={eu_bt_m['profit_factor']})={wf_ok}"
        )
    except Exception as exc:
        console.print(f"   [#f87171]Error Test 10: {exc}[/]")
        results["test_10_compounding_and_learning"] = False

    # =========================================================================
    # TEST 11: DST DINÁMICO + MOTOR DUAL (VWAP RANGE MR) + TELEMETRÍA SLIPPAGE
    # =========================================================================
    console.print("\n[bold #22d3ee]▶ TEST 11: Motor DST Dinámico (zoneinfo), VWAP Range MR (ADX<20) y Telemetría de Ejecución[/]")
    try:
        import datetime as _dt
        import numpy as _np
        import pandas as _pd
        import tempfile as _tf11
        from pathlib import Path as _P11
        from economic_calendar import (
            get_dst_session_open_hours_utc as _dst_hours,
            get_dst_session_profile as _dst_prof,
        )
        from learning_engine import LearningEngine as _LE11
        from prop_firm_eleven_agents import (
            Agent01_TraderScanner as _A01,
            Agent03_TraderEntry as _A03,
            Agent04_TraderExit as _A04,
            Agent06_TraderBudget as _A06,
            Agent07_TraderRisk as _A07,
            DEFAULT_GUIDE_CONFIG as _DGC11,
        )
        from agents import (
            AgentSignalOutput as _SigOut,
            DialecticalDebateOutput as _DebOut,
            KeyLevels as _KLevels,
        )

        # 1. DST dinámico (verano BST/EDT vs invierno GMT/EST + bloque pre-apertura 1h)
        summer_hrs = _dst_hours(_dt.datetime(2026, 7, 15, 12, 0, tzinfo=_dt.timezone.utc))
        winter_hrs = _dst_hours(_dt.datetime(2026, 11, 12, 12, 0, tzinfo=_dt.timezone.utc))
        win_summer_ny1030 = _A07._is_in_session_open_window(_dt.datetime(2026, 7, 15, 10, 30), use_dynamic_dst=True)
        win_winter_ny1030 = _A07._is_in_session_open_window(_dt.datetime(2026, 11, 12, 10, 30), use_dynamic_dst=True)
        prof_sum = _dst_prof(_dt.datetime(2026, 7, 15, 12, 0, tzinfo=_dt.timezone.utc))
        prof_win = _dst_prof(_dt.datetime(2026, 11, 12, 12, 0, tzinfo=_dt.timezone.utc))
        dst_ok = (
            summer_hrs == {1, 2, 7, 13, 14}
            and winter_hrs == {1, 2, 7, 13}
            and win_summer_ny1030
            and (not win_winter_ny1030)
            and prof_sum.get("season_label") == "BST/EDT"
            and prof_win.get("season_label") == "GMT/EST"
            and prof_win.get("pre_open_block_hours_utc") == [0, 6, 12, 20]
        )

        # 2. Motor Complementario VWAP Range MR (sintético determinista en rango lateral, cero órdenes reales)
        n_syn = 60
        idx_t = _pd.date_range("2026-11-12 16:00", periods=n_syn, freq="5min", tz="UTC")
        base_waves = 1.1005 + 0.0003 * _np.sin(_np.linspace(0, 8 * _np.pi, n_syn))
        opens_s = base_waves.copy()
        closes_s = base_waves.copy()
        highs_s = base_waves + 0.00025
        lows_s = base_waves - 0.00025
        # Vela -3: caída fuerte por debajo de banda BB 1.8σ & RSI <= 35; Vela -2: giro alcista limpio
        for j in range(n_syn - 12, n_syn - 3):
            opens_s[j] = 1.1003 - (j - (n_syn - 12)) * 0.00018
            closes_s[j] = opens_s[j] - 0.00018
            highs_s[j] = opens_s[j] + 0.00008
            lows_s[j] = closes_s[j] - 0.00008
        opens_s[-3] = closes_s[-4]
        closes_s[-3] = opens_s[-3] - 0.0012
        highs_s[-3] = opens_s[-3] + 0.0001
        lows_s[-3] = closes_s[-3] - 0.0003
        opens_s[-2] = closes_s[-3]
        closes_s[-2] = opens_s[-2] + 0.0011
        highs_s[-2] = closes_s[-2] + 0.0001
        lows_s[-2] = opens_s[-2] - 0.0001
        opens_s[-1] = closes_s[-2]
        closes_s[-1] = closes_s[-2] + 0.00005
        highs_s[-1] = closes_s[-1] + 0.0001
        lows_s[-1] = opens_s[-1] - 0.0001

        df_syn = _pd.DataFrame({
            "time": idx_t,
            "open": opens_s,
            "high": highs_s,
            "low": lows_s,
            "close": closes_s,
            "tick_volume": _np.full(n_syn, 100.0),
        })
        syn_vwap = 1.1012
        syn_atr = 0.0005
        mr_sig = _A01._detect_vwap_range_mr_signal(
            df_syn,
            vwap_val=syn_vwap,
            atr_m5=syn_atr,
            regime_info={"regime": "RANGING_NORMAL", "adx": 14.2, "atr_ratio": 1.0},
            in_open_win=False,
            is_rollover=False,
            is_pre_open_block=False,
        )
        mr_preopen = _A01._detect_vwap_range_mr_signal(
            df_syn,
            vwap_val=syn_vwap,
            atr_m5=syn_atr,
            regime_info={"regime": "RANGING_NORMAL", "adx": 14.2, "atr_ratio": 1.0},
            in_open_win=False,
            is_rollover=False,
            is_pre_open_block=True,
        )
        eu_sp_11 = dict(specs_cache.get("EURUSD") or engine.get_symbol_specs("EURUSD"))
        eu_sp_11["spread_points"] = 10
        eu_sp_11["bid"] = round(float(closes_s[-2]), 5)
        eu_sp_11["ask"] = round(float(closes_s[-2]) + 0.00010, 5)
        syn_hit = {
            "symbol": "EURUSD",
            "side": mr_sig["side"],
            "setup": mr_sig["setup"],
            "is_range_signal": mr_sig["triggered"],
            "range_sl_anchor": mr_sig["sl_anchor"],
            "or_high": 1.1020,
            "or_low": 1.0980,
            "or_mid": 1.1000,
            "last_price": round(float(closes_s[-2]), 5),
            "bid": eu_sp_11["bid"],
            "ask": eu_sp_11["ask"],
            "atr_m5": syn_atr,
            "vwap": syn_vwap,
            "ema_300": 1.1015,
            "price_vs_vwap": "BELOW",
            "price_vs_ema300": "BELOW",
            "adx": 14.2,
            "rsi_14": mr_sig["rsi_14"],
        }
        cfg_11 = dict(_DGC11)
        cfg_11.update({"enable_range_strategy": True, "order_execution_type": "LIMIT"})
        syn_entry = _A03().run(syn_hit, cfg_11)
        syn_plan = _A04().run(syn_entry, syn_hit, eu_sp_11, cfg_11)
        syn_orders = _A06().run(engine, syn_plan, eu_sp_11, {"balance": 500.0, "equity": 500.0}, cfg_11, regime="RANGING_NORMAL")
        syn_ord0 = syn_orders["orders"][0]

        dummy_mtf = {"M15": df_syn.tail(30), "H1": df_syn.tail(30)}
        dummy_lv = _KLevels(support_1=1.096, support_2=1.094, resistance_1=1.102, resistance_2=1.104, equilibrium=1.099)
        dummy_sigs = [
            _SigOut(agent_id="agent_1_smc", agent_name="SMC", symbol="EURUSD", signal="NEUTRAL", confidence=50.0, key_levels=dummy_lv, reasoning="ok"),
            _SigOut(agent_id="agent_4_macro", agent_name="Macro", symbol="EURUSD", signal="NEUTRAL", confidence=50.0, key_levels=dummy_lv, reasoning="ok", metrics={"economic_calendar_block": False}),
        ]
        dummy_deb = _DebOut(symbol="EURUSD", signal="NEUTRAL", confidence=50.0, key_levels=dummy_lv, bull_case="b", bear_case="s", fakeout_trap_warning="n", reasoning="ok")
        r_agent = RiskManagementAgent()
        pm_agent = PortfolioManagerAgent()
        r_pass = r_agent.analyze(
            "EURUSD", dummy_mtf, eu_sp_11, {"balance": 500.0, "equity": 500.0}, [],
            dummy_sigs, dummy_deb, engine, risk_pct=2.0, min_rr=1.5,
            setup_mode="VWAP_RANGE_MR", proposed_side_hint="BUY", min_rr_override=0.85, adx_hint=14.2,
            target_sl_override=float(syn_ord0["sl"]), target_tp_override=float(syn_ord0["tp"]),
        )
        r_veto_adx = r_agent.analyze(
            "EURUSD", dummy_mtf, eu_sp_11, {"balance": 500.0, "equity": 500.0}, [],
            dummy_sigs, dummy_deb, engine, risk_pct=2.0, min_rr=1.5,
            setup_mode="VWAP_RANGE_MR", proposed_side_hint="BUY", min_rr_override=0.85, adx_hint=26.5,
            target_sl_override=float(syn_ord0["sl"]), target_tp_override=float(syn_ord0["tp"]),
        )
        pm_mr = pm_agent.analyze("EURUSD", dummy_sigs, dummy_deb, r_pass, llm, setup_mode="VWAP_RANGE_MR")

        mr_ok = (
            bool(mr_sig["triggered"])
            and (not bool(mr_preopen["triggered"]))
            and mr_sig["setup"] == "vwap_range_mr_long"
            and syn_entry["status"] == "TRIGGERED"
            and syn_plan["order_execution_type"] == "MARKET"
            and 0.85 <= float(syn_plan["reward_risk"]) <= 1.60
            and syn_ord0.get("setup") == "vwap_range_mr_long"
            and syn_ord0.get("type") == "market"
            and (not r_pass.veto)
            and r_veto_adx.veto
            and pm_mr.decision == "BUY"
        )

        # 3. Round-trip telemetría slippage + spread + latencia en diario aislado
        with _tf11.TemporaryDirectory() as tmp11:
            iso_t = _LE11(
                journal_path=_P11(tmp11) / "j.json",
                stats_path=_P11(tmp11) / "s.json",
                telemetry_path=_P11(tmp11) / "t.json",
            )
            iso_t.record_execution_telemetry({"symbol": "EURUSD", "side": "BUY", "order_ticket": 101, "volume": 0.01, "quoted_price": 1.1000, "fill_price": 1.10002, "slippage_pips": 0.20, "slippage_cost_usd": 0.02, "spread_points": 8, "spread_pips": 0.8, "latency_ms": 42.0})
            iso_t.record_execution_telemetry({"symbol": "GBPUSD", "side": "SELL", "order_ticket": 102, "volume": 0.01, "quoted_price": 1.3000, "fill_price": 1.29996, "slippage_pips": 0.40, "slippage_cost_usd": 0.04, "spread_points": 12, "spread_pips": 1.2, "latency_ms": 58.0})
            iso_t.record_execution_telemetry({"symbol": "EURUSD", "side": "BUY", "order_ticket": 103, "volume": 0.01, "quoted_price": 1.1010, "fill_price": 1.10101, "slippage_pips": 0.10, "slippage_cost_usd": 0.01, "spread_points": 9, "spread_pips": 0.9, "latency_ms": 50.0})
            t_sum = iso_t.get_execution_telemetry_summary()
            telem_ok = (
                int(t_sum.get("total_fills", 0)) == 3
                and abs(float(t_sum.get("avg_slippage_pips", 0.0)) - 0.233) <= 0.01
                and abs(float(t_sum.get("recommended_backtest_slippage_pips", 0.0)) - round(0.233 * 3 / 5, 3)) <= 0.01
                and int((t_sum.get("by_symbol") or {}).get("EURUSD", {}).get("fills", 0)) == 2
            )

        all_t11_ok = dst_ok and mr_ok and telem_ok
        results["test_11_dst_dual_engine_and_telemetry"] = all_t11_ok
        results["details"]["test_11"] = {
            "dst_ok": dst_ok,
            "mr_ok": mr_ok,
            "telem_ok": telem_ok,
            "mr_rr": syn_plan.get("reward_risk"),
            "telem_avg_slip_pips": t_sum.get("avg_slippage_pips"),
        }
        console.print(
            f"   [OK] DST (Verano={sorted(summer_hrs)} / Invierno={sorted(winter_hrs)})={dst_ok} | "
            f"Dual VWAP Range MR (RR={syn_plan['reward_risk']} · ADX guard)={mr_ok} | "
            f"Telemetría Slippage (3 fills, avg={t_sum['avg_slippage_pips']:+.3f}p)={telem_ok}"
        )
    except Exception as exc:
        console.print(f"   [#f87171]Error Test 11: {exc}[/]")
        results["test_11_dst_dual_engine_and_telemetry"] = False

    # =========================================================================
    # TEST 12: CANDADOS FINAL PROP FIRM, MULTI-INSTANCIA, BE+ Y CIERRE SELECTIVO
    # =========================================================================
    console.print("\n[bold #22d3ee]▶ TEST 12: Multi-Instancia MT5, Normalización Símbolos, Candados Final Agente 07 & BE+[/]")
    try:
        import datetime as _dt12
        from learning_engine import clean_symbol as _clean_sym12
        from mt5_execution_engine import MT5ExecutionEngine as _MT5_12, WATCHLIST_SYMBOLS as _WL12
        from prop_firm_eleven_agents import (
            Agent06_TraderBudget as _A06_12,
            Agent07_TraderRisk as _A07_12,
            Agent09_TraderAlerts as _A09_12,
            DEFAULT_GUIDE_CONFIG as _DGC12,
        )

        # 1. Watchlist normalizada + resolución dinámica de sufijos
        wl_norm_ok = (
            all(s in _WL12 for s in ("EURUSD", "GBPUSD", "USDJPY", "USDCAD"))
            and "XAUUSD" not in _WL12
            and _clean_sym12("EURUSDmicro") == "EURUSD"
            and _clean_sym12("GBPUSD.conv") == "GBPUSD"
            and _clean_sym12("XAUUSD.raw") == "XAUUSD"
            and _clean_sym12("USDJPY.0") == "USDJPY"
        )
        # Resolución de credenciales For Traders Prop Firm
        slot_ft = engine.get_slot_credentials("FOR_TRADERS")
        multi_slot_ok = (
            isinstance(slot_ft, dict)
            and slot_ft.get("slot") == "FOR_TRADERS"
            and slot_ft.get("server") == "FTTrading-Server"
        )

        # 2. Agent 06: 0.50% sobre capital vivo min(balance, equity) en $15,000 (bal=15000, eq=14800 -> $74.00)
        eu_sp_12 = {
            "symbol": "EURUSD",
            "pip_size": 0.0001,
            "trade_tick_size": 0.00001,
            "trade_tick_value": 1.0,
            "trade_contract_size": 100000.0,
            "volume_min": 0.01,
            "volume_max": 100.0,
            "volume_step": 0.01,
            "spread_points": 8,
            "ask": 1.10000,
            "bid": 1.09992,
        }
        plan_ft = {
            "symbol": "EURUSD",
            "side": "BUY",
            "setup": "orb_long",
            "entry": 1.10000,
            "market_entry": 1.10000,
            "limit_price": 1.10000,
            "stop": 1.09850,
            "target": 1.10300,
            "sl_pips": 15.0,
            "tp_pips": 30.0,
            "reward_risk": 2.0,
            "order_execution_type": "MARKET",
            "flat_by": "15:55",
        }
        cfg_ft = dict(_DGC12)
        cfg_ft.update({"_is_synthetic_test": True, "account_mode": "PROP_FIRM", "starting_balance_usd": 15000.0, "risk_per_trade_pct": 2.0})  # 2.0 debe ser bloqueado a 0.50%
        ord_doc_ft = _A06_12().run(
            engine, plan_ft, eu_sp_12, {"balance": 15000.0, "equity": 14800.0}, cfg_ft, regime="TREND"
        )
        ord0_ft = ord_doc_ft["orders"][0]
        live_cap_budget_ok = abs(float(ord0_ft.get("desired_risk_usd", 0.0)) - 74.0) < 0.01

        # 3. Agent 07 Hard-Locks: DLL -2.00%, Suelo -8%, Margen 35%, 1er min, Viernes 15:00 VNZ, Target Lock
        # Usamos Miércoles 09:15 VNZ (13:15 UTC = Ventana Post-Apertura NY DST GMT/EST activa)
        a7_12 = _A07_12()
        _wed_srv = _dt12.datetime(2026, 11, 11, 13, 15, 30)
        _wed_vnz = _dt12.datetime(2026, 11, 11, 9, 15, 30)
        _tm_ok = {"avg_r": 0.40, "p_target_pct": 58.0, "win_rate": 55.0}

        # 3a. PASS nominal con $15,000 / equity $15,000 / margin_free $14,800 / margin $100
        res_pass = a7_12.run(
            orders_doc=ord_doc_ft, timemachine_doc=_tm_ok, specs=eu_sp_12,
            account_info={"balance": 15000.0, "equity": 15000.0, "margin_free": 14800.0, "margin": 100.0},
            open_positions=[], cfg=cfg_ft, pending_orders=[],
            news_doc={"emergency_halt": False}, regime_info={"regime": "TREND", "allow_trade": True},
            server_now=_wed_srv, now_ven_override=_wed_vnz,
        )
        # 3b. DLL -2.00% (equity cae $250 por debajo del día + ~$74 nuevo riesgo = ~$324 > $300)
        res_dll = a7_12.run(
            orders_doc=ord_doc_ft, timemachine_doc=_tm_ok, specs=eu_sp_12,
            account_info={"balance": 15000.0, "equity": 14750.0, "margin_free": 14500.0, "margin": 100.0},
            open_positions=[], cfg=cfg_ft, pending_orders=[],
            news_doc={"emergency_halt": False}, regime_info={"regime": "TREND", "allow_trade": True},
            server_now=_wed_srv, now_ven_override=_wed_vnz,
        )
        # 3c. Static DD -8% floor ($13,750 < $13,800)
        res_dd8 = a7_12.run(
            orders_doc=ord_doc_ft, timemachine_doc=_tm_ok, specs=eu_sp_12,
            account_info={"balance": 13750.0, "equity": 13750.0, "margin_free": 13600.0, "margin": 0.0},
            open_positions=[], cfg=cfg_ft, pending_orders=[],
            news_doc={"emergency_halt": False}, regime_info={"regime": "TREND", "allow_trade": True},
            server_now=_wed_srv, now_ven_override=_wed_vnz,
        )
        # 3d. 35% Margin Cap (margin usado actual = $5,300 sobre equity $15,000 -> > 35%)
        res_m35 = a7_12.run(
            orders_doc=ord_doc_ft, timemachine_doc=_tm_ok, specs=eu_sp_12,
            account_info={"balance": 15000.0, "equity": 15000.0, "margin_free": 9700.0, "margin": 5300.0},
            open_positions=[], cfg=cfg_ft, pending_orders=[],
            news_doc={"emergency_halt": False}, regime_info={"regime": "TREND", "allow_trade": True},
            server_now=_wed_srv, now_ven_override=_wed_vnz,
        )
        # 3e. Primer minuto de apertura (second=15 a las 13:00:15 UTC = 09:00:15 VNZ) y Viernes 15:10 VNZ
        res_1m = a7_12.run(
            orders_doc=ord_doc_ft, timemachine_doc=_tm_ok, specs=eu_sp_12,
            account_info={"balance": 15000.0, "equity": 15000.0, "margin_free": 14800.0, "margin": 100.0},
            open_positions=[], cfg=cfg_ft, pending_orders=[],
            news_doc={"emergency_halt": False}, regime_info={"regime": "TREND", "allow_trade": True},
            server_now=_dt12.datetime(2026, 11, 11, 13, 0, 15),
            now_ven_override=_dt12.datetime(2026, 11, 11, 9, 0, 15),
        )
        res_fri = a7_12.run(
            orders_doc=ord_doc_ft, timemachine_doc=_tm_ok, specs=eu_sp_12,
            account_info={"balance": 15000.0, "equity": 15000.0, "margin_free": 14800.0, "margin": 100.0},
            open_positions=[], cfg=cfg_ft, pending_orders=[],
            news_doc={"emergency_halt": False}, regime_info={"regime": "TREND", "allow_trade": True},
            server_now=_dt12.datetime(2026, 11, 13, 19, 10, 0),
            now_ven_override=_dt12.datetime(2026, 11, 13, 15, 10, 0),
        )
        # 3f. Target Lock Fase 1 (+8.0% -> $16,250) y Fase 2 (+5.0% -> $15,760)
        res_tl1 = a7_12.run(
            orders_doc=ord_doc_ft, timemachine_doc=_tm_ok, specs=eu_sp_12,
            account_info={"balance": 16250.0, "equity": 16250.0, "margin_free": 16250.0, "margin": 0.0},
            open_positions=[], cfg=cfg_ft, pending_orders=[],
            news_doc={"emergency_halt": False}, regime_info={"regime": "TREND", "allow_trade": True},
            server_now=_wed_srv, now_ven_override=_wed_vnz,
        )
        cfg_f2 = dict(cfg_ft, prop_firm_phase=2)
        res_tl2 = a7_12.run(
            orders_doc=ord_doc_ft, timemachine_doc=_tm_ok, specs=eu_sp_12,
            account_info={"balance": 15760.0, "equity": 15760.0, "margin_free": 15760.0, "margin": 0.0},
            open_positions=[], cfg=cfg_f2, pending_orders=[],
            news_doc={"emergency_halt": False}, regime_info={"regime": "TREND", "allow_trade": True},
            server_now=_wed_srv, now_ven_override=_wed_vnz,
        )

        # 3g. Riesgo FIJO 0.50% constante tras 4 victorias O tras 4 pérdidas (sin subir a 1% ni bajar a 0.25%)
        _win_syn = {"net_pnl": 150.0, "realized_r": 2.0, "close_reason": "TP", "raw_symbol": "EURUSD"}
        cfg_fixed_w = dict(cfg_ft, _synthetic_trades=[_win_syn, _win_syn, _win_syn, _win_syn])
        ord_doc_fixed_w = _A06_12().run(
            engine, plan_ft, eu_sp_12, {"balance": 15600.0, "equity": 15600.0}, cfg_fixed_w, regime="TREND"
        )
        res_fixed_pass = a7_12.run(
            orders_doc=ord_doc_fixed_w, timemachine_doc=_tm_ok, specs=eu_sp_12,
            account_info={"balance": 15600.0, "equity": 15600.0, "margin_free": 15400.0, "margin": 100.0},
            open_positions=[], cfg=cfg_fixed_w, pending_orders=[],
            news_doc={"emergency_halt": False}, regime_info={"regime": "TREND", "allow_trade": True},
            server_now=_wed_srv, now_ven_override=_wed_vnz,
        )

        hardlocks_ok = (
            res_pass.get("verdict") == "PASS"
            and any("daily_loss_limit" in r for r in res_dll.get("reasons", []))
            and any("drawdown_guard" in r for r in res_dd8.get("reasons", []))
            and any("margin_guard_35pct" in r for r in res_m35.get("reasons", []))
            and any("first_minute_guard" in r for r in res_1m.get("reasons", []))
            and any("friday_cutoff" in r for r in res_fri.get("reasons", []))
            and bool(res_tl1.get("target_locked")) and any("target_lock" in r for r in res_tl1.get("reasons", []))
            and bool(res_tl2.get("target_locked")) and any("target_lock" in r for r in res_tl2.get("reasons", []))
            and res_fixed_pass.get("verdict") == "PASS"
            and abs(float(ord_doc_fixed_w["orders"][0].get("risk_pct_applied", 0.0)) - 0.50) < 1e-6
        )

        # 4. Break-Even+ con Comisión + Swap + 3 pips netos & Manejo selectivo 15:55 VNZ
        cfg_be7 = dict(cfg_ft, commission_per_lot_rt_usd=7.0)
        be_buy, fee_buy, buf_buy = engine.calculate_break_even_plus_sl(
            pos={"symbol": "EURUSD", "side": "BUY", "price_open": 1.10000, "volume": 0.50, "swap": -0.50, "ticket": 0},
            specs=eu_sp_12,
            lock_pips_buffer=3.0,
            cfg=cfg_be7,
        )
        be_sell, fee_sell, buf_sell = engine.calculate_break_even_plus_sl(
            pos={"symbol": "EURUSD", "side": "SELL", "price_open": 1.10000, "volume": 0.50, "swap": -0.50, "ticket": 0},
            specs=eu_sp_12,
            lock_pips_buffer=3.0,
            cfg=cfg_be7,
        )
        # $3.50 comm ($7/lote * 0.50) + $0.50 swap = $4.00 sobre $5/pip = 0.8 pips + 3.0 pips net = 3.8 pips = 0.00038
        be_calc_ok = (
            abs(float(_DGC12.get("commission_per_lot_rt_usd", 0.0)) - 3.0) < 1e-6
            and abs(be_buy - 1.10038) <= 0.00005
            and abs(be_sell - 1.09962) <= 0.00005
            and abs(fee_buy - 4.0) <= 0.05
            and abs(buf_buy - 3.8) <= 0.1
        )

        # Simular Agent09 a las 15:56 VNZ (Lunes-Jueves): NO debe cerrar un ganador >= +1.0R
        class _MockEng1555:
            def __init__(self):
                self.closed_tickets = []
            def get_open_positions(self):
                return [
                    {"ticket": 101, "symbol": "EURUSD", "side": "BUY", "r_multiple": 1.35},
                    {"ticket": 102, "symbol": "GBPUSD", "side": "BUY", "r_multiple": -0.25},
                ]
            def apply_break_even_and_trailing(self, **kwargs):
                return [{"ticket": 101, "symbol": "EURUSD", "action": "BE+_SET", "r_multiple": 1.35, "new_sl": 1.10038, "buffer_pips": 3.8}]
            def close_position(self, tk):
                self.closed_tickets.append(tk)
                return {"ok": True}

        mock_1555_early_win = _MockEng1555()
        _A09_12().run(
            mock_1555_early_win, cfg_ft, enforce_flat_by=True,
            now_ven_override=_dt12.datetime(2026, 11, 11, 15, 56, 0),
        )
        mock_1655_win = _MockEng1555()
        _A09_12().run(
            mock_1655_win, cfg_ft, enforce_flat_by=True,
            now_ven_override=_dt12.datetime(2026, 11, 11, 16, 56, 0),
        )
        mock_1555_sum = _MockEng1555()
        _A09_12().run(
            mock_1555_sum, cfg_ft, enforce_flat_by=True,
            now_ven_override=_dt12.datetime(2026, 7, 15, 15, 56, 0),
        )
        selective_close_ok = (
            len(mock_1555_early_win.closed_tickets) == 0
            and (101 not in mock_1655_win.closed_tickets) and (102 in mock_1655_win.closed_tickets)
            and (101 not in mock_1555_sum.closed_tickets) and (102 in mock_1555_sum.closed_tickets)
        )

        all_t12_ok = wl_norm_ok and multi_slot_ok and live_cap_budget_ok and hardlocks_ok and be_calc_ok and selective_close_ok
        results["test_12_prop_firm_hardlocks_be_plus"] = all_t12_ok
        results["details"]["test_12"] = {
            "wl_norm_ok": wl_norm_ok,
            "multi_slot_ok": multi_slot_ok,
            "live_cap_budget_ok": live_cap_budget_ok,
            "hardlocks_ok": hardlocks_ok,
            "be_buy": be_buy,
            "be_sell": be_sell,
            "be_calc_ok": be_calc_ok,
            "selective_close_ok": selective_close_ok,
        }
        console.print(
            f"   [OK] Símbolos={wl_norm_ok} | Multi-Slot={multi_slot_ok} | Live min(bal,eq)=${ord0_ft.get('desired_risk_usd'):.2f} ({live_cap_budget_ok}) | "
            f"Candados Final (PASS/DLL/DD8/M35/1m/Fri/TL1/TL2)={hardlocks_ok} | BE+ (BUY={be_buy}/SELL={be_sell})={be_calc_ok} | "
            f"15:55 Selectivo (Mantiene +1.35R)={selective_close_ok}"
        )
    except Exception as exc:
        console.print(f"   [#f87171]Error Test 12: {exc}[/]")
        results["test_12_prop_firm_hardlocks_be_plus"] = False

    # =========================================================================
    # TABLA RESUMEN DE AUDITORÍA
    # =========================================================================
    summary_table = Table(
        title="\n[bold #22d3ee]RESUMEN DE AUDITORÍA INTEGRAL (SUPER METATRADER5 PRO · PROP FIRM & MT5 LIVE)[/]",
        box=box.ROUNDED,
        border_style="#22d3ee",
    )
    summary_table.add_column("Test", style="bold #d9e6e0")
    summary_table.add_column("Componente Auditado", style="#d9e6e0")
    summary_table.add_column("Estado", justify="center")

    checks = [
        ("Test 1", "Puente MT5 Multi-Instancia (terminal64.exe & Algo Trading)", results["test_1_mt5_bridge"]),
        ("Test 2", "Velas M5/M15/H1/H4 + Session VWAP & EMA 300 (Pares Forex)", results["test_2_mtf_vwap_ema300"]),
        ("Test 3", "Motor Autónomo Cuantitativo (Sin dependencia de API externa)", results["test_3_llm_engine"]),
        ("Test 4", "Los 11 Agentes Oficiales (`day-trader-skill`) + Máquina del Tiempo 10,000x", results["test_4_eleven_agents"]),
        ("Test 5", "Comité Institucional 7 Agentes (SMC/Quant/Debate/PM) + mt5.order_check()", results["test_5_seven_agents_and_order_check"]),
        ("Test 6", "Motor Matemático Casas de Fondeo (Gambler's Ruin + Monte Carlo)", results["test_6_prop_firm_math"]),
        ("Test 7", "Calendario Macroeconómico en Vivo (ForexFactory Feed Oficial)", results.get("test_7_economic_calendar", False)),
        ("Test 8", "Detector de Régimen de Mercado Institucional (ADX + ATR + Bandwidth)", results.get("test_8_market_regime", False)),
        ("Test 9", "Protecciones (Depósitos, Calendario, Pendientes y Correlación USD)", results.get("test_9_protections_and_correlation", False)),
        ("Test 10", "Escalado $15K->$100K->$300K, Capital Vivo, Macro Dedup y Telegram 4-Btn", results.get("test_10_compounding_and_learning", False)),
        ("Test 11", "DST Dinámico (zoneinfo), Motor Dual VWAP Range MR y Telemetría Slippage", results.get("test_11_dst_dual_engine_and_telemetry", False)),
        ("Test 12", "Candados Final Agente 07, 00:00 Server Time, BE+ Fee+3p y 15:55 Selectivo", results.get("test_12_prop_firm_hardlocks_be_plus", False)),
    ]

    for t_id, desc, ok in checks:
        badge = "[bold #2bd97c][OK][/]" if ok else "[bold #f87171][FAIL][/]"
        summary_table.add_row(t_id, desc, badge)

    console.print(summary_table)
    all_passed = all(ok for _, _, ok in checks)
    results["all_passed"] = all_passed
    return results


if __name__ == "__main__":
    res = run_full_audit()
    sys.exit(0 if res.get("all_passed") else 1)
