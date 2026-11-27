"""
trade_chart_renderer.py — Generador Local de Gráficos PNG M5 (0 Tokens IA)
==========================================================================
Renderiza imágenes PNG de alta legibilidad estilo institucional (tema oscuro)
usando las velas OHLCV reales de MetaTrader 5 sin consumir ni un solo token LLM:
  1. `render_open_trade_chart(...)` -> Gráfico al abrir operación (velas M5, Entrada,
     SL en rojo con riesgo $, TP/TP1 en verde con ganancia potencial $, ORB, VWAP,
     EMA300 y ficha resumen estructurada).
  2. `render_sl_close_chart(...)`   -> Gráfico post-mortem al tocar Stop Loss (velas M5
     desde antes de entrar hasta el golpe al SL, marcador de entrada y salida, pico
     máximo a favor MFE, zona de pérdida sombreada y desglose bruto/comisión/neto).

100% thread-safe: usa `Figure` + `FigureCanvasAgg` directamente (sin estado global
de `matplotlib.pyplot`), apto para ejecutarse en hilos secundarios con 0 ms de impacto
sobre la ejecución MT5.
"""

from __future__ import annotations

import datetime as dt
import io
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import matplotlib as mpl
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from matplotlib.patches import FancyBboxPatch, Rectangle

# Desactivar parseo LaTeX de signos '$' en textos de precios/USD
mpl.rcParams["text.parse_math"] = False

# Paleta oscura institucional de alto contraste (óptima para Telegram móvil)
BG_OUTER = "#0b1019"
BG_PANEL = "#101724"
BG_CARD = "#141d2e"
BORDER_SUBTLE = "#243249"
GRID_COLOR = "#1d293d"
TEXT_PRIMARY = "#f1f5f9"
TEXT_MUTED = "#94a3b8"

COLOR_BULL = "#10b981"
COLOR_BEAR = "#ef4444"
COLOR_ENTRY = "#38bdf8"
COLOR_SL = "#f43f5e"
COLOR_TP = "#22c55e"
COLOR_TP1 = "#86efac"
COLOR_ORB = "#f59e0b"
COLOR_VWAP = "#a78bfa"
COLOR_EMA300 = "#fbbf24"
COLOR_MFE = "#34d399"


def _fmt_price(val: float, digits: int) -> str:
    d = max(0, min(int(digits), 6))
    return f"{float(val):.{d}f}"


def _fmt_usd_signed(val: float) -> str:
    v = float(val)
    return f"+${v:,.2f}" if v >= 0 else f"-${abs(v):,.2f}"


def _prepare_ohlcv(df_m5: pd.DataFrame) -> pd.DataFrame:
    df = df_m5.copy().reset_index(drop=True)
    for col in ("open", "high", "low", "close"):
        df[col] = df[col].astype(float)
    if "tick_volume" in df.columns:
        df["tick_volume"] = df["tick_volume"].astype(float)
    else:
        df["tick_volume"] = 1.0
    if "time" in df.columns:
        t = pd.to_datetime(df["time"])
        if getattr(t.dt, "tz", None) is not None:
            t = t.dt.tz_localize(None)
        df["time"] = t
    return df


def _compute_overlay_series(df_full: pd.DataFrame) -> Tuple[pd.Series, pd.Series]:
    """Calcula EMA300 y Session VWAP sobre el historial completo antes de recortar la ventana visible."""
    close_s = df_full["close"].astype(float)
    ema300 = close_s.ewm(span=300, adjust=False).mean()

    vwap = pd.Series(np.nan, index=df_full.index, dtype=float)
    if "time" in df_full.columns and len(df_full) > 0:
        dates = df_full["time"].dt.date
        tp = (df_full["high"] + df_full["low"] + df_full["close"]) / 3.0
        vol = df_full["tick_volume"].replace(0.0, 1.0).clip(lower=1.0)
        pv = tp * vol
        vwap = pv.groupby(dates).cumsum() / vol.groupby(dates).cumsum()
    return vwap, ema300


def _draw_candlesticks(ax: Any, df_vis: pd.DataFrame) -> None:
    """Dibuja velas japonesas nítidas (mechas + cuerpos)."""
    n = len(df_vis)
    width = 0.62
    for i in range(n):
        o = float(df_vis["open"].iloc[i])
        h = float(df_vis["high"].iloc[i])
        l = float(df_vis["low"].iloc[i])
        c = float(df_vis["close"].iloc[i])
        is_up = c >= o
        col = COLOR_BULL if is_up else COLOR_BEAR

        # Mecha
        ax.plot([i, i], [l, h], color=col, linewidth=1.15, solid_capstyle="round", zorder=3)
        # Cuerpo
        body_lo = min(o, c)
        body_h = abs(c - o)
        if body_h <= 1e-9:
            ax.plot([i - width / 2.0, i + width / 2.0], [c, c], color=col, linewidth=1.3, zorder=4)
        else:
            rect = Rectangle(
                (i - width / 2.0, body_lo),
                width,
                body_h,
                facecolor=col,
                edgecolor=col,
                linewidth=0.6,
                zorder=4,
            )
            ax.add_patch(rect)


def _place_non_overlapping_tags(
    ax: Any,
    tags: List[Tuple[float, str, str, str]],
    x_pos: float,
    y_min: float,
    y_max: float,
) -> None:
    """
    Coloca etiquetas de precio en el borde derecho separándolas verticalmente
    cuando dos niveles están demasiado cerca para evitar solapamientos.
    Cada elemento de `tags`: (price_y, label_text, bg_color, text_color).
    """
    if not tags:
        return
    y_span = max(y_max - y_min, 1e-9)
    min_gap = y_span * 0.058

    # Ordenar por precio ascendente y separar hacia arriba/abajo
    ordered = sorted(tags, key=lambda x: x[0])
    placed_y: List[float] = [t[0] for t in ordered]

    for idx in range(1, len(placed_y)):
        if placed_y[idx] - placed_y[idx - 1] < min_gap:
            placed_y[idx] = placed_y[idx - 1] + min_gap

    # Si el más alto se salió del techo, empujar el bloque hacia abajo respetando el piso
    top_limit = y_max - y_span * 0.02
    bot_limit = y_min + y_span * 0.02
    if placed_y[-1] > top_limit:
        shift = placed_y[-1] - top_limit
        placed_y = [y - shift for y in placed_y]
    if placed_y[0] < bot_limit:
        placed_y[0] = bot_limit
        for idx in range(1, len(placed_y)):
            if placed_y[idx] - placed_y[idx - 1] < min_gap:
                placed_y[idx] = min(top_limit, placed_y[idx - 1] + min_gap)

    for (orig_y, text, bg_col, txt_col), draw_y in zip(ordered, placed_y):
        ax.text(
            x_pos,
            draw_y,
            text,
            color=txt_col,
            fontsize=8.3,
            fontweight="bold",
            va="center",
            ha="left",
            clip_on=False,
            zorder=9,
            bbox=dict(
                boxstyle="round,pad=0.28,rounding_size=0.2",
                facecolor=bg_col,
                edgecolor="none",
                alpha=0.95,
            ),
        )
        # Línea guía corta si la etiqueta fue desplazada para evitar colisión
        if abs(draw_y - orig_y) > y_span * 0.012:
            ax.plot(
                [x_pos - 0.8, x_pos - 0.1],
                [orig_y, draw_y],
                color=bg_col,
                linewidth=0.8,
                linestyle=":",
                alpha=0.75,
                clip_on=False,
                zorder=8,
            )


def _format_x_ticks(ax: Any, df_vis: pd.DataFrame) -> None:
    n = len(df_vis)
    if n == 0 or "time" not in df_vis.columns:
        return
    # Convertir timestamps de Hora Servidor MT5 a Hora Venezuela (UTC-4) automáticamente
    now_ven = (dt.datetime.now(dt.timezone.utc) - dt.timedelta(hours=4)).replace(tzinfo=None)
    last_bar_dt = pd.to_datetime(df_vis["time"].iloc[-1]).to_pydatetime().replace(tzinfo=None)
    diff_h = round((last_bar_dt - now_ven).total_seconds() / 3600.0)
    srv_to_ven_h = int(diff_h) if (2 <= diff_h <= 10) else 6
    step = max(1, n // 7)
    idxs = list(range(0, n, step))
    if (n - 1) not in idxs and (n - 1 - idxs[-1]) >= max(2, step // 2):
        idxs.append(n - 1)
    labels = [(pd.to_datetime(df_vis["time"].iloc[i]).to_pydatetime() - dt.timedelta(hours=srv_to_ven_h)).strftime("%H:%M") for i in idxs]
    ax.set_xticks(idxs)
    ax.set_xticklabels(labels, color=TEXT_MUTED, fontsize=8.5)


def _style_chart_axes(ax: Any, digits: int, n_bars: int, right_pad: float = 12.5) -> None:
    ax.set_facecolor(BG_PANEL)
    ax.set_xlim(-1.0, n_bars - 0.5 + right_pad)
    ax.grid(True, color=GRID_COLOR, linestyle="--", linewidth=0.65, alpha=0.75, zorder=1)
    ax.set_axisbelow(True)
    for spine_name in ("top", "right"):
        ax.spines[spine_name].set_visible(False)
    for spine_name in ("left", "bottom"):
        ax.spines[spine_name].set_color(BORDER_SUBTLE)
        ax.spines[spine_name].set_linewidth(0.9)
    ax.tick_params(axis="y", colors=TEXT_MUTED, labelsize=8.5)
    ax.tick_params(axis="x", colors=TEXT_MUTED, labelsize=8.5)
    ax.yaxis.set_major_formatter(lambda v, _: _fmt_price(v, digits))


def _draw_footer_cards(fig: Figure, cards: List[Tuple[str, str, str]]) -> None:
    """Dibuja 3 tarjetas limpias al pie de la imagen con el resumen estructurado del trade."""
    n_cards = len(cards)
    if n_cards == 0:
        return
    left_margin = 0.03
    right_margin = 0.03
    gap = 0.016
    total_w = 1.0 - left_margin - right_margin - gap * (n_cards - 1)
    card_w = total_w / n_cards
    card_y = 0.025
    card_h = 0.145

    for idx, (title, line1, line2) in enumerate(cards):
        x0 = left_margin + idx * (card_w + gap)
        box = FancyBboxPatch(
            (x0, card_y),
            card_w,
            card_h,
            boxstyle="round,pad=0.008,rounding_size=0.012",
            transform=fig.transFigure,
            facecolor=BG_CARD,
            edgecolor=BORDER_SUBTLE,
            linewidth=1.0,
            zorder=2,
        )
        fig.patches.append(box)
        fig.text(
            x0 + 0.012,
            card_y + card_h - 0.028,
            title,
            color=TEXT_MUTED,
            fontsize=8.3,
            fontweight="bold",
            ha="left",
            va="top",
            zorder=5,
        )
        fig.text(
            x0 + 0.012,
            card_y + card_h - 0.068,
            line1,
            color=TEXT_PRIMARY,
            fontsize=8.9,
            fontweight="bold",
            ha="left",
            va="top",
            zorder=5,
        )
        fig.text(
            x0 + 0.012,
            card_y + card_h - 0.108,
            line2,
            color="#cbd5e1",
            fontsize=8.2,
            ha="left",
            va="top",
            zorder=5,
        )


def render_open_trade_chart(
    df_m5: pd.DataFrame,
    *,
    symbol: str,
    side: str,
    ticket: int,
    entry_price: float,
    planned_entry: Optional[float] = None,
    sl: float,
    tp: float,
    sl_pips: float,
    tp_pips: float,
    rr_ratio: float,
    volume: float,
    risk_usd: float,
    risk_pct: float,
    potential_profit_usd: float,
    estimated_commission_usd: float = 0.0,
    spread_pips: float = 0.0,
    slippage_pips: float = 0.0,
    setup_label: str = "DST_ORB",
    tp_limiting_factor: str = "",
    p_tp_pct: Optional[float] = None,
    p_sl_pct: Optional[float] = None,
    expected_r: Optional[float] = None,
    or_high: Optional[float] = None,
    or_low: Optional[float] = None,
    scaled_exit_plan: Optional[Dict[str, Any]] = None,
    account_badge: str = "FT-15K",
    vnz_time_str: str = "",
    digits: int = 5,
    bars_to_show: int = 55,
) -> bytes:
    """Genera PNG del gráfico M5 al abrir la operación (0 tokens IA)."""
    df_full = _prepare_ohlcv(df_m5)
    vwap_full, ema300_full = _compute_overlay_series(df_full)

    n_vis = min(max(20, int(bars_to_show)), len(df_full))
    start_idx = len(df_full) - n_vis
    df_vis = df_full.iloc[start_idx:].reset_index(drop=True)
    vwap_vis = vwap_full.iloc[start_idx:].reset_index(drop=True)
    ema300_vis = ema300_full.iloc[start_idx:].reset_index(drop=True)

    is_buy = str(side).strip().upper() == "BUY"
    side_es = "COMPRA (BUY)" if is_buy else "VENTA (SELL)"
    side_color = COLOR_BULL if is_buy else COLOR_BEAR
    entry_x = len(df_vis) - 1

    fig = Figure(figsize=(12.2, 7.6), dpi=115, facecolor=BG_OUTER)
    canvas = FigureCanvasAgg(fig)
    ax = fig.add_axes([0.065, 0.23, 0.775, 0.625])

    # Rango vertical incluyendo velas, Entrada, SL y TP (con margen limpio)
    key_prices = [float(df_vis["high"].max()), float(df_vis["low"].min()), float(entry_price)]
    if sl > 0:
        key_prices.append(float(sl))
    if tp > 0:
        key_prices.append(float(tp))
    if or_high and or_high > 0:
        key_prices.append(float(or_high))
    if or_low and or_low > 0:
        key_prices.append(float(or_low))

    p_lo = min(key_prices)
    p_hi = max(key_prices)
    p_span = max(p_hi - p_lo, 1e-6)
    y_min = p_lo - p_span * 0.10
    y_max = p_hi + p_span * 0.12

    # 1. Zonas sombreadas de Riesgo (rojo) y Ganancia (verde) proyectadas a la derecha estilo TradingView (sin tapar velas)
    proj_bars = 12.0
    zone_x_start = max(0.0, entry_x - 0.35)
    zone_x_end = entry_x + proj_bars
    if tp > 0:
        tp_lo, tp_hi = min(entry_price, tp), max(entry_price, tp)
        ax.add_patch(
            Rectangle(
                (zone_x_start, tp_lo),
                zone_x_end - zone_x_start,
                tp_hi - tp_lo,
                facecolor=COLOR_TP,
                alpha=0.14,
                edgecolor=COLOR_TP,
                linewidth=0.6,
                zorder=1,
            )
        )
    if sl > 0:
        sl_lo, sl_hi = min(entry_price, sl), max(entry_price, sl)
        ax.add_patch(
            Rectangle(
                (zone_x_start, sl_lo),
                zone_x_end - zone_x_start,
                sl_hi - sl_lo,
                facecolor=COLOR_SL,
                alpha=0.15,
                edgecolor=COLOR_SL,
                linewidth=0.6,
                zorder=1,
            )
        )

    # 2. Caja Opening Range (OR High / OR Low) si existe
    if or_high and or_low and or_high > or_low:
        ax.axhspan(or_low, or_high, color=COLOR_ORB, alpha=0.10, zorder=1)
        ax.axhline(or_high, color=COLOR_ORB, linestyle=":", linewidth=1.0, alpha=0.75, zorder=2)
        ax.axhline(or_low, color=COLOR_ORB, linestyle=":", linewidth=1.0, alpha=0.75, zorder=2)
        ax.text(
            0.5,
            or_high + p_span * 0.008,
            f"OR High {_fmt_price(or_high, digits)}",
            color=COLOR_ORB,
            fontsize=7.6,
            va="bottom",
            ha="left",
            alpha=0.9,
            zorder=5,
        )
        ax.text(
            0.5,
            or_low + p_span * 0.008,
            f"OR Low {_fmt_price(or_low, digits)}",
            color=COLOR_ORB,
            fontsize=7.6,
            va="bottom",
            ha="left",
            alpha=0.9,
            zorder=5,
        )

    # 3. Overlays VWAP y EMA300 (solo si caen dentro de un margen razonable del eje Y)
    x_arr = np.arange(len(df_vis))
    if vwap_vis.notna().any():
        v_med = float(vwap_vis.dropna().iloc[-1])
        if (y_min - p_span * 0.25) <= v_med <= (y_max + p_span * 0.25):
            ax.plot(x_arr, vwap_vis.to_numpy(), color=COLOR_VWAP, linewidth=1.25, alpha=0.88, label="Session VWAP", zorder=2)
    if ema300_vis.notna().any():
        e_med = float(ema300_vis.dropna().iloc[-1])
        if (y_min - p_span * 0.25) <= e_med <= (y_max + p_span * 0.25):
            ax.plot(x_arr, ema300_vis.to_numpy(), color=COLOR_EMA300, linewidth=1.15, alpha=0.75, linestyle="-.", label="EMA 300 M5", zorder=2)

    # 4. Velas japonesas M5 reales
    _draw_candlesticks(ax, df_vis)

    # 5. Líneas de Entrada, SL, TP y TP1 (si escalonado)
    ax.axhline(entry_price, color=COLOR_ENTRY, linestyle="-", linewidth=1.5, alpha=0.95, zorder=5)
    if sl > 0:
        ax.axhline(sl, color=COLOR_SL, linestyle="--", linewidth=1.5, alpha=0.95, zorder=5)
    if tp > 0:
        ax.axhline(tp, color=COLOR_TP, linestyle="--", linewidth=1.5, alpha=0.95, zorder=5)

    sep = scaled_exit_plan or {}
    tp1_px = float(sep.get("tp1_price") or 0.0) if sep.get("enabled") else 0.0
    tp1_r = float(sep.get("tp1_r") or 0.0) if sep.get("enabled") else 0.0
    if tp1_px > 0:
        ax.axhline(tp1_px, color=COLOR_TP1, linestyle=":", linewidth=1.2, alpha=0.85, zorder=5)

    # Marcador visual en la vela de entrada
    marker_shape = "^" if is_buy else "v"
    ax.scatter(
        [entry_x],
        [entry_price],
        s=115,
        marker=marker_shape,
        color=COLOR_ENTRY,
        edgecolors="#0b1019",
        linewidths=1.2,
        zorder=8,
    )

    # Etiquetas limpias centradas dentro de la caja proyectada TP/SL (nunca tapan velas)
    box_cx = entry_x + proj_bars * 0.5
    if tp > 0:
        tp_text_y = (entry_price + tp) / 2.0
        ax.text(
            box_cx,
            tp_text_y,
            f"TP +{tp_pips:.1f}p\n{_fmt_usd_signed(potential_profit_usd)}\n(1:{rr_ratio:.2f})",
            color="#86efac",
            fontsize=8.2,
            fontweight="bold",
            va="center",
            ha="center",
            zorder=7,
        )
    if sl > 0:
        sl_text_y = (entry_price + sl) / 2.0
        ax.text(
            box_cx,
            sl_text_y,
            f"SL -{sl_pips:.1f}p\n-${abs(risk_usd):,.2f}\n({risk_pct:.2f}%)",
            color="#fda4af",
            fontsize=8.0,
            fontweight="bold",
            va="center",
            ha="center",
            zorder=7,
        )

    # 6. Etiquetas derechas anti-solapamiento
    _style_chart_axes(ax, digits=digits, n_bars=len(df_vis), right_pad=proj_bars + 0.8)
    ax.set_ylim(y_min, y_max)
    _format_x_ticks(ax, df_vis)

    right_tags: List[Tuple[float, str, str, str]] = [
        (entry_price, f" ENT {_fmt_price(entry_price, digits)} ", COLOR_ENTRY, "#04121d"),
    ]
    if tp > 0:
        right_tags.append((tp, f" TP {_fmt_price(tp, digits)} (+${abs(potential_profit_usd):.0f}) ", COLOR_TP, "#041a0d"))
    if tp1_px > 0:
        right_tags.append((tp1_px, f" TP1 50%+BE {_fmt_price(tp1_px, digits)} ({tp1_r:.2f}R) ", "#15803d", "#ecfdf5"))
    if sl > 0:
        right_tags.append((sl, f" SL {_fmt_price(sl, digits)} (-${abs(risk_usd):.0f}) ", COLOR_SL, "#fff1f2"))

    _place_non_overlapping_tags(ax, right_tags, x_pos=entry_x + proj_bars + 1.1, y_min=y_min, y_max=y_max)

    # Leyenda compacta superior izquierda si hay VWAP/EMA
    handles, labels = ax.get_legend_handles_labels()
    if handles:
        leg = ax.legend(
            loc="upper left",
            frameon=True,
            facecolor=BG_CARD,
            edgecolor=BORDER_SUBTLE,
            fontsize=8.0,
            labelcolor=TEXT_PRIMARY,
        )
        leg.set_zorder(9)

    # 7. Encabezado superior estructurado (sin solapamiento con KPI derecho)
    side_short = "COMPRA" if is_buy else "VENTA"
    fig.text(
        0.03,
        0.955,
        f"ABIERTA · {side_short} {symbol} (M5) · #{int(ticket)} [{account_badge}]",
        color=side_color,
        fontsize=12.2,
        fontweight="bold",
        ha="left",
        va="top",
    )
    sub_time = f" · {vnz_time_str} VNZ" if vnz_time_str else ""
    fig.text(
        0.03,
        0.910,
        f"Patrón: {setup_label} · {volume:.2f} lotes{sub_time} · Eje X: Hora VNZ (UTC-4)",
        color=TEXT_MUTED,
        fontsize=8.8,
        ha="left",
        va="top",
    )

    # Pill KPI superior derecha (Riesgo vs Ganancia Potencial)
    kpi_text = (
        f"Riesgo: -${abs(risk_usd):,.2f} ({risk_pct:.2f}%)  |  "
        f"Ganancia TP: +${abs(potential_profit_usd):,.2f} (1:{rr_ratio:.2f})"
    )
    fig.text(
        0.97,
        0.950,
        kpi_text,
        color=TEXT_PRIMARY,
        fontsize=9.0,
        fontweight="bold",
        ha="right",
        va="top",
        bbox=dict(boxstyle="round,pad=0.42", facecolor=BG_CARD, edgecolor=side_color, linewidth=1.2),
    )

    # 8. Tarjetas inferiores estructuradas
    plan_txt = f"Fill: {_fmt_price(entry_price, digits)}"
    if planned_entry and abs(float(planned_entry) - float(entry_price)) > 1e-9:
        plan_txt += f" (Plan {_fmt_price(planned_entry, digits)})"
    plan_txt2 = f"SL: {_fmt_price(sl, digits)} ({sl_pips:.1f}p)  |  TP: {_fmt_price(tp, digits)} ({tp_pips:.1f}p)"

    cost_txt1 = f"Riesgo: -${abs(risk_usd):,.2f} ({risk_pct:.2f}%)  |  Meta TP: +${abs(potential_profit_usd):,.2f}"
    cost_txt2 = f"Spread: {spread_pips:.2f}p  |  Slip: {slippage_pips:+.2f}p  |  Com. est.: ${estimated_commission_usd:.2f}"

    tm_parts: List[str] = []
    if p_tp_pct is not None:
        tm_parts.append(f"P(TP)={p_tp_pct:.1f}%")
    if p_sl_pct is not None:
        tm_parts.append(f"P(SL)={p_sl_pct:.1f}%")
    if expected_r is not None:
        tm_parts.append(f"E[R]={expected_r:+.2f}R")
    tm_line1 = " · ".join(tm_parts) if tm_parts else "Simulación TimeMachine activa"
    exit_mode = f"Parcial 50% en {tp1_r:.2f}R" if tp1_px > 0 else "Salida Única (100%)"
    techo_s = f" | Techo: {tp_limiting_factor}" if tp_limiting_factor else ""
    tm_line2 = f"{exit_mode}{techo_s}"

    _draw_footer_cards(
        fig,
        [
            ("NIVELES DEL PLAN", plan_txt, plan_txt2),
            ("RIESGO, GANANCIA Y COSTES", cost_txt1, cost_txt2),
            ("PROBABILIDAD Y SALIDA", tm_line1, tm_line2),
        ],
    )

    buf = io.BytesIO()
    canvas.print_png(buf)
    return buf.getvalue()


def render_sl_close_chart(
    df_m5: pd.DataFrame,
    *,
    symbol: str,
    side: str,
    ticket: int,
    entry_price: float,
    exit_price: float,
    planned_sl: Optional[float] = None,
    planned_tp: Optional[float] = None,
    volume: float,
    gross_profit: float,
    commission_and_swap: float,
    net_profit: float,
    balance_after: float,
    open_time_mt5: Optional[dt.datetime] = None,
    close_time_mt5: Optional[dt.datetime] = None,
    duration_minutes: Optional[float] = None,
    setup_label: str = "",
    account_badge: str = "FT-15K",
    vnz_time_str: str = "",
    digits: int = 5,
    pip_size: float = 0.0001,
) -> bytes:
    """Genera PNG post-mortem del gráfico M5 cuando una orden toca Stop Loss (0 tokens IA)."""
    df_full = _prepare_ohlcv(df_m5)
    vwap_full, _ = _compute_overlay_series(df_full)

    # Localizar índices aproximados de apertura y cierre en df_full
    open_idx_full: Optional[int] = None
    close_idx_full: int = len(df_full) - 1
    if "time" in df_full.columns and len(df_full) > 0:
        times = df_full["time"]
        if close_time_mt5 is not None:
            c_dt = pd.Timestamp(close_time_mt5).tz_localize(None)
            elig_c = df_full.index[times <= c_dt].tolist()
            if elig_c:
                close_idx_full = int(elig_c[-1])
        if open_time_mt5 is not None:
            o_dt = pd.Timestamp(open_time_mt5).tz_localize(None)
            elig_o = df_full.index[times <= o_dt].tolist()
            if elig_o:
                open_idx_full = int(elig_o[-1])

    # Recortar ventana: desde ~18 velas ANTES de la entrada hasta el presente (máx 90 velas)
    if open_idx_full is not None:
        start_idx = max(0, open_idx_full - 18)
        if (len(df_full) - start_idx) > 90:
            start_idx = max(0, open_idx_full - 6)
        if (len(df_full) - start_idx) > 105:
            start_idx = len(df_full) - 105
    else:
        start_idx = max(0, len(df_full) - 55)

    df_vis = df_full.iloc[start_idx:].reset_index(drop=True)
    vwap_vis = vwap_full.iloc[start_idx:].reset_index(drop=True)

    entry_x = max(0, min(len(df_vis) - 1, open_idx_full - start_idx)) if open_idx_full is not None else max(0, len(df_vis) - 12)
    exit_x = max(entry_x, min(len(df_vis) - 1, close_idx_full - start_idx))

    is_buy = str(side).strip().upper() == "BUY"
    side_es = "COMPRA (BUY)" if is_buy else "VENTA (SELL)"
    sl_ref = float(planned_sl) if (planned_sl and planned_sl > 0) else float(exit_price)
    safe_pip = max(float(pip_size or 0.0001), 1e-9)

    loss_pips = ((entry_price - exit_price) if is_buy else (exit_price - entry_price)) / safe_pip
    risk_dist = abs(entry_price - sl_ref)
    realized_r = (
        -((entry_price - exit_price) / risk_dist) if (is_buy and risk_dist > 1e-9)
        else -((exit_price - entry_price) / risk_dist) if ((not is_buy) and risk_dist > 1e-9)
        else -1.0
    )

    # Calcular MFE (pico máximo a favor durante la vida del trade)
    life_slice = df_vis.iloc[entry_x : exit_x + 1]
    mfe_x: Optional[int] = None
    mfe_px: Optional[float] = None
    mfe_pips = 0.0
    mfe_r = 0.0
    if len(life_slice) > 0:
        if is_buy:
            rel_idx = int(life_slice["high"].idxmax())
            mfe_px = float(df_vis["high"].iloc[rel_idx])
            mfe_dist = max(0.0, mfe_px - entry_price)
        else:
            rel_idx = int(life_slice["low"].idxmin())
            mfe_px = float(df_vis["low"].iloc[rel_idx])
            mfe_dist = max(0.0, entry_price - mfe_px)
        mfe_x = rel_idx
        mfe_pips = mfe_dist / safe_pip
        mfe_r = (mfe_dist / risk_dist) if risk_dist > 1e-9 else 0.0

    fig = Figure(figsize=(12.2, 7.6), dpi=115, facecolor=BG_OUTER)
    canvas = FigureCanvasAgg(fig)
    ax = fig.add_axes([0.065, 0.23, 0.775, 0.625])

    # Eje Y centrado en las velas + entrada + SL (solo incluir TP planeado si no aplasta el gráfico)
    key_prices = [float(df_vis["high"].max()), float(df_vis["low"].min()), float(entry_price), float(exit_price)]
    if planned_sl and planned_sl > 0:
        key_prices.append(float(planned_sl))
    p_lo = min(key_prices)
    p_hi = max(key_prices)
    p_span = max(p_hi - p_lo, 1e-6)

    show_tp_line = False
    if planned_tp and planned_tp > 0:
        if (p_lo - p_span * 0.75) <= float(planned_tp) <= (p_hi + p_span * 0.75):
            key_prices.append(float(planned_tp))
            p_lo = min(key_prices)
            p_hi = max(key_prices)
            p_span = max(p_hi - p_lo, 1e-6)
            show_tp_line = True

    y_min = p_lo - p_span * 0.12
    y_max = p_hi + p_span * 0.14

    # 1. Sombrear zona exacta del trade (de entrada a golpe SL)
    span_w = max(1.0, float(exit_x - entry_x))
    box_lo = min(entry_price, exit_price)
    box_hi = max(entry_price, exit_price)
    ax.add_patch(
        Rectangle(
            (entry_x, box_lo),
            span_w,
            max(box_hi - box_lo, p_span * 0.01),
            facecolor=COLOR_SL,
            alpha=0.14,
            edgecolor="none",
            zorder=1,
        )
    )
    ax.axvline(entry_x, color=COLOR_ENTRY, linestyle=":", linewidth=1.1, alpha=0.75, zorder=2)
    ax.axvline(exit_x, color=COLOR_SL, linestyle=":", linewidth=1.1, alpha=0.85, zorder=2)

    # 2. VWAP si está en rango
    if vwap_vis.notna().any():
        v_last = float(vwap_vis.dropna().iloc[-1])
        if (y_min - p_span * 0.25) <= v_last <= (y_max + p_span * 0.25):
            ax.plot(np.arange(len(df_vis)), vwap_vis.to_numpy(), color=COLOR_VWAP, linewidth=1.2, alpha=0.8, label="Session VWAP", zorder=2)

    # 3. Velas M5
    _draw_candlesticks(ax, df_vis)

    # 4. Líneas horizontales
    ax.axhline(entry_price, color=COLOR_ENTRY, linestyle="-", linewidth=1.4, alpha=0.9, zorder=5)
    ax.axhline(exit_price, color=COLOR_SL, linestyle="--", linewidth=1.6, alpha=0.95, zorder=5)
    if show_tp_line and planned_tp:
        ax.axhline(float(planned_tp), color=COLOR_TP, linestyle=":", linewidth=1.2, alpha=0.75, zorder=5)

    # 5. Marcadores de Entrada, Golpe SL y Pico MFE
    ax.scatter(
        [entry_x],
        [entry_price],
        s=115,
        marker="^" if is_buy else "v",
        color=COLOR_ENTRY,
        edgecolors="#0b1019",
        linewidths=1.2,
        zorder=8,
    )
    ax.scatter(
        [exit_x],
        [exit_price],
        s=130,
        marker="X",
        color=COLOR_SL,
        edgecolors="#ffffff",
        linewidths=0.9,
        zorder=9,
    )

    # Etiquetas directas sobre Entrada y Salida SL
    ax.annotate(
        f"ENTRADA\n{_fmt_price(entry_price, digits)}",
        xy=(entry_x, entry_price),
        xytext=(max(0.5, entry_x - 7), entry_price + (p_span * 0.14 if is_buy else -p_span * 0.14)),
        color=COLOR_ENTRY,
        fontsize=8.0,
        fontweight="bold",
        ha="center",
        va="center",
        zorder=9,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#082f49", edgecolor=COLOR_ENTRY, alpha=0.9, linewidth=0.8),
        arrowprops=dict(arrowstyle="->", color=COLOR_ENTRY, lw=1.0),
    )
    ax.annotate(
        f"GOLPE SL\n{_fmt_price(exit_price, digits)} ({_fmt_usd_signed(net_profit)})",
        xy=(exit_x, exit_price),
        xytext=(max(1.5, exit_x - 6), exit_price - (p_span * 0.14 if is_buy else -p_span * 0.14)),
        color="#fecdd3",
        fontsize=8.2,
        fontweight="bold",
        ha="center",
        va="center",
        zorder=9,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#4c0519", edgecolor=COLOR_SL, alpha=0.92, linewidth=0.9),
        arrowprops=dict(arrowstyle="->", color=COLOR_SL, lw=1.1),
    )

    if mfe_x is not None and mfe_px is not None and mfe_pips >= 0.3:
        ax.scatter([mfe_x], [mfe_px], s=55, color=COLOR_MFE, edgecolors="#0b1019", linewidths=0.8, zorder=8)
        ax.text(
            mfe_x,
            mfe_px + (p_span * 0.035 if is_buy else -p_span * 0.035),
            f"Máx. favor +{mfe_pips:.1f}p (+{mfe_r:.2f}R)",
            color=COLOR_MFE,
            fontsize=7.7,
            fontweight="bold",
            ha="center",
            va="bottom" if is_buy else "top",
            zorder=8,
        )

    # 6. Ejes y etiquetas derechas
    _style_chart_axes(ax, digits=digits, n_bars=len(df_vis), right_pad=2.0)
    ax.set_ylim(y_min, y_max)
    _format_x_ticks(ax, df_vis)

    right_tags: List[Tuple[float, str, str, str]] = [
        (entry_price, f" ENT {_fmt_price(entry_price, digits)} ", COLOR_ENTRY, "#04121d"),
        (exit_price, f" SL {_fmt_price(exit_price, digits)} ({_fmt_usd_signed(net_profit)}) ", COLOR_SL, "#fff1f2"),
    ]
    if show_tp_line and planned_tp:
        right_tags.append((float(planned_tp), f" TP Plan {_fmt_price(planned_tp, digits)} ", COLOR_TP, "#041a0d"))

    _place_non_overlapping_tags(ax, right_tags, x_pos=len(df_vis) + 1.8, y_min=y_min, y_max=y_max)

    handles, _ = ax.get_legend_handles_labels()
    if handles:
        leg = ax.legend(loc="upper left", frameon=True, facecolor=BG_CARD, edgecolor=BORDER_SUBTLE, fontsize=8.0, labelcolor=TEXT_PRIMARY)
        leg.set_zorder(9)

    # 7. Encabezado superior (sin solapamiento con KPI derecho)
    side_short = "COMPRA" if is_buy else "VENTA"
    fig.text(
        0.03,
        0.955,
        f"STOP LOSS · {side_short} {symbol} (M5) · #{int(ticket)} [{account_badge}]",
        color=COLOR_SL,
        fontsize=12.2,
        fontweight="bold",
        ha="left",
        va="top",
    )
    dur_str = f" · Duración: {duration_minutes:.1f} min" if duration_minutes is not None else ""
    setup_str = f"Patrón: {setup_label} · " if setup_label else ""
    vnz_str = f" · {vnz_time_str} VNZ" if vnz_time_str else ""
    fig.text(
        0.03,
        0.910,
        f"{setup_str}{volume:.2f} lotes{dur_str}{vnz_str}",
        color=TEXT_MUTED,
        fontsize=8.8,
        ha="left",
        va="top",
    )

    kpi_text = f"Neto Real: {_fmt_usd_signed(net_profit)} USD ({realized_r:+.2f}R)  |  Balance: ${balance_after:,.2f}"
    fig.text(
        0.97,
        0.950,
        kpi_text,
        color="#fecdd3",
        fontsize=9.0,
        fontweight="bold",
        ha="right",
        va="top",
        bbox=dict(boxstyle="round,pad=0.42", facecolor="#3b0714", edgecolor=COLOR_SL, linewidth=1.2),
    )

    # 8. Tarjetas inferiores
    exec_l1 = f"Ent: {_fmt_price(entry_price, digits)}  ->  Salida SL: {_fmt_price(exit_price, digits)} (-{abs(loss_pips):.1f}p)"
    tp_note = f"TP planeado: {_fmt_price(planned_tp, digits)}" if (planned_tp and planned_tp > 0) else "Cierre mecánico por SL"
    exec_l2 = f"{tp_note}  |  Lotes: {volume:.2f}"

    fin_l1 = f"Neto Real: {_fmt_usd_signed(net_profit)} USD ({realized_r:+.2f}R)"
    fin_l2 = f"Bruto: {_fmt_usd_signed(gross_profit)}  |  Com/Swap: {_fmt_usd_signed(commission_and_swap)}"

    ctx_l1 = f"Máx. a favor (MFE): +{mfe_pips:.1f}p (+{mfe_r:.2f}R)"
    ctx_l2 = f"Balance actual: ${balance_after:,.2f} USD  |  Gráfico local (0 tokens)"

    _draw_footer_cards(
        fig,
        [
            ("RECORRIDO DEL TRADE", exec_l1, exec_l2),
            ("RESULTADO FINANCIERO", fin_l1, fin_l2),
            ("RESUMEN POST-MORTEM", ctx_l1, ctx_l2),
        ],
    )

    buf = io.BytesIO()
    canvas.print_png(buf)
    return buf.getvalue()


# =====================================================================
# DESPACHADORES ASÍNCRONOS PARA TELEGRAM (0 MS BLOQUEO · 0 TOKENS IA)
# =====================================================================

def dispatch_open_trade_chart_telegram_async(
    engine: Any,
    res: Dict[str, Any],
    broker_doc: Dict[str, Any],
    caption_html: str,
    reply_markup: Optional[Dict[str, Any]] = None,
    vnz_time_str: str = "",
) -> None:
    """
    Genera en segundo plano el gráfico PNG M5 de apertura y lo envía a Telegram
    junto con el mensaje `✅ ORDEN EJECUTADA`. Si el gráfico falla por cualquier motivo,
    envía el mensaje de texto inmediatamente para no perder jamás la alerta.
    """
    import threading
    from telegram_notifier import send_telegram_message, send_telegram_photo

    def _worker() -> None:
        try:
            hit = res.get("selected_scanner_hit") or {}
            plan_doc = res.get("agent_04_exit") or {}
            tm_doc = res.get("agent_05_timemachine") or {}
            orders = (res.get("agent_06_budget") or {}).get("orders") or []
            order_doc = orders[0] if orders else {}
            risk_doc = res.get("agent_07_risk") or {}

            raw_sym = str(broker_doc.get("symbol") or res.get("symbol") or hit.get("symbol") or "")
            clean_sym = raw_sym.replace("micro", "").replace("m", "") if raw_sym.endswith("micro") else raw_sym
            ticket = int(broker_doc.get("order_ticket") or 0)
            side = str(broker_doc.get("side") or plan_doc.get("side") or hit.get("side") or "BUY").upper()

            specs = engine.get_symbol_specs(raw_sym) if (engine and raw_sym) else {}
            digits = int(specs.get("digits", 5) or 5)
            df_m5 = engine.get_ohlcv(raw_sym, "M5", count=350) if (engine and raw_sym) else None
            if df_m5 is None or len(df_m5) < 5:
                send_telegram_message(caption_html, reply_markup=reply_markup)
                return

            fill_px = float(broker_doc.get("fill_price") or plan_doc.get("entry") or order_doc.get("entry") or 0.0)
            planned_px = float(plan_doc.get("entry") or order_doc.get("entry") or fill_px)
            sl_px = float(plan_doc.get("stop") or order_doc.get("sl") or 0.0)
            tp_px = float(plan_doc.get("target") or order_doc.get("tp") or 0.0)
            sl_pips = float(plan_doc.get("sl_pips") or order_doc.get("sl_pips") or 0.0)
            tp_pips = float(plan_doc.get("tp_pips") or 0.0)
            rr_ratio = float(plan_doc.get("reward_risk") or order_doc.get("reward_risk") or 0.0)
            vol = float(broker_doc.get("volume") or order_doc.get("volume") or 0.0)
            risk_usd = float(order_doc.get("max_loss_usd") or 0.0)
            risk_pct = float(risk_doc.get("risk_pct_applied") or 0.5)
            pot_usd = float(order_doc.get("potential_profit_usd") or 0.0)
            comm_usd = float(risk_doc.get("estimated_commission_usd") or order_doc.get("estimated_commission_usd") or 0.0)
            spread_p = float(broker_doc.get("spread_pips") or risk_doc.get("spread_pips") or 0.0)
            slip_p = float(broker_doc.get("slippage_pips") or 0.0)

            case_lbl = str(plan_doc.get("case_id") or order_doc.get("case_id") or hit.get("setup") or "DST_ORB")
            techo_lbl = str(plan_doc.get("tp_limiting_factor") or "")
            badge = str(risk_doc.get("account_badge") or "FT-15K")

            png_bytes = render_open_trade_chart(
                df_m5,
                symbol=clean_sym or raw_sym,
                side=side,
                ticket=ticket,
                entry_price=fill_px,
                planned_entry=planned_px,
                sl=sl_px,
                tp=tp_px,
                sl_pips=sl_pips,
                tp_pips=tp_pips,
                rr_ratio=rr_ratio,
                volume=vol,
                risk_usd=risk_usd,
                risk_pct=risk_pct,
                potential_profit_usd=pot_usd,
                estimated_commission_usd=comm_usd,
                spread_pips=spread_p,
                slippage_pips=slip_p,
                setup_label=case_lbl,
                tp_limiting_factor=techo_lbl,
                p_tp_pct=float(tm_doc.get("p_target_pct")) if tm_doc.get("p_target_pct") is not None else None,
                p_sl_pct=float(tm_doc.get("p_stop_pct")) if tm_doc.get("p_stop_pct") is not None else None,
                expected_r=float(tm_doc.get("avg_r")) if tm_doc.get("avg_r") is not None else None,
                or_high=float(plan_doc.get("or_high") or hit.get("or_high") or 0.0) or None,
                or_low=float(plan_doc.get("or_low") or hit.get("or_low") or 0.0) or None,
                scaled_exit_plan=plan_doc.get("scaled_exit_plan") or order_doc.get("scaled_exit_plan"),
                account_badge=badge,
                vnz_time_str=vnz_time_str,
                digits=digits,
            )
            send_telegram_photo(
                photo_bytes=png_bytes,
                filename=f"open_{clean_sym}_{ticket}.png",
                caption=caption_html,
                reply_markup=reply_markup,
                fallback_to_text=True,
            )
        except Exception as exc:
            print(f"[TradeChartRenderer] Error enviando gráfico de apertura: {exc}")
            send_telegram_message(caption_html, reply_markup=reply_markup)

    threading.Thread(target=_worker, daemon=True).start()


def dispatch_sl_close_chart_telegram_async(
    engine: Any,
    *,
    ticket: int,
    raw_sym: str,
    clean_sym: str,
    side: str,
    volume: float,
    entry_price: float,
    exit_price: float,
    gross_profit: float,
    commission_and_swap: float,
    net_profit: float,
    balance_after: float,
    open_time_mt5: Optional[dt.datetime],
    close_time_mt5: Optional[dt.datetime],
    caption_html: str,
    account_badge: str = "FT-15K",
    vnz_time_str: str = "",
) -> None:
    """
    Genera en segundo plano el gráfico PNG M5 post-mortem cuando toca Stop Loss
    y lo envía a Telegram junto con la alerta `🛑 STOP LOSS (SL)`.
    """
    import threading
    from telegram_notifier import send_telegram_message, send_telegram_photo

    def _worker() -> None:
        try:
            planned_sl: Optional[float] = None
            planned_tp: Optional[float] = None
            setup_lbl = ""
            ent_px = float(entry_price or 0.0)
            side_eff = str(side or "").upper()
            open_dt_eff = open_time_mt5

            # Recuperar plan original desde SQLite de Neon o ai_trade_snapshots si existe
            try:
                from neon_quant_auditor import get_neon_audit_store
                snap = get_neon_audit_store().load_open_snapshot(int(ticket))
                if isinstance(snap, dict):
                    ex = snap.get("execution_telemetry") or {}
                    if ex.get("sl"):
                        planned_sl = float(ex["sl"])
                    if ex.get("tp"):
                        planned_tp = float(ex["tp"])
                    if ent_px <= 0.0 and ex.get("fill_price"):
                        ent_px = float(ex["fill_price"])
                    if not side_eff and snap.get("side"):
                        side_eff = str(snap["side"]).upper()
                    setup_lbl = str(snap.get("case_id") or snap.get("setup") or "")
                    if open_dt_eff is None:
                        ts_s = (snap.get("timestamps") or {}).get("execution_time_mt5")
                        if ts_s:
                            clean_ts = str(ts_s).replace(" MT5", "").strip()
                            try:
                                open_dt_eff = dt.datetime.strptime(clean_ts, "%Y-%m-%d %H:%M:%S")
                            except ValueError:
                                pass
            except Exception:
                pass

            if ent_px <= 0.0 or not side_eff:
                send_telegram_message(caption_html)
                return

            specs = engine.get_symbol_specs(raw_sym) if (engine and raw_sym) else {}
            digits = int(specs.get("digits", 5) or 5)
            pip_size = float(specs.get("pip_size", 0.0001) or 0.0001)
            df_m5 = engine.get_ohlcv(raw_sym, "M5", count=240) if (engine and raw_sym) else None
            if df_m5 is None or len(df_m5) < 5:
                send_telegram_message(caption_html)
                return

            dur_min: Optional[float] = None
            if open_dt_eff is not None and close_time_mt5 is not None:
                dur_min = round(max(0.0, (close_time_mt5 - open_dt_eff).total_seconds() / 60.0), 1)

            png_bytes = render_sl_close_chart(
                df_m5,
                symbol=clean_sym or raw_sym,
                side=side_eff,
                ticket=int(ticket),
                entry_price=ent_px,
                exit_price=float(exit_price),
                planned_sl=planned_sl,
                planned_tp=planned_tp,
                volume=float(volume),
                gross_profit=float(gross_profit),
                commission_and_swap=float(commission_and_swap),
                net_profit=float(net_profit),
                balance_after=float(balance_after),
                open_time_mt5=open_dt_eff,
                close_time_mt5=close_time_mt5,
                duration_minutes=dur_min,
                setup_label=setup_lbl,
                account_badge=account_badge,
                vnz_time_str=vnz_time_str,
                digits=digits,
                pip_size=pip_size,
            )
            send_telegram_photo(
                photo_bytes=png_bytes,
                filename=f"sl_close_{clean_sym}_{int(ticket)}.png",
                caption=caption_html,
                fallback_to_text=True,
            )
        except Exception as exc:
            print(f"[TradeChartRenderer] Error enviando gráfico de cierre SL #{ticket}: {exc}")
            send_telegram_message(caption_html)

    threading.Thread(target=_worker, daemon=True).start()



def dispatch_live_position_chart_telegram_async(
    engine: Any,
    pos: Dict[str, Any],
    chat_id: Optional[str] = None,
) -> None:
    """
    Genera y envía por Telegram (en segundo plano) el gráfico M5 actualizado en vivo
    de una posición abierta (para `/status` y `/audit`), mostrando precio actual, entrada, SL y TP.
    """
    def _worker() -> None:
        try:
            ticket = int(pos.get("ticket") or 0)
            raw_sym = str(pos.get("symbol") or "")
            if ticket <= 0 or not raw_sym:
                return
            df_m5 = engine.get_ohlcv(raw_sym, "M5", count=350)
            if df_m5 is None or len(df_m5) < 25:
                return
            specs = engine.get_symbol_specs(raw_sym) or {}
            digits = int(specs.get("digits", 3 if "JPY" in raw_sym.upper() else 5))
            pip_size = float(specs.get("pip_size", 0.01 if "JPY" in raw_sym.upper() else 0.0001)) or 0.0001
            entry_p = float(pos.get("price_open") or 0.0)
            curr_p = float(pos.get("price_current") or entry_p)
            sl_p = float(pos.get("sl") or 0.0)
            tp_p = float(pos.get("tp") or 0.0)
            vol = float(pos.get("volume") or 0.0)
            side = str(pos.get("side") or "BUY").upper()
            r_mult = float(pos.get("r_multiple") or 0.0)
            net_pnl = float(pos.get("profit") or 0.0) + float(pos.get("swap") or 0.0)
            sl_pips = round(abs(entry_p - sl_p) / pip_size, 1) if (sl_p > 0 and entry_p > 0) else 0.0
            tp_pips = round(abs(tp_p - entry_p) / pip_size, 1) if (tp_p > 0 and entry_p > 0) else 0.0
            rr_val = round(tp_pips / sl_pips, 2) if sl_pips > 0 else 1.5
            vnz_str = (dt.datetime.now(dt.timezone.utc) - dt.timedelta(hours=4)).strftime("%I:%M:%S %p")

            scaled_plan_live = None
            if rr_val >= 2.0 and sl_p > 0 and entry_p > 0:
                init_r_d = abs(entry_p - sl_p)
                tp1_live_px = (entry_p + 1.25 * init_r_d) if side == "BUY" else (entry_p - 1.25 * init_r_d)
                scaled_plan_live = {"enabled": True, "tp1_price": round(tp1_live_px, digits), "tp1_r": 1.25}

            png_bytes = render_open_trade_chart(
                df_m5,
                symbol=raw_sym,
                side=side,
                ticket=ticket,
                entry_price=entry_p,
                planned_entry=entry_p,
                sl=sl_p,
                tp=tp_p,
                sl_pips=sl_pips,
                tp_pips=tp_pips,
                rr_ratio=rr_val,
                volume=vol,
                risk_usd=0.0,
                risk_pct=0.5,
                potential_profit_usd=0.0,
                setup_label="EN VIVO",
                scaled_exit_plan=scaled_plan_live,
                vnz_time_str=vnz_str,
                digits=digits,
            )
            icon = "🟢" if net_pnl >= 0 else "🔴"
            cap = (
                f"📸 <b>GRÁFICO EN VIVO · #{ticket} {raw_sym} ({side})</b>\n"
                f"• <b>Entrada ➔ Actual:</b> <code>{_fmt_price(entry_p, digits)}</code> ➔ <code>{_fmt_price(curr_p, digits)}</code>\n"
                f"• <b>Flotante:</b> {icon} <b>${net_pnl:+.2f} USD</b> (<code>{r_mult:+.2f}R</code>) | "
                f"<b>SL:</b> <code>{_fmt_price(sl_p, digits)}</code> | <b>TP:</b> <code>{_fmt_price(tp_p, digits)}</code>"
            )
            from telegram_notifier import send_telegram_photo
            send_telegram_photo(
                photo_bytes=png_bytes,
                filename=f"live_{ticket}_{raw_sym}.png",
                caption=cap,
                chat_id=chat_id,
                fallback_to_text=True,
            )
        except Exception as exc:
            print(f"[TradeChartRenderer] Aviso enviando gráfico en vivo #{pos.get('ticket')}: {exc}")

    threading.Thread(target=_worker, name=f"LiveChart-{pos.get('ticket', 0)}", daemon=True).start()
