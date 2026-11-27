"""
Módulo de Notificaciones por Telegram para SuperMetaTrader
Permite enviar alertas en tiempo real al canal/chat privado del trader.
Incluye filtros inteligentes para evitar spam continuo cuando los mercados están en rango.
"""

from __future__ import annotations

import atexit
import html
import json
import os
import re
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone, timedelta
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

if os.name == "nt":
    import msvcrt
else:
    msvcrt = None  # type: ignore[assignment]
    try:
        import fcntl
    except ImportError:
        fcntl = None  # type: ignore[assignment]

from dotenv import load_dotenv
from learning_engine import (
    CONFIG_FILE_LOCK,
    MT5_GLOBAL_LOCK,
    PROP_FIRM_RISK_PCT_LOCK,
    clean_symbol,
    get_account_badge,
    get_learning_engine,
    is_real_trade_close_deal,
    update_json_atomic,
    write_json_atomic_durable,
)
from strategy_spec import STRATEGY_VERSION, build_strategy_manual_pages

# Asegurar carga del archivo .env
_env_path = Path(__file__).resolve().parent / ".env"
load_dotenv(dotenv_path=_env_path, override=True)

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "").strip()
DEFAULT_WATCHLIST: List[str] = ["EURUSD", "GBPUSD", "USDJPY", "USDCAD", "US100"]


def _redact_bot_token(text: Any, token: Optional[str] = None) -> str:
    """Enmascara cualquier aparición del token del bot de Telegram antes de imprimir logs o errores."""
    s = str(text or "")
    toks = {t for t in (token, os.getenv("TELEGRAM_BOT_TOKEN"), TELEGRAM_BOT_TOKEN) if t}
    for t in toks:
        s = s.replace(t, "[REDACTED_TG_TOKEN]")
    s = re.sub(r"(https?://api\.telegram\.org/bot)[^/\s]+", r"\1[REDACTED_TG_TOKEN]", s)
    return s


def read_json_safe(path: Path, default: Any = None) -> Any:
    """Lee de forma segura un archivo JSON (bajo CONFIG_FILE_LOCK si es config.json)."""
    target = Path(path)
    if str(target.name).lower() == "config.json":
        with CONFIG_FILE_LOCK:
            try:
                if target.exists():
                    with open(target, "r", encoding="utf-8") as f:
                        return json.load(f)
            except Exception:
                pass
            return default
    try:
        if target.exists():
            with open(target, "r", encoding="utf-8") as f:
                return json.load(f)
    except Exception:
        pass
    return default


def write_json_atomic(path: Path, data: Any) -> None:
    """Escribe de forma atómica y durable (fsync + temp único por hilo) un archivo JSON."""
    try:
        write_json_atomic_durable(path, data)
    except Exception as exc:
        print(f"[TelegramNotifier] Error guardando JSON {path}: {exc}")


def format_clean_price(val: float) -> str:
    """Formatea precios a 5 decimales quitando ceros innecesarios sin artefactos de precisión flotante."""
    if val <= 0:
        return "<i>Sin valor</i>"
    s = f"{val:.5f}".rstrip("0").rstrip(".")
    return f"<code>{s}</code>"


def send_telegram_message(
    text: str,
    parse_mode: str = "HTML",
    token: Optional[str] = None,
    chat_id: Optional[str] = None,
    reply_markup: Optional[Dict[str, Any]] = None,
    timeout: int = 8,
) -> bool:
    """Envía un mensaje de texto formateado por la API de Telegram con soporte para inline keyboards."""
    bot_token = token or os.getenv("TELEGRAM_BOT_TOKEN") or TELEGRAM_BOT_TOKEN
    target_chat = chat_id or os.getenv("TELEGRAM_CHAT_ID") or TELEGRAM_CHAT_ID

    if not bot_token or not target_chat:
        return False

    url = f"https://api.telegram.org/bot{bot_token}/sendMessage"
    payload: Dict[str, Any] = {
        "chat_id": target_chat,
        "text": text,
        "disable_web_page_preview": True,
    }
    if parse_mode:
        payload["parse_mode"] = parse_mode
    if reply_markup is not None:
        payload["reply_markup"] = reply_markup

    try:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as response:
            return response.status == 200
    except Exception as exc:
        print(f"[TelegramNotifier] Error enviando mensaje a Telegram: {_redact_bot_token(exc, bot_token)}")
        return False


def answer_callback_query(
    callback_query_id: str,
    text: Optional[str] = None,
    token: Optional[str] = None,
) -> bool:
    """Responde al callback de un botón pulsado en Telegram para quitar el spinner."""
    bot_token = token or os.getenv("TELEGRAM_BOT_TOKEN") or TELEGRAM_BOT_TOKEN
    if not bot_token or not callback_query_id:
        return False
    url = f"https://api.telegram.org/bot{bot_token}/answerCallbackQuery"
    payload = {"callback_query_id": callback_query_id}
    if text:
        payload["text"] = text
    try:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status == 200
    except Exception:
        return False


def send_telegram_chat_action(
    action: str = "typing",
    chat_id: Optional[str] = None,
    token: Optional[str] = None,
) -> bool:
    """Muestra indicador de actividad ('typing') en Telegram mientras responde la IA."""
    bot_token = token or os.getenv("TELEGRAM_BOT_TOKEN") or TELEGRAM_BOT_TOKEN
    target_chat = chat_id or os.getenv("TELEGRAM_CHAT_ID") or TELEGRAM_CHAT_ID
    if not bot_token or not target_chat:
        return False
    url = f"https://api.telegram.org/bot{bot_token}/sendChatAction"
    payload = {"chat_id": target_chat, "action": action}
    try:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=4) as resp:
            return resp.status == 200
    except Exception:
        return False


def send_telegram_message_async(
    text: str,
    parse_mode: str = "HTML",
    reply_markup: Optional[Dict[str, Any]] = None,
    chat_id: Optional[str] = None,
) -> None:
    """Envía el mensaje en un hilo en segundo plano para no demorar el pipeline de trading."""
    thread = threading.Thread(
        target=send_telegram_message,
        kwargs={"text": text, "parse_mode": parse_mode, "reply_markup": reply_markup, "chat_id": chat_id},
        daemon=True,
    )
    thread.start()


def split_telegram_html_chunks(text: str, max_len: int = 3850) -> List[str]:
    """
    Divide texto HTML largo en bloques <= `max_len` respetando saltos de línea y
    balanceando etiquetas HTML básicas (`<b>`, `<i>`, `<code>`, `<pre>`) entre partes
    para que Telegram nunca trunque ni devuelva HTTP 400.
    """
    raw = str(text or "")
    if len(raw) <= max_len:
        return [raw]

    tag_re = re.compile(r"<(/?)(b|i|code|pre)\b[^>]*>", re.IGNORECASE)

    def _open_stack(s: str) -> List[str]:
        stack: List[str] = []
        for m in tag_re.finditer(s):
            is_close = m.group(1) == "/"
            tag = m.group(2).lower()
            if not is_close:
                stack.append(tag)
            elif tag in stack:
                # Pop last matching tag
                for idx in range(len(stack) - 1, -1, -1):
                    if stack[idx] == tag:
                        stack.pop(idx)
                        break
        return stack

    chunks: List[str] = []
    remaining = raw
    carry_open: List[str] = []

    while remaining:
        prefix = "".join(f"<{t}>" for t in carry_open)
        budget = max(400, max_len - len(prefix) - 48)
        if len(remaining) <= budget:
            piece = prefix + remaining
            open_after = _open_stack(piece)
            suffix = "".join(f"</{t}>" for t in reversed(open_after))
            chunks.append(piece + suffix)
            break

        window = remaining[:budget]
        # Evitar cortar dentro de una etiqueta HTML `<...`
        last_lt = window.rfind("<")
        last_gt = window.rfind(">")
        if last_lt > last_gt:
            window = window[:last_lt]
        # Evitar cortar dentro de una entidad HTML `&amp;`, `&lt;`, `&#123;`
        last_amp = window.rfind("&")
        last_semi = window.rfind(";")
        if last_amp > last_semi and (len(window) - last_amp) <= 12:
            window = window[:last_amp]

        cut = window.rfind("\n\n")
        if cut < int(budget * 0.45):
            cut = window.rfind("\n")
        if cut < int(budget * 0.45):
            cut = window.rfind(" ")
        if cut <= 0:
            cut = len(window)

        body = remaining[:cut].rstrip()
        remaining = remaining[cut:].lstrip("\n")
        piece = prefix + body
        open_after = _open_stack(piece)
        suffix = "".join(f"</{t}>" for t in reversed(open_after))
        chunks.append(piece + suffix)
        carry_open = open_after

    if len(chunks) > 1:
        total = len(chunks)
        labeled: List[str] = []
        for idx, ch in enumerate(chunks, 1):
            hdr = f"<i>[Parte {idx}/{total}]</i>\n"
            if len(hdr) + len(ch) <= 4060:
                labeled.append(hdr + ch)
            else:
                labeled.append(ch)
        return labeled
    return chunks


def send_telegram_long_html(
    text: str,
    parse_mode: str = "HTML",
    token: Optional[str] = None,
    chat_id: Optional[str] = None,
    reply_markup: Optional[Dict[str, Any]] = None,
    timeout: int = 12,
    max_chunk_len: int = 3850,
) -> bool:
    """Envía contenido HTML de longitud arbitraria paginándolo automáticamente sin recortes."""
    chunks = split_telegram_html_chunks(text, max_len=max_chunk_len)
    all_ok = True
    for idx, ch in enumerate(chunks):
        kb = reply_markup if idx == len(chunks) - 1 else None
        ok = send_telegram_message(
            ch,
            parse_mode=parse_mode,
            token=token,
            chat_id=chat_id,
            reply_markup=kb,
            timeout=timeout,
        )
        if not ok and parse_mode == "HTML":
            # Fallback plano sin parse_mode si una entidad HTML anómala falló
            plain = re.sub(r"<[^>]+>", "", ch)[:4050]
            ok = send_telegram_message(
                plain,
                parse_mode="",
                token=token,
                chat_id=chat_id,
                reply_markup=kb,
                timeout=timeout,
            )
        all_ok = all_ok and ok
        if idx < len(chunks) - 1:
            time.sleep(0.25)
    return all_ok


def send_telegram_document(
    content: bytes,
    filename: str,
    caption: str = "",
    token: Optional[str] = None,
    chat_id: Optional[str] = None,
    timeout: int = 15,
) -> bool:
    """Envía un archivo adjunto (ej. `.txt` con `antigravity_fix_prompt` >3800 chars) vía `sendDocument`."""
    bot_token = token or os.getenv("TELEGRAM_BOT_TOKEN") or TELEGRAM_BOT_TOKEN
    target_chat = chat_id or os.getenv("TELEGRAM_CHAT_ID") or TELEGRAM_CHAT_ID
    if not bot_token or not target_chat:
        return False

    boundary = f"----SuperMT5Boundary{int(time.time() * 1000)}"
    parts: List[bytes] = []

    def _add_field(name: str, value: str) -> None:
        parts.append(
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="{name}"\r\n\r\n'
            f"{value}\r\n".encode("utf-8")
        )

    _add_field("chat_id", str(target_chat))
    if caption:
        _add_field("caption", caption[:1000])
        _add_field("parse_mode", "HTML")

    safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", filename or "antigravity_fix_prompt.txt")
    parts.append(
        (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="document"; filename="{safe_name}"\r\n'
            f"Content-Type: text/plain; charset=utf-8\r\n\r\n"
        ).encode("utf-8")
        + content
        + b"\r\n"
    )
    parts.append(f"--{boundary}--\r\n".encode("utf-8"))
    body = b"".join(parts)

    url = f"https://api.telegram.org/bot{bot_token}/sendDocument"
    try:
        req = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status == 200
    except Exception as exc:
        print(f"[TelegramNotifier] Error enviando documento a Telegram: {_redact_bot_token(exc, bot_token)}")
        return False


def send_telegram_photo(
    photo_bytes: bytes,
    filename: str = "trade_chart.png",
    caption: str = "",
    parse_mode: str = "HTML",
    token: Optional[str] = None,
    chat_id: Optional[str] = None,
    reply_markup: Optional[Dict[str, Any]] = None,
    timeout: int = 20,
    fallback_to_text: bool = True,
) -> bool:
    """
    Envía una imagen PNG a Telegram vía `sendPhoto` con pie de foto HTML y botones inline opcionales.
    - Si el pie de foto supera el límite de Telegram (1,024 chars texto plano), envía la foto con
      un resumen breve y el texto completo justo después para nunca truncar información.
    - Si `sendPhoto` falla y `fallback_to_text=True`, reenvía el mensaje de texto automáticamente.
    """
    bot_token = token or os.getenv("TELEGRAM_BOT_TOKEN") or TELEGRAM_BOT_TOKEN
    target_chat = chat_id or os.getenv("TELEGRAM_CHAT_ID") or TELEGRAM_CHAT_ID
    if not bot_token or not target_chat:
        return False

    if not photo_bytes:
        if fallback_to_text and caption:
            return send_telegram_message(
                caption, parse_mode=parse_mode, token=bot_token, chat_id=target_chat, reply_markup=reply_markup
            )
        return False

    plain_len = len(re.sub(r"<[^>]+>", "", caption or ""))
    caption_too_long = plain_len > 1000
    photo_caption = "" if caption_too_long else (caption or "")
    photo_markup = None if caption_too_long else reply_markup

    boundary = f"----SuperMT5Photo{int(time.time() * 1000)}"
    parts: List[bytes] = []

    def _add_field(name: str, value: str) -> None:
        parts.append(
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="{name}"\r\n\r\n'
            f"{value}\r\n".encode("utf-8")
        )

    _add_field("chat_id", str(target_chat))
    if photo_caption:
        _add_field("caption", photo_caption)
        if parse_mode:
            _add_field("parse_mode", parse_mode)
    if photo_markup is not None:
        _add_field("reply_markup", json.dumps(photo_markup, ensure_ascii=False))

    safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", filename or "trade_chart.png")
    if not safe_name.lower().endswith(".png"):
        safe_name += ".png"
    parts.append(
        (
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="photo"; filename="{safe_name}"\r\n'
            f"Content-Type: image/png\r\n\r\n"
        ).encode("utf-8")
        + photo_bytes
        + b"\r\n"
    )
    parts.append(f"--{boundary}--\r\n".encode("utf-8"))
    body = b"".join(parts)

    url = f"https://api.telegram.org/bot{bot_token}/sendPhoto"
    ok_photo = False
    try:
        req = urllib.request.Request(
            url,
            data=body,
            headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            ok_photo = resp.status == 200
    except Exception as exc:
        print(f"[TelegramNotifier] Error enviando foto a Telegram: {_redact_bot_token(exc, bot_token)}")
        ok_photo = False

    if ok_photo and caption_too_long and caption:
        time.sleep(0.25)
        send_telegram_message(
            caption, parse_mode=parse_mode, token=bot_token, chat_id=target_chat, reply_markup=reply_markup
        )
        return True

    if (not ok_photo) and fallback_to_text and caption:
        return send_telegram_message(
            caption, parse_mode=parse_mode, token=bot_token, chat_id=target_chat, reply_markup=reply_markup
        )
    return ok_photo


def send_telegram_photo_async(
    photo_bytes: bytes,
    filename: str = "trade_chart.png",
    caption: str = "",
    parse_mode: str = "HTML",
    token: Optional[str] = None,
    chat_id: Optional[str] = None,
    reply_markup: Optional[Dict[str, Any]] = None,
) -> None:
    """Envía una imagen PNG a Telegram en hilo secundario sin bloquear el bucle de trading."""
    t = threading.Thread(
        target=send_telegram_photo,
        kwargs={
            "photo_bytes": photo_bytes,
            "filename": filename,
            "caption": caption,
            "parse_mode": parse_mode,
            "token": token,
            "chat_id": chat_id,
            "reply_markup": reply_markup,
        },
        daemon=True,
    )
    t.start()


class TelegramAlertManager:
    """
    Gestiona el envío de alertas de los 11 Agentes sin spam ni contradicciones:
    - Ejecución real MT5 -> notificación inmediata.
    - PASS validado -> notificación debounced.
    - Suprime bloqueos rutinarios por horario, fin de semana, rollover, cooldown, correlación y máx posiciones.
    - Nunca etiqueta un BLOCK como 'SEÑAL TRIGGERED'.
    """

    _SUPPRESSED_ROUTINE_KEYS = (
        "session_filter",
        "weekend_closed",
        "rollover_filter",
        "pre_open_filter",
        "friday_cutoff",
        "first_minute_guard",
        "same_minute_correlation",
        "cooldown_guard",
        "reentry_cooldown",
        "reentry_limit",
        "max_positions",
    )

    def __init__(self, debounce_seconds: int = 600) -> None:
        self.debounce_seconds = debounce_seconds
        self.last_alerts: Dict[str, float] = {}
        self.notified_duplicates: set[str] = set()
        self.notified_block_types: set[str] = set()
        self.dll_alerted_date: Optional[str] = None
        self.target_locked_alerted: bool = False

    def should_notify(self, res: Dict[str, Any]) -> Tuple[bool, str]:
        """Evalúa si la iteración actual merece alerta en Telegram."""
        broker_doc = res.get("agent_08_broker", {})
        risk_doc = res.get("agent_07_risk", {})
        entry_doc = res.get("agent_03_entry", {})
        raw_sym = str(res.get("symbol", "UNKNOWN")).upper()
        sym = clean_symbol(raw_sym)
        reasons = risk_doc.get("reasons", []) or []
        reasons_low = " | ".join(str(r).lower() for r in reasons)

        is_duplicate = "duplicate" in reasons_low
        is_dll = "daily_loss_limit" in reasons_low or "daily_sl_limit" in reasons_low
        is_target_lock = bool(risk_doc.get("target_locked")) or ("target_lock" in reasons_low)

        # 1. Orden ejecutada real -> SIEMPRE notificar
        if broker_doc.get("executed"):
            self.notified_duplicates.discard(sym)
            self.notified_block_types = {k for k in self.notified_block_types if not k.startswith(f"{sym}|")}
            return True, f"ORDEN_EJECUTADA_{sym}"

        # 2. Escudo Post-Meta -> 1 alerta ejecutiva
        if is_target_lock:
            if self.target_locked_alerted:
                return False, f"SUPPRESSED_TARGET_LOCK_{sym}"
            self.target_locked_alerted = True
            return True, "TARGET_LOCK_REACHED"

        # 3. DLL diario (-2.00% o max SLs) -> 1 alerta por fecha de servidor MT5
        if is_dll:
            srv_time = str(risk_doc.get("server_time") or "")
            day_key = srv_time[:10] if len(srv_time) >= 10 else datetime.now(timezone.utc).date().isoformat()
            if self.dll_alerted_date == day_key:
                return False, f"SUPPRESSED_DLL_{sym}"
            self.dll_alerted_date = day_key
            return True, "DLL_LIMIT_REACHED"

        # 4. Suprimir spam por bloqueos rutinarios (horario, viernes 15h, cooldown, max_positions, correlación)
        if risk_doc.get("verdict") == "BLOCK":
            if any(k in reasons_low for k in self._SUPPRESSED_ROUTINE_KEYS):
                return False, f"SUPPRESSED_ROUTINE_{sym}"

        # 5. Señal duplicada (posición abierta en el mismo par) -> máx 1 aviso
        if is_duplicate:
            if sym in self.notified_duplicates:
                return False, f"SUPPRESSED_DUPLICATE_{sym}"
            self.notified_duplicates.add(sym)
            return True, f"DUPLICATE_ONCE_{sym}"
        self.notified_duplicates.discard(sym)

        # 6. PASS validado (solo si existe gatillo TRIGGERED real) -> notificación prioritaria debounced
        status_up = str(entry_doc.get("status", "")).upper()
        if risk_doc.get("verdict") == "PASS" and "TRIGGER" in status_up:
            self.notified_block_types = {k for k in self.notified_block_types if not k.startswith(f"{sym}|")}
            key = f"PASS_{sym}"
            now = time.time()
            if now - self.last_alerts.get(key, 0) > self.debounce_seconds:
                self.last_alerts[key] = now
                return True, "OPORTUNIDAD_PASS"
            return False, "DEBOUNCED_PASS"

        # 7. Gatillo BLOCK no rutinario (ej. spread alto o margen >35%) -> máx 1 aviso por tipo/símbolo
        status = status_up
        if "TRIGGER" in status and risk_doc.get("verdict") == "BLOCK":
            block_types = sorted({str(r).split(":")[0].strip().lower() for r in reasons if str(r).strip()}) or ["block"]
            block_key = f"{sym}|{'+'.join(block_types)}"
            if block_key in self.notified_block_types:
                return False, f"SUPPRESSED_BLOCK_ONCE_{sym}"
            self.notified_block_types.add(block_key)
            return True, f"BLOCK_ONCE_{sym}"

        return False, "NO_ACTIONABLE_EVENT"

    def format_report_message(self, res: Dict[str, Any], cycle_num: int, vnz_time: str, notify_reason: str = "") -> str:
        """Formatea el REPORTE CENTINELA limpio para pantalla móvil sin duplicación ni falsos TRIGGERED."""
        risk_doc = res.get("agent_07_risk", {})
        cfg = res.get("config", {})
        badge = html.escape(str(risk_doc.get("account_badge") or get_account_badge(cfg)))

        if notify_reason == "DLL_LIMIT_REACHED":
            dd_cap_pct = float(risk_doc.get("daily_loss_limit_pct") or 2.00)
            dd_pct = float(risk_doc.get("daily_dd_used_pct") or dd_cap_pct)
            sl_cnt = int(risk_doc.get("daily_sl_count") or 0)
            return (
                f"🛑 <b>DISYUNTOR DIARIO (DLL) ACTIVADO · [{badge}]</b>\n"
                f"━━━━━━━━━━━━━━\n"
                f"• <b>Pérdida diaria:</b> <code>-{dd_pct:.2f}% / {dd_cap_pct:.2f}%</code> (SLs hoy: {sl_cnt})\n"
                f"• <b>Acción:</b> Nuevas entradas bloqueadas hasta las <b>00:00 Server Time MT5</b>.\n"
                f"• <b>Posiciones abiertas:</b> Protegidas por SL/BE+ automático.\n"
                f"⏱ <i>{vnz_time} VNZ</i>"
            )

        if notify_reason == "TARGET_LOCK_REACHED":
            prog_pct = float(risk_doc.get("phase_progress_pct") or 0.0)
            tgt_pct = float(risk_doc.get("phase_target_pct") or 8.0)
            return (
                f"🏆 <b>META DE FASE ALCANZADA · [{badge}]</b>\n"
                f"━━━━━━━━━━━━━━\n"
                f"• <b>Progreso:</b> <b>+{prog_pct:.2f}%</b> / +{tgt_pct:.2f}%\n"
                f"• <b>Escudo Post-Meta:</b> Bot pausado automáticamente para proteger la fase aprobada."
            )

        raw_sym = str(res.get("symbol", "N/A"))
        sym = html.escape(clean_symbol(raw_sym))
        hit = res.get("selected_scanner_hit", {})
        entry_doc = res.get("agent_03_entry", {})
        plan_doc = res.get("agent_04_exit", {})
        tm_doc = res.get("agent_05_timemachine", {})
        orders = res.get("agent_06_budget", {}).get("orders", [{}])
        order_doc = orders[0] if orders else {}
        broker_doc = res.get("agent_08_broker", {})
        analyst_doc = res.get("agent_10_analyst", {})

        is_pass = risk_doc.get("verdict") == "PASS"
        is_executed = bool(broker_doc.get("executed", False)) and is_pass
        reasons = risk_doc.get("reasons", [])
        is_duplicate = any("duplicate" in str(r).lower() for r in reasons)
        status = html.escape(str(entry_doc.get("status", "N/A")))

        if is_executed:
            header_icon = f"✅ <b>ORDEN EJECUTADA · [{badge}]</b>"
        elif is_pass:
            header_icon = f"🟢 <b>SEÑAL VALIDADA (PASS) · [{badge}]</b>"
        elif is_duplicate:
            header_icon = f"⚠️ <b>SEÑAL DUPLICADA (1er AVISO) · [{badge}]</b>"
        else:
            header_icon = f"🚫 <b>SEÑAL BLOQUEADA · [{badge}]</b>"

        verdict_str = (
            "<b>PASS ✓</b>"
            if is_pass
            else f"<b>BLOCK</b> (<i>{html.escape('; '.join(str(r) for r in reasons))}</i>)"
        )
        exec_str = ""
        if is_executed:
            exec_str = f"\n🚀 <b>Ticket MT5:</b> <code>#{broker_doc.get('order_ticket')}</code>"
            if broker_doc.get("slippage_pips") is not None and broker_doc.get("latency_ms") is not None:
                exec_str += (
                    f" | Fill=<code>{broker_doc.get('fill_price')}</code>"
                    f" | Slip=<code>{float(broker_doc.get('slippage_pips', 0.0)):+.2f}p</code>"
                    f" ({broker_doc.get('latency_ms')}ms)"
                )

        avg_r = float(tm_doc.get("avg_r", 0.0))
        p_tp1_v = float(tm_doc.get("p_tp1_pct", tm_doc.get("p_target_pct", 0.0)))
        case_id_txt = str(plan_doc.get("case_id") or order_doc.get("case_id") or "")
        setup_str = str(hit.get("setup", "")).lower()
        if case_id_txt:
            engine_tag = case_id_txt
        elif "bb_ema_wick" in setup_str or hit.get("is_bb_wick_signal"):
            engine_tag = "BB+EMA Wick Sniper"
        elif "range" in setup_str or hit.get("is_range_signal"):
            engine_tag = "VWAP Range MR"
        else:
            engine_tag = "ORB 15m DST"

        sep = plan_doc.get("scaled_exit_plan") or order_doc.get("scaled_exit_plan") or {}
        rr_plan_val = float(plan_doc.get("reward_risk") or order_doc.get("reward_risk") or 0.0)
        if sep.get("enabled") and float(sep.get("tp1_price") or 0.0) > 0 and rr_plan_val >= (2.0 - 1e-6):
            tp_line_txt = (
                f"TP1(50%)=<code>{sep.get('tp1_price')}</code> ({sep.get('tp1_r')}R) ➔ "
                f"TP2=<code>{plan_doc.get('target', 0)}</code> (1:{plan_doc.get('reward_risk', 0)})"
            )
            tm_line_txt = (
                f"P(TP1)=<b>{p_tp1_v}%</b> | P(TP2)=<b>{tm_doc.get('p_target_pct', 0)}%</b> | "
                f"P(SL)=<b>{tm_doc.get('p_stop_pct', 0)}%</b> | E[R]=<b>{avg_r:+.2f}R</b>"
            )
        else:
            tp_line_txt = f"TP=<code>{plan_doc.get('target', 0)}</code> (1:{plan_doc.get('reward_risk', 0)} · Único)"
            tm_line_txt = (
                f"P(TP)=<b>{tm_doc.get('p_target_pct', 0)}%</b> | "
                f"P(SL)=<b>{tm_doc.get('p_stop_pct', 0)}%</b> | E[R]=<b>{avg_r:+.2f}R</b>"
            )

        spread_pips = float(risk_doc.get("spread_pips") or broker_doc.get("spread_pips") or 0.0)
        est_comm = float(risk_doc.get("estimated_commission_usd") or order_doc.get("estimated_commission_usd") or 0.0)
        risk_pct = float(risk_doc.get("risk_pct_applied") or PROP_FIRM_RISK_PCT_LOCK)
        dd_used_pct = float(risk_doc.get("daily_dd_used_pct") or 0.0)
        dd_cap_pct = float(risk_doc.get("daily_loss_limit_pct") or 2.00)
        static_cushion_usd = float(risk_doc.get("static_dd_cushion_usd") or 0.0)
        static_cushion_pct = float(risk_doc.get("static_dd_cushion_pct") or 0.0)
        lim_factor = html.escape(str(plan_doc.get("tp_limiting_factor") or "N/A"))

        analyst_txt = str(analyst_doc.get("executive_synthesis", "")).strip()

        return (
            f"{header_icon}\n"
            f"━━━━━━━━━━━━━━\n"
            f"⏱ <b>Ciclo #{cycle_num}</b> ({vnz_time} VNZ · <code>0 ms LLM pre-trade</code>)\n"
            f"🎯 <b>01 Scanner + 03 Entry:</b> <code>{sym}</code> ({html.escape(engine_tag)} · {hit.get('side', '')} · <b>{status}</b>)\n"
            f"📐 <b>04 Plan v3.0:</b> Ent=<code>{plan_doc.get('entry', 0)}</code> | SL=<code>{plan_doc.get('stop', 0)}</code> ({plan_doc.get('sl_pips', 0)}p)\n"
            f"🪜 <b>Salidas:</b> {tp_line_txt} | Techo=<code>{lim_factor}</code>\n"
            f"🔮 <b>05 Máquina del Tiempo:</b> {tm_line_txt}\n"
            f"💰 <b>06 Budget (Fijo):</b> Lotes=<code>{order_doc.get('volume', 0.0):.2f}</code> | Riesgo=<b>{risk_pct:.2f}%</b> (<b>${order_doc.get('max_loss_usd', 0.0):.2f}</b>) | TP2=<b>+${order_doc.get('potential_profit_usd', 0.0):.2f}</b>\n"
            f"📊 <b>Costes Live:</b> Spread=<code>{spread_pips:.2f}p</code> | Com. est.=<code>${est_comm:.2f}</code>\n"
            f"🛡️ <b>07 Risk Guard:</b> {verdict_str}\n"
            f"📉 <b>DD Diario:</b> <code>{dd_used_pct:.2f}% / {dd_cap_pct:.2f}%</code> | <b>Colchón -8%:</b> <code>${static_cushion_usd:,.2f}</code> (<code>{static_cushion_pct:.2f}%</code>)\n"
            f"📡 <b>08 Broker:</b> check={'OK' if broker_doc.get('mt5_order_check_valid') else 'NO'}{exec_str}\n"
            f"🧠 <b>10 Analyst:</b> {html.escape(analyst_txt)}"
        )


# Instancia global compartida
alert_manager = TelegramAlertManager(debounce_seconds=600)


def edit_telegram_message_text(
    text: str,
    chat_id: str,
    message_id: int,
    parse_mode: str = "HTML",
    reply_markup: Optional[Dict[str, Any]] = None,
    token: Optional[str] = None,
    timeout: int = 8,
) -> bool:
    """Edita el texto y los botones inline de un mensaje existente en Telegram."""
    bot_token = token or os.getenv("TELEGRAM_BOT_TOKEN") or TELEGRAM_BOT_TOKEN
    if not bot_token or not chat_id or not message_id:
        return False

    url = f"https://api.telegram.org/bot{bot_token}/editMessageText"
    payload: Dict[str, Any] = {
        "chat_id": chat_id,
        "message_id": message_id,
        "text": text,
        "parse_mode": parse_mode,
        "disable_web_page_preview": True,
    }
    if reply_markup is not None:
        payload["reply_markup"] = reply_markup

    try:
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=data,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as response:
            return response.status == 200
    except Exception as exc:
        print(f"[TelegramNotifier] Error editando mensaje en Telegram: {_redact_bot_token(exc, bot_token)}")
        return False


def get_next_killzone_info(session_open_only: Optional[bool] = None) -> Dict[str, Any]:
    """Calcula si estamos en una ventana activa (Dual DST ORB/Range o Killzone) sincronizada con sentinel_automation."""
    cfg = read_json_safe(Path(__file__).resolve().parent / "trader" / "config.json", {})
    if session_open_only is None:
        session_open_only = bool(cfg.get("session_open_hours_only", True))
    enable_range = bool(cfg.get("enable_range_strategy", True))

    now_utc = datetime.now(timezone.utc)
    now_ven = now_utc - timedelta(hours=4)
    weekday = now_ven.weekday()
    hour = now_ven.hour
    minute = now_ven.minute
    cur_dec = hour + minute / 60.0

    dst_prof = None
    try:
        from economic_calendar import get_dst_session_profile
        dst_prof = get_dst_session_profile(now_utc)
    except Exception:
        dst_prof = None

    is_us_dst = int(dst_prof.get("ny_offset_h", -5)) == -4 if dst_prof else False
    market_boundary_vnz = 17.0 if is_us_dst else 18.0
    reopen_str = "Domingo 05:00 PM VNZ" if is_us_dst else "Domingo 06:00 PM VNZ"

    # Fin de semana sincronizado con DST de NY (17:00 VNZ en EDT / 18:00 VNZ en EST)
    if (
        weekday == 5
        or (weekday == 4 and cur_dec >= market_boundary_vnz)
        or (weekday == 6 and cur_dec < market_boundary_vnz)
    ):
        return {
            "in_kz": False,
            "is_weekend": True,
            "is_friday_cutoff": False,
            "session_open_only": bool(session_open_only),
            "next_name": "Reapertura de Mercado",
            "next_time": reopen_str,
            "time_left": "Fin de Semana",
            "now_ven": now_ven.strftime("%I:%M %p"),
        }

    # Corte preventivo de viernes (`friday_cutoff_vnz`, ej. 15:00 VNZ): sin más entradas hasta reapertura del domingo
    raw_fri_cut = str(cfg.get("friday_cutoff_vnz", "15:00") or "15:00").strip()
    fri_cut_dec = 15.0
    try:
        fp = raw_fri_cut.split(":")
        fri_cut_dec = int(fp[0]) + (int(fp[1]) / 60.0 if len(fp) > 1 else 0.0)
    except Exception:
        fri_cut_dec = 15.0
    if weekday == 4 and cur_dec >= fri_cut_dec:
        return {
            "in_kz": False,
            "is_weekend": False,
            "is_friday_cutoff": True,
            "session_open_only": bool(session_open_only),
            "next_name": "Reapertura de Mercado",
            "next_time": reopen_str,
            "time_left": "Corte Viernes",
            "now_ven": now_ven.strftime("%I:%M %p"),
        }

    if session_open_only:
        if dst_prof is not None:
            kz_list = []
            for h_ini, m_ini, h_fin, m_fin, lbl, _syms in dst_prof["windows_vnz"]:
                s_dt = now_ven.replace(hour=h_ini, minute=m_ini, second=0, microsecond=0)
                e_dt = now_ven.replace(hour=h_fin, minute=m_fin, second=0, microsecond=0)
                kz_list.append((
                    h_ini + m_ini / 60.0,
                    h_fin + m_fin / 60.0,
                    s_dt.strftime("%I:%M %p"),
                    e_dt.strftime("%I:%M %p"),
                    lbl,
                ))
        else:
            kz_list = [
                (3.0, 4.0, "03:00 AM", "04:00 AM", "Londres Post-Apertura"),
                (9.0, 11.0, "09:00 AM", "11:00 AM", "NY Post-Apertura"),
                (21.0, 23.0, "09:00 PM", "11:00 PM", "Tokio Post-Apertura"),
            ]
    else:
        kz_list = [
            (3.0, 6.5, "03:00 AM", "06:30 AM", "Londres (Bancos Europeos)"),
            (8.0, 11.5, "08:00 AM", "11:30 AM", "NY-London Overlap (Máxima Liquidez)"),
            (13.5, 16.0, "01:30 PM", "04:00 PM", "Wall Street Cierre"),
            (20.0, 23.5, "08:00 PM", "11:30 PM", "Tokio Flow (Sesión Asiática)"),
        ]

    for s, e, s_str, e_str, name in kz_list:
        if s <= cur_dec < e:
            rem_mins = int((e - cur_dec) * 60)
            return {
                "in_kz": True,
                "is_weekend": False,
                "session_open_only": bool(session_open_only),
                "name": name,
                "time_str": f"{s_str} - {e_str}",
                "rem_str": f"Restan {rem_mins} min (Cierre {e_str} VNZ)",
                "now_ven": now_ven.strftime("%I:%M %p"),
            }

    if session_open_only and dst_prof is not None:
        is_rollover = bool(dst_prof.get("is_rollover_utc", False))
        is_pre_open = bool(dst_prof.get("in_pre_open_block", False))
        if enable_range and not is_rollover and not is_pre_open:
            return {
                "in_kz": True,
                "is_weekend": False,
                "session_open_only": True,
                "name": "Motor Dual Activo · VWAP Range MR (ADX&lt;20)",
                "time_str": "Fuera de Rollover / Pre-Apertura",
                "rem_str": "Escaneo continuo lateral activo",
                "now_ven": now_ven.strftime("%I:%M %p"),
            }
        # Si estamos en Pre-Apertura (4-5 PM VNZ) o Rollover (5-8 PM VNZ) con Motor Dual activo,
        # la próxima apertura real de escaneo es 08:00 PM VNZ (antes de Tokio ORB 09:00 PM).
        if enable_range and (is_rollover or is_pre_open) and (16.0 <= cur_dec < 20.0):
            diff_mins = int((20.0 - cur_dec) * 60)
            h, m = diff_mins // 60, diff_mins % 60
            t_left = f"{h}h {m}m" if h > 0 else f"{m} min"
            phase_now = "Pre-Apertura 1h" if is_pre_open else "Rollover Bancario"
            return {
                "in_kz": False,
                "is_weekend": False,
                "session_open_only": True,
                "next_name": f"Motor Dual VWAP MR (tras {phase_now}; Tokio ORB 09:00 PM)",
                "next_time": "08:00 PM",
                "time_left": t_left,
                "now_ven": now_ven.strftime("%I:%M %p"),
            }

    for s, e, s_str, e_str, name in kz_list:
        if cur_dec < s:
            diff_mins = int((s - cur_dec) * 60)
            h = diff_mins // 60
            m = diff_mins % 60
            time_left = f"{h}h {m}m" if h > 0 else f"{m} min"
            return {
                "in_kz": False,
                "is_weekend": False,
                "session_open_only": bool(session_open_only),
                "next_name": name,
                "next_time": s_str,
                "time_left": time_left,
                "now_ven": now_ven.strftime("%I:%M %p"),
            }

    first_s, _, first_s_str, _, first_name = kz_list[0]
    diff_mins = int((24.0 - cur_dec + first_s) * 60)
    h = diff_mins // 60
    m = diff_mins % 60
    return {
        "in_kz": False,
        "is_weekend": False,
        "session_open_only": bool(session_open_only),
        "next_name": first_name,
        "next_time": first_s_str,
        "time_left": f"{h}h {m}m",
        "now_ven": now_ven.strftime("%I:%M %p"),
    }


def get_open_positions_net_summary(engine: Optional[Any] = None) -> Dict[str, Any]:
    """
    Calcula el resumen de posiciones abiertas con el beneficio neto real exacto,
    descontando comisión roundtrip de apertura + cierre y swap acumulado.
    """
    try:
        from mt5_execution_engine import get_shared_mt5_engine
        eng = engine or get_shared_mt5_engine()
        positions = eng.get_open_positions()
        if not positions:
            return {
                "count": 0,
                "gross_pnl": 0.0,
                "fees": 0.0,
                "swap": 0.0,
                "net_pnl": 0.0,
                "text": "Ninguna (100% liquidez disponible)",
                "net_str": "$0.00",
                "net_icon": "🟢",
            }

        tot_gross = 0.0
        tot_fees = 0.0
        tot_swap = 0.0
        tot_net = 0.0

        for p in positions:
            p_profit = float(p.get("profit", 0.0))
            p_swap = float(p.get("swap", 0.0))
            net, roundtrip_fee = calculate_position_net_pnl(p)
            tot_gross += p_profit
            tot_fees += roundtrip_fee
            tot_swap += p_swap
            tot_net += net

        tot_gross = round(tot_gross, 2)
        tot_fees = round(tot_fees, 2)
        tot_swap = round(tot_swap, 2)
        tot_net = round(tot_net, 2)

        net_icon = "🟢" if tot_net >= 0 else "🔴"
        net_str = f"+${tot_net:.2f}" if tot_net >= 0 else f"-${abs(tot_net):.2f}"
        gross_str = f"+${tot_gross:.2f}" if tot_gross >= 0 else f"-${abs(tot_gross):.2f}"
        fees_swap = tot_fees - tot_swap

        desc = (
            f"📂 <b>{len(positions)} posición(es)</b> | "
            f"<b>Neto en Mano:</b> {net_icon} <b>{net_str} USD</b> "
            f"(Bruto: <code>{gross_str}</code> · Com/Swap: <code>-${fees_swap:.2f}</code>)"
        )
        return {
            "count": len(positions),
            "gross_pnl": tot_gross,
            "fees": tot_fees,
            "swap": tot_swap,
            "net_pnl": tot_net,
            "text": desc,
            "net_str": net_str,
            "net_icon": net_icon,
        }
    except Exception:
        return {
            "count": 0,
            "gross_pnl": 0.0,
            "fees": 0.0,
            "swap": 0.0,
            "net_pnl": 0.0,
            "text": "Ninguna (100% liquidez disponible)",
            "net_str": "$0.00",
            "net_icon": "🟢",
        }


def get_schedule_label(cfg: Dict[str, Any]) -> str:
    """Devuelve etiqueta unificada del horario activo (Dual DST vs 24/5 vs Killzones)."""
    allow_24_5 = bool(cfg.get("allow_24_5_killzones", False))
    if allow_24_5:
        return "🔥 Continuo 24/5 (Días Hábiles)"
    open_only = bool(cfg.get("session_open_hours_only", True))
    range_on = bool(cfg.get("enable_range_strategy", True))
    try:
        from economic_calendar import get_dst_session_profile
        dst_tag = str(get_dst_session_profile()["season_label"])
    except Exception:
        dst_tag = "DST"
    if open_only and range_on:
        return f"🕒 Dual DST ({dst_tag})"
    if open_only:
        return f"🕒 Post-Apertura DST ({dst_tag})"
    return "🕒 Killzones"


def build_calendar_message() -> Tuple[str, Dict[str, Any]]:
    """Genera reporte en vivo del Calendario Macro ForexFactory con botones de navegación."""
    try:
        from economic_calendar import get_economic_calendar
        cal = get_economic_calendar()
        c_res = cal.check_now(force_refresh=True)
        upcoming = c_res.get("upcoming_events", [])
        if upcoming:
            lines = [
                "📅 <b>CALENDARIO MACRO (ForexFactory)</b>",
                "━━━━━━━━━━━━━━",
            ]
            for ev in upcoming[:6]:
                m = ev["minutes_to_event"]
                time_tag = f"en {m:.0f} min" if m >= 0 else f"hace {abs(m):.0f} min"
                lines.append(
                    f"• <b>[{html.escape(str(ev['currency']))}]</b> "
                    f"{html.escape(str(ev['event']))} ({time_tag})"
                )
            if c_res.get("block_new_entries"):
                lines.append(f"\n🚨 <b>ESTADO:</b> {html.escape(str(c_res['block_reason']))}")
            else:
                lines.append("\n✅ Ventanas ±20m despejadas.")
            msg = "\n".join(lines)
        else:
            msg = (
                "📅 <b>CALENDARIO MACRO (ForexFactory)</b>\n"
                "━━━━━━━━━━━━━━\n"
                "✅ Sin eventos de alto impacto en las próximas 6 horas."
            )
    except Exception as exc:
        msg = f"⚠️ <b>Error consultando calendario:</b> {html.escape(str(exc))}"
    markup = {
        "inline_keyboard": [
            [
                {"text": "🔄 Actualizar", "callback_data": "cmd_calendario"},
                {"text": "🔙 Volver al Menú", "callback_data": "back_to_menu"},
            ]
        ]
    }
    return msg, markup


def build_strategy_manual_message(page_idx: int = 0) -> Tuple[str, Dict[str, Any]]:
    """
    Construye el Manual Vivo y Paginado de la Estrategia (`/estrategia`), sincronizado en tiempo
    real con `strategy_spec.py` y `trader/config.json` (Fuente Única de Verdad).
    """
    cfg = read_json_safe(Path(__file__).resolve().parent / "trader" / "config.json", {})
    pages = build_strategy_manual_pages(cfg)
    total = len(pages)
    idx = max(0, min(int(page_idx), total - 1))
    _title, body_html = pages[idx]

    nav_row: List[Dict[str, str]] = []
    if idx > 0:
        nav_row.append({"text": "⬅️ Anterior", "callback_data": f"cmd_estrategia_{idx - 1}"})
    if idx < total - 1:
        nav_row.append({"text": "Siguiente ➡️", "callback_data": f"cmd_estrategia_{idx + 1}"})

    pills_row: List[Dict[str, str]] = []
    short_labels = ["1·Arq", "2·Ind", "3·SL/TP", "4·Escalonado"]
    for i in range(total):
        lbl = short_labels[i] if i < len(short_labels) else str(i + 1)
        mark = "● " if i == idx else ""
        pills_row.append({"text": f"{mark}{lbl}", "callback_data": f"cmd_estrategia_{i}"})

    rows: List[List[Dict[str, str]]] = []
    if nav_row:
        rows.append(nav_row)
    rows.append(pills_row)
    rows.append([
        {"text": "🕒 Horarios", "callback_data": "cmd_horarios"},
        {"text": "🧠 Régimen", "callback_data": "cmd_regimen"},
        {"text": "🎛️ Menú", "callback_data": "back_to_menu"},
    ])
    return body_html, {"inline_keyboard": rows}


def build_regime_message(engine: Optional[Any] = None) -> Tuple[str, Dict[str, Any]]:
    """Genera análisis de régimen institucional (ADX/ATR_M15) y casos v3.0 habilitados por par."""
    try:
        from economic_calendar import get_regime_detector
        from mt5_execution_engine import MT5ExecutionEngine
        from strategy_spec import compute_wilder_atr
        eng = engine or MT5ExecutionEngine()
        cfg = read_json_safe(Path(__file__).resolve().parent / "trader" / "config.json", {})
        wl = cfg.get("watchlist_symbols", DEFAULT_WATCHLIST)
        det = get_regime_detector()
        lines = [
            f"🧠 <b>RÉGIMEN DE MERCADO &amp; MOTORES {html.escape(STRATEGY_VERSION)}</b>",
            "━━━━━━━━━━━━━━",
        ]
        for s in wl:
            df = eng.get_ohlcv(s, "M5", count=150)
            df15 = eng.get_ohlcv(s, "M15", count=120)
            if df is not None and len(df) >= 30:
                r = det.detect(df, symbol=s)
                adx_v = float(r.get("adx", 0.0))
                sym_c = clean_symbol(s)
                sp = eng.get_symbol_specs(s)
                pip_sz = float(sp.get("pip_size", 0.0001) or 0.0001)
                atr15_p = 0.0
                if df15 is not None and len(df15) >= 20:
                    a15 = compute_wilder_atr(df15, 14)
                    if len(a15) > 0:
                        atr15_p = round(float(a15.iloc[-1]) / max(pip_sz, 1e-9), 1)
                if adx_v < 19.5:
                    motor_hint = "⚡ VWAP Range MR (único) + 🕯️ BB Wick Contra"
                elif adx_v < 22.0:
                    motor_hint = "🎯 ORB DST + 🕯️ BB Wick Tend./Contra"
                elif adx_v <= 55.0:
                    motor_hint = "🚀 ORB Expansión Fresca (18–55 · x2) + BB Tendencial"
                else:
                    motor_hint = "🎯 ORB Parabólico/Maduro (ADX&gt;55 · TP único conservador)"
                lines.append(
                    f"• <b>{html.escape(sym_c)}:</b> {html.escape(str(r['regime_es']))}\n"
                    f"  <i>ADX={adx_v:.1f} | ATR15={atr15_p:.1f}p ({r['atr_ratio']}x) | {motor_hint}</i>"
                )
        msg = "\n".join(lines)
    except Exception as exc:
        msg = f"⚠️ <b>Error analizando régimen:</b> {html.escape(str(exc))}"
    markup = {
        "inline_keyboard": [
            [
                {"text": "🔄 Actualizar", "callback_data": "cmd_regimen"},
                {"text": "📘 Estrategia v3.0", "callback_data": "cmd_estrategia_2"},
                {"text": "🔙 Menú", "callback_data": "back_to_menu"},
            ]
        ]
    }
    return msg, markup


def build_optimal_schedule_message() -> Tuple[str, Dict[str, Any]]:
    """Muestra las ventanas horarias y presupuesto ADR por sesión (Hora Venezuela · UTC-4) sincronizados con v3.0."""
    now_utc = datetime.now(timezone.utc)
    now_ven = now_utc - timedelta(hours=4)
    cfg = read_json_safe(Path(__file__).resolve().parent / "trader" / "config.json", {})
    raw_flat = str(cfg.get("flat_by", "15:55"))
    fri_cut = str(cfg.get("friday_cutoff_vnz", "15:00"))
    is_us_dst = False
    season_lbl = "DST"
    try:
        from economic_calendar import get_dst_session_profile
        prof = get_dst_session_profile(now_utc)
        is_us_dst = int(prof.get("ny_offset_h", -5)) == -4
        season_lbl = str(prof.get("season_label", "DST"))
    except Exception:
        is_us_dst = False
    eff_flat = "16:55" if (raw_flat == "15:55" and bool(cfg.get("use_dynamic_dst_sessions", True)) and not is_us_dst) else raw_flat
    ny_win_lbl = "09:00 AM – 10:59 AM VNZ (EDT)" if is_us_dst else "09:00 AM – 09:59 AM VNZ (EST)"
    ny_mr_lbl = "11:00 AM – 03:59 PM VNZ" if is_us_dst else "10:00 AM – 03:59 PM VNZ"
    srv_reset_lbl = "05:00 PM VNZ (EEST)" if is_us_dst else "06:00 PM VNZ (EET)"
    text = (
        f"🕒 <b>HORARIOS &amp; PRESUPUESTO ADR {html.escape(STRATEGY_VERSION)} (Venezuela · UTC-4 · {html.escape(season_lbl)})</b>\n"
        "━━━━━━━━━━━━━━\n"
        f"⏱ <b>Hora actual VNZ:</b> <code>{now_ven.strftime('%I:%M %p')}</code>\n\n"
        "🔥 <b>1. Ventanas Principales ORB 15m DST (Salidas Escalonadas 50% TP1):</b>\n"
        "• <b>03:00 AM – 03:59 AM VNZ:</b> Apertura Europea/Londres (<code>γ_ADR = 0.55</code> · EURUSD, GBPUSD).\n"
        f"• <b>{ny_win_lbl}:</b> Apertura Nueva York (<code>γ_ADR = 0.70</code> · máxima capacidad para TP2 x2).\n"
        "• <b>09:00 PM – 10:59 PM VNZ:</b> Apertura Tokio (<code>γ_ADR = 0.35</code> · ORB solo <b>USDJPY</b>).\n\n"
        "⚡ <b>2. Ventanas Laterales VWAP Range MR:</b>\n"
        "• <b>04:00 AM – 07:59 AM VNZ:</b> Sesión Europea media (ADX &lt; 20 → VWAP Range MR).\n"
        f"• <b>{ny_mr_lbl}:</b> Tarde NY (<code>γ_ADR = 0.45</code> · reversión VWAP).\n"
        "• <b>11:00 PM – 01:59 AM VNZ:</b> Sesión Asiática tranquila (ADX &lt; 20).\n\n"
        "🛑 <b>3. Protecciones Horarias y Cierres:</b>\n"
        "• <b>Pre-Apertura 1h bloqueada:</b> 02:00, 08:00, 16:00 y 20:00 VNZ (esperando impulso ORB).\n"
        f"• <b>Pre-Rollover ({html.escape(eff_flat)} VNZ Lun–Jue · 15:55 NY):</b> mantiene ganadoras ≥+1.0R o con parcial 50% en BE puro; cierra estancadas.\n"
        f"• <b>Viernes ({html.escape(fri_cut)} VNZ):</b> cierre total preventivo anti-gap de fin de semana.\n"
        "• <b>05:00 PM – 07:59 PM VNZ (21–23 UTC):</b> Rollover Bancario (prohibido abrir órdenes).\n"
        f"• <b>{srv_reset_lbl} (00:00 Server FTTrading):</b> Reinicio diario del contador de trades (6) y SLs (3)."
    )
    markup = {
        "inline_keyboard": [
            [
                {"text": "🔄 Actualizar", "callback_data": "cmd_horarios"},
                {"text": "📘 Estrategia v3.0", "callback_data": "cmd_estrategia_0"},
                {"text": "🔙 Menú", "callback_data": "back_to_menu"},
            ]
        ]
    }
    return text, markup


def build_help_message() -> Tuple[str, Dict[str, Any]]:
    """Guía de comandos seguros de Telegram para SuperMetaTrader v3.0 For Traders Prop Firm."""
    text = (
        f"📖 <b>GUÍA DE COMANDOS · SUPERMETATRADER {html.escape(STRATEGY_VERSION)}</b>\n"
        "━━━━━━━━━━━━━━\n"
        "• <code>/menu</code>: Panel de control interactivo For Traders.\n"
        "• <code>/estrategia</code>: <b>Manual completo y vivo (4 páginas)</b> con arquitectura 0 ms, indicadores, 5 casos SL/TP y salidas escalonadas.\n"
        "• <code>/status</code>: Balance, equidad, margen, DD, posiciones MT5 (con estado Runner/Parcial) y botón <b>🤖 Analizar IA</b>.\n"
        "• <code>/audit [ticket]</code>: Auditoría Cuantitativa <b>Gemini 4 Neon</b> (<code>effort=high</code>) de un ticket o del último activo.\n"
        "• <code>/ia</code> (o <code>/analizar</code>): Auditoría IA post-ejecución / en vivo y chat dedicado por ticket.\n"
        "• <code>/cerrar_chat</code>: Cierra la conversación activa con la IA.\n"
        "• <code>/horarios</code>: Ventanas DST, presupuesto ADR por sesión y cierres horarios (VNZ).\n"
        "• <code>/be</code>: Ajustar sensibilidad BE para trades de salida única.\n"
        "• <code>/stop</code> / <code>/start_bot</code>: Pausar o reanudar nuevas entradas.\n"
        "• <code>/calendario</code> y <code>/regimen</code>: Noticias macro ForexFactory y motores activos por ADX/ATR15.\n"
        "• <code>/aprendizaje</code>: Diario Cuantitativo Bayesiano &amp; telemetría real de slippage.\n"
        "• <code>/close_all</code> o <code>/close [ticket/símbolo]</code>: Cierre inmediato en MT5.\n\n"
        "🔒 <i>Candados Prop Firm Inmutables: Riesgo <b>0.50% FIJO</b> (incluso en racha perdedora), máx. <b>6 trades/día</b>, DLL <b>-2.00% / 3 SLs</b>, Margen ≤35% y Suelo Estático <b>-8.0%</b>.</i>"
    )
    markup = {
        "inline_keyboard": [
            [{"text": "📘 Leer Estrategia v3.0", "callback_data": "cmd_estrategia_0"}],
            [{"text": "🔙 Volver al Menú Principal", "callback_data": "back_to_menu"}],
        ]
    }
    return text, markup


def _parse_be_value(raw_val: Any) -> float:
    if raw_val is None:
        return 1.45
    try:
        v = float(raw_val)
    except (TypeError, ValueError):
        return 1.45
    return 0.0 if v <= 0.0 else v


def _next_be_value(cur_be: float) -> float:
    if cur_be <= 0.0:
        return 0.8
    if abs(cur_be - 0.8) < 0.05:
        return 1.0
    if abs(cur_be - 1.0) < 0.05:
        return 1.2
    if abs(cur_be - 1.2) < 0.05:
        return 1.45
    if abs(cur_be - 1.45) < 0.04:
        return 1.5
    return 0.0


def _format_be_label(be_val: float) -> str:
    if be_val <= 0.0:
        return "OFF"
    return f"+{be_val:.2f}R" if abs(round(be_val, 2) - round(be_val, 1)) > 1e-6 else f"+{be_val:.1f}R"


def generate_main_menu_message(engine: Optional[Any] = None) -> Tuple[str, Dict[str, Any]]:
    """
    Genera el PANEL DE CONTROL optimizado para entrar en una sola pantalla de móvil iPhone/Android,
    sincronizado con los candados inmutables Prop Firm y mostrando solo 4 botones operativos seguros.
    """
    from prop_firm_eleven_agents import Agent07_TraderRisk, load_guide_config

    bal = 0.0
    eq = 0.0
    margin_free = 0.0
    margin_used = 0.0
    acc_login = "N/A"
    acc_server = "Offline"
    acc_connected = False
    active_slot = "FOR_TRADERS"
    srv_now = datetime.now(timezone.utc).replace(tzinfo=None)

    try:
        from mt5_execution_engine import get_shared_mt5_engine
        eng = engine or get_shared_mt5_engine()
        active_slot = eng.get_active_slot() if hasattr(eng, "get_active_slot") else "FOR_TRADERS"
        acc = eng.get_account_summary()
        if acc.get("connected"):
            acc_connected = True
            acc_login = str(acc.get("login", "N/A"))
            acc_server = str(acc.get("server", "MT5"))
            bal = float(acc.get("balance", 0.0))
            eq = float(acc.get("equity", bal))
            margin_free = float(acc.get("margin_free", 0.0))
            margin_used = float(acc.get("margin", max(0.0, eq - margin_free)))
        if hasattr(eng, "get_server_time"):
            srv_now = eng.get_server_time()
    except Exception:
        pass

    cfg = load_guide_config(bal if acc_connected else None, eq if acc_connected else None)
    if not acc_connected:
        bal = float(cfg.get("starting_balance_usd", 15000.0))
        eq = bal
        active_slot = str(cfg.get("active_account_slot", active_slot)).upper()

    is_paused = bool(cfg.get("bot_paused", False))
    is_prop = str(cfg.get("account_mode", "PROP_FIRM")).upper() == "PROP_FIRM"
    badge = get_account_badge(cfg, bal)
    live_cap = min(bal, eq)
    r_plan = get_learning_engine().compute_dynamic_risk_plan(bal, eq, cfg)

    pos_summary = get_open_positions_net_summary(engine=engine)
    floating_net = float(pos_summary.get("net_pnl", 0.0))
    open_cnt = int(pos_summary.get("count", 0))
    open_pids_menu: set = set()
    try:
        from mt5_execution_engine import get_shared_mt5_engine
        _eng_m = engine or get_shared_mt5_engine()
        open_pids_menu = {int(p.get("ticket", 0)) for p in (_eng_m.get_open_positions() or []) if int(p.get("ticket", 0)) > 0}
    except Exception:
        open_pids_menu = set()

    # Lectura consistente con 00:00 Server Time del Agente 07 (sin doble conteo tras parciales)
    hist = Agent07_TraderRisk._inspect_server_day_history(
        srv_now, "", float(r_plan["recommended_risk_usd"]), open_pids=open_pids_menu
    )
    day_state = Agent07_TraderRisk._sync_server_day_state(srv_now, bal, eq, persist=False)
    day_ref = float(day_state.get("day_reference_capital") or max(bal, eq, 1.0))
    realized_pnl = float(hist.get("realized_today_pnl", 0.0))
    sl_count = int(hist.get("daily_sl_count", 0))
    trades_done = int(hist.get("closed_trades_count", 0)) + open_cnt
    max_daily_trades = int(cfg.get("max_trades_per_day", 6))
    max_sl_day = int(cfg.get("max_daily_losses", 3))

    equity_drop = max(0.0, day_ref - eq) if day_ref > 0 else 0.0
    daily_loss_ref = max(0.0, -realized_pnl) + max(0.0, -floating_net)
    daily_loss_eff = max(equity_drop, daily_loss_ref)
    dd_used_pct = round((daily_loss_eff / max(1.0, float(cfg.get("starting_balance_usd", bal) or bal))) * 100.0, 2)
    dll_cap_pct = float(cfg.get("daily_loss_limit_pct", 2.00))

    start_bal = float(cfg.get("starting_balance_usd", bal) or bal)
    static_dd_pct = float(cfg.get("static_max_drawdown_pct", 8.0))
    static_floor = start_bal * (1.0 - static_dd_pct / 100.0)
    cushion_usd = max(0.0, min(bal, eq) - static_floor)
    cushion_pct = round((cushion_usd / start_bal) * 100.0, 2) if start_bal > 0 else 0.0
    margin_pct = round((margin_used / eq) * 100.0, 1) if eq > 0 else 0.0

    kz = get_next_killzone_info()
    be_r = _parse_be_value(cfg.get("break_even_trigger_r"))
    alt_be = _next_be_value(be_r)
    be_cur_lbl = _format_be_label(be_r)
    be_alt_lbl = _format_be_label(alt_be)
    scaled_on = bool(cfg.get("enable_scaled_exits", True))
    be_panel_txt = (
        "50% TP1 + BE Puro + Trail M15"
        if scaled_on
        else ("OFF (Desactivado)" if be_r <= 0.0 else f"+{be_r:.1f}R (BE Puro)")
    )

    phase_num = int(cfg.get("prop_firm_phase", 1) or 1)
    phase_target_pct = 8.0 if phase_num == 1 else 5.0
    phase_target_usd = round(start_bal * (phase_target_pct / 100.0), 2)
    prog_pct = round(((bal - start_bal) / start_bal) * 100.0, 2) if start_bal > 0 else 0.0
    dll_breached = is_prop and (dd_used_pct >= dll_cap_pct or sl_count >= max_sl_day)
    target_locked = is_prop and (prog_pct >= phase_target_pct)

    if target_locked:
        status_str = f"🏆 META ALCANZADA (+{prog_pct:.2f}%)"
    elif dll_breached:
        status_str = f"🛑 DISYUNTOR HOY ({sl_count}/{max_sl_day} SL · -{dd_used_pct:.2f}% | Reanuda 07:00 PM VNZ)"
    elif is_paused:
        status_str = "⏸️ PAUSADO"
    elif kz.get("is_weekend"):
        status_str = f"🏖️ FIN DE SEMANA · Reapertura {kz.get('next_time', 'Domingo')}"
    elif kz.get("is_friday_cutoff"):
        status_str = f"🔒 CORTE VIERNES · Reapertura {kz.get('next_time', 'Domingo')}"
    elif kz.get("in_kz"):
        status_str = f"🟢 OPERANDO ({kz.get('rem_str', '')})"
    else:
        nxt_name = str(kz.get("next_name", ""))
        nxt_t = str(kz.get("next_time", ""))
        if "Tokio" in nxt_name:
            next_short = "Tokio"
        elif "Londres" in nxt_name or "Frankfurt" in nxt_name:
            next_short = "Londres/Euro"
        elif "NY" in nxt_name:
            next_short = "Nueva York"
        else:
            next_short = nxt_name[:16] if nxt_name else "Sesión"
        status_str = (
            f"⏳ ESPERA · Próx: {kz.get('time_left', 'N/A')} ({nxt_t} · {next_short})"
            if nxt_t
            else f"⏳ ESPERA (Próx: {kz.get('time_left', 'N/A')})"
        )

    float_txt = f"{pos_summary['net_str']}" if open_cnt > 0 else "$0.00"
    pause_btn_lbl = "⏸️ Pausar Entradas" if not is_paused else "🟢 Reanudar Entradas"
    true_day_start_bal = max(day_ref, round(bal - realized_pnl, 2))
    official_daily_floor = true_day_start_bal - (start_bal * 0.04)
    official_daily_buf = max(0.0, min(bal, eq) - official_daily_floor)

    text = (
        f"🎛️ <b>PANEL DE CONTROL · [{html.escape(str(badge))}] · {html.escape(STRATEGY_VERSION)}</b>\n"
        f"━━━━━━━━━━━━━━\n"
        f"📡 <b>Estado:</b> {html.escape(str(status_str))}\n"
        f"🏦 <b>Cuenta MT5:</b> <code>{acc_login}</code> ({html.escape(acc_server)})\n\n"
        f"💰 <b>Balance / Eq:</b> <code>${bal:,.2f}</code> / <code>${eq:,.2f}</code> (Live: <code>${live_cap:,.2f}</code>)\n"
        f"📈 <b>Flotante ({open_cnt} pos):</b> <code>{float_txt}</code> | 🕒 <b>Srv:</b> <code>{srv_now.strftime('%H:%M')}</code>\n\n"
        f"⚖️ <b>Riesgo Fijo:</b> <code>{r_plan['effective_pct']:.2f}%</code> (<code>${r_plan['recommended_risk_usd']:.2f}</code>) | <b>Trades:</b> <code>{trades_done}/{max_daily_trades}</code> | <b>SLs:</b> <code>{sl_count}/{max_sl_day}</code>\n"
        f"📉 <b>DD Diario Bot:</b> <code>{dd_used_pct:.2f}% / {dll_cap_pct:.2f}%</code> (Buffer -4%: <code>${official_daily_buf:,.2f}</code>)\n"
        f"🛡️ <b>Colchón -{static_dd_pct:.0f}% (${static_floor:,.0f}):</b> <code>${cushion_usd:,.2f}</code> (<code>{cushion_pct:.2f}%</code>)\n"
        f"⚙️ <b>Margen:</b> <code>{margin_pct:.1f}% / 35.0%</code> | 🪜 <b>Salidas:</b> <code>{be_panel_txt}</code>\n\n"
        f"⚡ <b>Ejecución:</b> <code>0 ms LLM pre-trade</code> · 🤖 <b>IA:</b> <code>Post-Ejecución</code>\n"
        f"🏆 <b>Objetivo Fase {phase_num}:</b> <code>{prog_pct:+.2f}% / +{phase_target_pct:.1f}%</code> (Meta: <code>+${phase_target_usd:,.2f}</code>)"
    )

    keyboard = {
        "inline_keyboard": [
            [{"text": pause_btn_lbl, "callback_data": "toggle_bot_pause"}],
            [
                {"text": "📘 Estrategia v3.0", "callback_data": "cmd_estrategia_0"},
                {"text": "📊 Estado MT5", "callback_data": "cmd_status"},
            ],
            [
                {"text": f"🛡️ BE Único: {be_cur_lbl} ⇄ {be_alt_lbl}", "callback_data": "toggle_be_sensitivity"},
                {"text": "🔄 Actualizar", "callback_data": "refresh_menu"},
            ],
        ]
    }
    return text, keyboard


def calculate_position_net_pnl(p: Dict[str, Any]) -> Tuple[float, float]:
    """
    Calcula el PnL neto real de una posición en MT5 usando `MT5ExecutionEngine.estimate_commission_roundtrip_usd()`
    (unificado con `/menu`, `/status`, `$0/lote` en índices como US100 y prorrateo exacto tras tomas parciales).
    Retorna (net_pnl: float, total_estimated_fee: float).
    """
    from mt5_execution_engine import MT5ExecutionEngine

    ticket = int(p.get("ticket", 0))
    vol = max(0.0, float(p.get("volume", 0.0) or 0.0))
    p_profit = float(p.get("profit", 0.0) or 0.0)
    pos_swap = float(p.get("swap", 0.0) or 0.0)
    raw_sym = str(p.get("raw_symbol") or p.get("symbol") or "")

    total_estimated_fee = round(
        float(MT5ExecutionEngine.estimate_commission_roundtrip_usd(raw_sym, vol, ticket=ticket)),
        2,
    )
    net_pnl = round(p_profit - total_estimated_fee + pos_swap, 2)
    return net_pnl, total_estimated_fee


def generate_account_status_message(engine: Optional[Any] = None) -> str:
    """Genera un reporte del estado en vivo de MetaTrader 5 (For Traders Prop Firm)."""
    try:
        import MetaTrader5 as mt5
        from mt5_execution_engine import get_shared_mt5_engine
        from prop_firm_eleven_agents import Agent07_TraderRisk, load_guide_config

        eng = engine or get_shared_mt5_engine()
        acc = eng.get_account_summary()
        if not acc.get("connected"):
            return "⚠️ <b>MetaTrader 5 desconectado:</b> No se pudo consultar la cuenta.", None

        positions = eng.get_open_positions()
        srv_now = eng.get_server_time() if hasattr(eng, "get_server_time") else datetime.now(timezone.utc).replace(tzinfo=None)

        balance = float(acc.get("balance", 0.0))
        equity = float(acc.get("equity", 0.0))
        live_cap = min(balance, equity)
        floating_pnl = equity - balance
        margin_free = float(acc.get("margin_free", 0.0))
        margin_used = float(acc.get("margin", max(0.0, equity - margin_free)))
        margin_pct = round((margin_used / equity) * 100.0, 1) if equity > 0 else 0.0

        cfg_status = load_guide_config(balance, equity)
        badge = get_account_badge(cfg_status, balance)
        wl_active = cfg_status.get("watchlist_symbols", DEFAULT_WATCHLIST)
        r_plan = get_learning_engine().compute_dynamic_risk_plan(balance, equity, cfg_status)

        open_pids_st = {int(p.get("ticket", 0)) for p in (positions or []) if int(p.get("ticket", 0)) > 0}
        hist = Agent07_TraderRisk._inspect_server_day_history(
            srv_now, "", float(r_plan["recommended_risk_usd"]), open_pids=open_pids_st
        )
        net_closed_today = float(hist.get("realized_today_pnl", 0.0))

        pnl_icon = "🟢" if floating_pnl >= 0 else "🔴"
        today_icon = "🟢" if net_closed_today >= 0 else "🔴"

        header = (
            f"📊 <b>ESTADO MT5 · [{badge}] · {html.escape(STRATEGY_VERSION)}</b>\n"
            f"━━━━━━━━━━━━━━\n"
            f"👤 <b>Cuenta:</b> <code>{acc.get('login')}</code> ({html.escape(str(acc.get('server')))})\n"
            f"💰 <b>Balance:</b> <code>${balance:,.2f}</code> | 📈 <b>Equidad:</b> <code>${equity:,.2f}</code> (Live: <code>${live_cap:,.2f}</code>)\n"
            f"💵 <b>Flotante:</b> {pnl_icon} <code>${floating_pnl:+.2f}</code> | 🛡️ <b>Margen usado:</b> <code>{margin_pct:.1f}% / 35%</code>\n"
            f"⚖️ <b>Riesgo Fijo:</b> <code>{r_plan['effective_pct']:.2f}% (${r_plan['recommended_risk_usd']:.2f})</code> | <b>Salidas:</b> <code>50% TP1 + BE Puro</code>\n"
            f"🎯 <b>Activos ({len(wl_active)}):</b> <code>{', '.join(clean_symbol(s) for s in wl_active)}</code>\n"
            f"📅 <b>Cerrado Hoy (Srv {srv_now.strftime('%H:%M')}):</b> {today_icon} <b>${net_closed_today:+.2f}</b>\n"
            f"━━━━━━━━━━━━━━\n"
        )

        # Sección de posiciones abiertas
        inline_keyboard: List[List[Dict[str, str]]] = []
        if not positions:
            pos_section = "🟢 <b>POSICIONES ABIERTAS:</b> Ninguna (100% liquidez disponible)\n"
        else:
            pos_section = f"📂 <b>POSICIONES ABIERTAS ({len(positions)}):</b>\n"
            total_net_all = 0.0
            for p in positions[:10]:
                ticket = p.get("ticket")
                raw_sym = str(p.get("symbol", ""))
                clean_sym = clean_symbol(raw_sym)
                side = p.get("side", "")
                vol = float(p.get("volume", 0.0))
                p_open = float(p.get("price_open", 0.0))
                p_curr = float(p.get("price_current", 0.0))
                p_sl = float(p.get("sl", 0.0))
                p_tp = float(p.get("tp", 0.0))
                p_profit = float(p.get("profit", 0.0))
                p_r = float(p.get("r_multiple", 0.0))

                p_open_str = format_clean_price(p_open)
                p_curr_str = format_clean_price(p_curr)
                sl_str = format_clean_price(p_sl) if p_sl > 0 else "<i>Sin SL</i>"
                tp_str = format_clean_price(p_tp) if p_tp > 0 else "<i>Sin TP</i>"

                # 1. Calcular comisión real y neto exacto de la posición
                net_pnl, total_estimated_fee = calculate_position_net_pnl(p)
                total_net_all += net_pnl

                # 2. Calcular inversión retenida (margen MT5) y riesgo arriesgado en Stop Loss
                with MT5_GLOBAL_LOCK:
                    order_type = mt5.ORDER_TYPE_BUY if side == "BUY" else mt5.ORDER_TYPE_SELL
                    pos_margin = float(mt5.order_calc_margin(order_type, raw_sym, vol, p_open) or 0.0)
                    risk_at_sl = abs(float(mt5.order_calc_profit(order_type, raw_sym, vol, p_open, p_sl) or 0.0)) if p_sl > 0 else 0.0
                total_risk_sl = round(risk_at_sl + total_estimated_fee, 2) if risk_at_sl > 0 else 0.0

                net_icon = "🟢" if net_pnl >= 0 else "🔴"
                gross_str = f"+${p_profit:.2f}" if p_profit >= 0 else f"-${abs(p_profit):.2f}"
                net_str = f"+${net_pnl:.2f}" if net_pnl >= 0 else f"-${abs(net_pnl):.2f}"
                runner_tag = " · 🪜 <b>RUNNER (Parcial 50% cobrado)</b>" if bool(p.get("partial_done")) else ""

                pos_section += (
                    f"• <b>#{ticket} {clean_sym}</b> ({side} {vol:.2f} lotes){runner_tag}\n"
                    f"  💵 <b>Inversión / Margen:</b> <code>${pos_margin:.2f} USD</code> | <b>Riesgo máx (SL):</b> <code>${total_risk_sl:.2f} USD</code>\n"
                    f"  Entrada: {p_open_str} ➔ Actual: {p_curr_str}\n"
                    f"  🛑 <b>SL:</b> {sl_str} | 🎯 <b>TP:</b> {tp_str}\n"
                    f"  📊 Flotante bruto: <b>{gross_str}</b> | Comisiones: <code>-${total_estimated_fee:.2f}</code>\n"
                    f"  💰 <b>Neto real al cerrar:</b> {net_icon} <b>{net_str} USD</b> ({p_r:+.2f}R)\n\n"
                )

                # Icono condicional según el monto neto:
                # ✅ si el monto neto es positivo
                # ❌ si el monto neto es negativo
                btn_icon = "✅" if net_pnl >= 0 else "❌"
                btn_text = f"{btn_icon} {clean_sym}: {net_str} (Com: -${total_estimated_fee:.2f})"

                # Botón IA dedicado exclusivamente a esta posición (#ticket) + botón de cierre individual
                inline_keyboard.append([
                    {"text": f"🤖 Analizar IA #{ticket} · {clean_sym} ({side})", "callback_data": f"ai_pos_{ticket}"}
                ])
                inline_keyboard.append([
                    {"text": btn_text, "callback_data": f"close_{ticket}"}
                ])

            if len(positions) > 1:
                tot_icon = "🟢" if total_net_all >= 0 else "🔴"
                tot_btn_icon = "✅" if total_net_all >= 0 else "❌"
                tot_net_str = f"+${total_net_all:.2f}" if total_net_all >= 0 else f"-${abs(total_net_all):.2f}"
                inline_keyboard.append([
                    {"text": f"{tot_btn_icon} CERRAR TODAS | Neto: {tot_net_str}", "callback_data": "close_all"}
                ])

        # Deals cerrados hoy (para sección reciente)
        hist_deals = []
        try:
            srv_mid = datetime(srv_now.year, srv_now.month, srv_now.day)
            mid_ts = int(srv_mid.replace(tzinfo=timezone.utc).timestamp())
            now_ts = int(srv_now.replace(tzinfo=timezone.utc).timestamp())
            with MT5_GLOBAL_LOCK:
                raw_deals = mt5.history_deals_get(mid_ts - 3600, now_ts + 86400)
            hist_deals = [d for d in raw_deals if is_real_trade_close_deal(d) and int(getattr(d, "time", 0)) >= mid_ts] if raw_deals else []
        except Exception:
            hist_deals = []

        # Sección de últimos trades cerrados de la jornada
        hist_section = ""
        if hist_deals:
            hist_section = "\n📜 <b>ÚLTIMOS TRADES CERRADOS:</b>\n"
            for d in list(reversed(hist_deals))[:5]:
                d_sym = html.escape(clean_symbol(d.symbol))
                d_vol = d.volume
                d_side = "BUY" if d.type == 1 else "SELL"
                d_net = d.profit + d.swap + d.commission
                d_icon = "🟢" if d_net >= 0 else "🔴"
                hist_section += f"• <b>{d_sym}</b> {d_side} {d_vol:.2f} ➔ {d_icon} <b>${d_net:+.2f}</b>\n"

        footer = f"\n⏱ <i>{datetime.now().strftime('%I:%M:%S %p')} · Respuesta Automática de Bot</i>"
        inline_keyboard.append([
            {"text": "🔄 Actualizar Estado", "callback_data": "cmd_status"},
            {"text": "🎛️ Menú Principal", "callback_data": "back_to_menu"},
        ])
        markup = {"inline_keyboard": inline_keyboard}
        return header + pos_section + hist_section + footer, markup

    except Exception as exc:
        return f"⚠️ <b>Error generando estado:</b> {html.escape(str(exc))}", None


def build_learning_summary_message(engine: Optional[Any] = None) -> Tuple[str, Dict[str, Any]]:
    """Genera reporte del Diario Cuantitativo & Autoaprendizaje Bayesiano con botón toggle."""
    cfg_path = Path(__file__).resolve().parent / "trader" / "config.json"
    cfg = read_json_safe(cfg_path, {})
    learn = get_learning_engine()
    try:
        sync_res = learn.sync_from_mt5(engine=engine, lookback_days=30)
    except Exception:
        sync_res = {"new_trades_synced": 0}
    stats = learn.get_stats()
    ov = stats.get("overall", {})
    learn_on = bool(cfg.get("enable_learning", True))

    telem = learn.get_execution_telemetry_summary()
    ov_pnl = float(ov.get("net_pnl_usd") if ov.get("net_pnl_usd") is not None else ov.get("total_pnl_usd", 0.0))
    cur_streak = int(stats.get("current_streak") if stats.get("current_streak") is not None else stats.get("recent_streak", 0))
    lines = [
        "🧠 <b>DIARIO CUANTITATIVO &amp; BAYESIANO</b>",
        "━━━━━━━━━━━━━━",
        f"• <b>Estado:</b> {'🟢 ACTIVO (Pesos Bayesianos Aplicados)' if learn_on else '🔴 PAUSADO (Solo Registro)'}",
        f"• <b>Trades Analizados (30d):</b> <code>{ov.get('trades', 0)}</code> (Nuevos: {sync_res.get('new_trades_synced', 0)})",
        f"• <b>Win Rate:</b> <code>{ov.get('win_rate_pct', 0.0)}%</code> | <b>Promedio R:</b> <code>{ov.get('avg_r', 0.0):+.2f}R</code> | <b>P&amp;L Neto:</b> <code>${ov_pnl:+.2f}</code>",
        f"• <b>Pico HWM:</b> <code>${stats.get('high_water_mark_usd', 0.0):,.2f} USD</code> | <b>Racha:</b> <code>{cur_streak:+d}</code>",
        (
            f"• <b>Telemetría Ejecución ({telem.get('total_fills', 0)} fills):</b> "
            f"<code>Slip {telem.get('avg_slippage_pips', 0.0):+.2f}p</code> (P95 {telem.get('p95_slippage_pips', 0.0):.2f}p) | "
            f"<code>Spr {telem.get('avg_spread_pips', 0.0):.2f}p</code> | <code>{telem.get('avg_latency_ms', 0.0):.0f}ms</code>"
        ),
    ]
    by_sym = stats.get("by_symbol", {})
    if by_sym:
        lines.append("\n<b>Rendimiento Bayesiano por Par:</b>")
        for sym_k, d in sorted(by_sym.items())[:6]:
            lines.append(
                f"• <b>{sym_k}:</b> {d.get('trades', 0)}t | WR {d.get('win_rate_pct', 0.0)}% "
                f"(Bayes {d.get('bayes_win_rate_pct', 50.0)}%) | {d.get('avg_r', 0.0):+.2f}R"
            )
    else:
        lines.append("\n<i>Aún no hay trades cerrados registrados en los últimos 30 días. El diario aprenderá automáticamente de cada cierre real.</i>")

    markup = {
        "inline_keyboard": [
            [{"text": f"{'🔴 Pausar Autoaprendizaje' if learn_on else '🟢 Activar Autoaprendizaje'}", "callback_data": "toggle_learning"}],
            [{"text": "🔙 Volver al Menú Principal", "callback_data": "back_to_menu"}],
        ]
    }
    return "\n".join(lines), markup


POLLER_LOCK_PATH = Path(__file__).resolve().parent / "trader" / "state" / "telegram_poller.lock"


class _SingleInstancePollerLock:
    """
    Bloqueo exclusivo a nivel de sistema operativo (`msvcrt.locking` en Windows / `fcntl.flock` en POSIX).
    El kernel libera el candado automáticamente si el proceso muere, se cierra la consola bruscamente
    o Windows se reinicia (cero lockfiles huérfanos / stale lockfiles).
    """

    def __init__(self, lock_path: Optional[Path] = None) -> None:
        self.lock_path = Path(lock_path) if lock_path is not None else POLLER_LOCK_PATH
        self._fh: Optional[Any] = None
        self._guard = threading.Lock()
        self._atexit_registered = False

    @property
    def is_held(self) -> bool:
        return self._fh is not None

    def acquire(self) -> bool:
        with self._guard:
            if self._fh is not None:
                return True
            self.lock_path.parent.mkdir(parents=True, exist_ok=True)
            fd = None
            fh = None
            try:
                fd = os.open(str(self.lock_path), os.O_CREAT | os.O_RDWR)
                fh = os.fdopen(fd, "r+b")
                fd = None
                fh.seek(0)
                if os.name == "nt" and msvcrt is not None:
                    msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
                elif fcntl is not None:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                try:
                    fh.seek(0)
                    fh.write(f"{os.getpid():<16}\n".encode("ascii"))
                    fh.truncate()
                    fh.flush()
                except Exception:
                    pass
                self._fh = fh
                if not self._atexit_registered:
                    atexit.register(self.release)
                    self._atexit_registered = True
                return True
            except OSError:
                if fh is not None:
                    try:
                        fh.close()
                    except Exception:
                        pass
                elif fd is not None:
                    try:
                        os.close(fd)
                    except Exception:
                        pass
                return False

    def release(self) -> None:
        with self._guard:
            fh = self._fh
            self._fh = None
            if fh is None:
                return
            try:
                fh.seek(0)
                if os.name == "nt" and msvcrt is not None:
                    msvcrt.locking(fh.fileno(), msvcrt.LK_UNLCK, 1)
                elif fcntl is not None:
                    fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
            except Exception:
                pass
            try:
                fh.close()
            except Exception:
                pass


class TelegramCommandListener:
    """Escucha y responde a comandos interactivos de Telegram (ej. 'status', 'help') en segundo plano."""

    def __init__(
        self,
        engine: Optional[Any] = None,
        lock_path: Optional[Path] = None,
        ai_cooldown_seconds: float = 10.0,
    ) -> None:
        self.engine = engine
        self.running = False
        self.thread: Optional[threading.Thread] = None
        self.last_update_id = 0
        self.active_ai_ticket: Optional[int] = None
        self.ai_conversations: Dict[int, List[Dict[str, str]]] = {}
        self.ai_ticket_models: Dict[int, str] = {}
        self._poller_lock = _SingleInstancePollerLock(lock_path=lock_path)
        self._ai_guard_lock = threading.Lock()
        self._ai_conv_lock = threading.Lock()
        self._ai_inflight: set[str] = set()
        self._ai_last_ts: Dict[str, float] = {}
        self.ai_cooldown_seconds = float(ai_cooldown_seconds)
        self._conflict_streak = 0
        self._owns_listener_role = False

    def _try_acquire_ai_guard(self, guard_key: str) -> Tuple[bool, str]:
        """Candado anti-doble clic y límite de concurrencia por usuario/ticket (evita doble cobro OpenRouter)."""
        now_m = time.monotonic()
        with self._ai_guard_lock:
            if guard_key in self._ai_inflight:
                return False, "⏳ Ya hay una consulta IA en curso para este ticket. Espera a que termine."
            last_t = self._ai_last_ts.get(guard_key)
            if last_t is not None and (now_m - last_t) < self.ai_cooldown_seconds:
                rem = max(1, int(round(self.ai_cooldown_seconds - (now_m - last_t))))
                return False, f"⏳ Cooldown anti-doble clic activo ({rem}s restantes) para evitar llamadas duplicadas a OpenRouter."
            self._ai_inflight.add(guard_key)
            self._ai_last_ts[guard_key] = now_m
            return True, ""

    def _release_ai_guard(self, guard_key: str) -> None:
        with self._ai_guard_lock:
            self._ai_inflight.discard(guard_key)

    @staticmethod
    def _is_emergency_update(update: Dict[str, Any]) -> bool:
        """Prioriza /stop, /pause, /close_all, /close y confirm_close_* antes de cualquier otra actualización."""
        cb = update.get("callback_query")
        if cb:
            cb_data = str(cb.get("data", "")).strip().lower()
            return (
                cb_data in ("toggle_bot_pause", "bot_pause", "confirm_close_all")
                or cb_data.startswith("confirm_close_")
            )
        msg = update.get("message") or update.get("edited_message")
        if msg:
            raw_text = str(msg.get("text", "")).strip().lower()
            if raw_text.startswith("/") and "@" in raw_text.split()[0]:
                first_tok = raw_text.split()[0]
                raw_text = first_tok.split("@")[0] + raw_text[len(first_tok):]
            toks = raw_text.split()
            is_slashless_close = (
                len(toks) == 2
                and "?" not in raw_text
                and toks[0] in ("close", "cerrar")
                and (
                    toks[1].isdigit()
                    or toks[1] in (
                        "all", "todas", "todo", "eurusd", "gbpusd", "usdjpy", "usdcad",
                        "usdchf", "audusd", "nzdusd", "xauusd", "btcusd", "us100", "ustec", "nas100",
                    )
                )
            )
            return (
                raw_text in ("stop", "/stop", "parar", "pausar", "/pause", "close_all", "/close_all")
                or raw_text.startswith("/close ")
                or raw_text.startswith("/cerrar ")
                or is_slashless_close
            )
        return False

    def _sleep_interruptible(self, seconds: float) -> None:
        deadline = time.monotonic() + max(0.0, float(seconds))
        while self.running and time.monotonic() < deadline:
            time.sleep(min(0.25, max(0.0, deadline - time.monotonic())))

    def _register_bot_commands(self) -> Dict[str, Any]:
        """Limpia caché vieja de Telegram y registra la lista oficial de comandos For Traders Prop Firm."""
        bot_token = os.getenv("TELEGRAM_BOT_TOKEN") or TELEGRAM_BOT_TOKEN
        auth_chat_id = str(os.getenv("TELEGRAM_CHAT_ID") or TELEGRAM_CHAT_ID).strip()
        if not bot_token:
            return {"ok": False, "error": "missing_token"}
        cmds = [
            {"command": "menu", "description": "Panel de control For Traders v3.0"},
            {"command": "estrategia", "description": "Manual completo v3.0 (indicadores, SL/TP, escalonado)"},
            {"command": "status", "description": "Balance, equidad, margen, DD y posiciones MT5"},
            {"command": "audit", "description": "Auditoría Neon (effort=high) de ticket o último activo"},
            {"command": "ia", "description": "Auditoría IA post-ejecución y chat en vivo por ticket"},
            {"command": "cerrar_chat", "description": "Cerrar conversación activa con la IA"},
            {"command": "horarios", "description": "Ventanas DST, presupuesto ADR y cierres (VNZ)"},
            {"command": "be", "description": "BE en salida única (+0.8R/+1.0R/+1.2R/+1.5R/OFF)"},
            {"command": "calendario", "description": "Calendario económico ForexFactory"},
            {"command": "regimen", "description": "Régimen de mercado y casos v3.0 (ADX/ATR15)"},
            {"command": "aprendizaje", "description": "Diario Bayesiano & telemetría slippage"},
            {"command": "stop", "description": "Pausar nuevas entradas automáticas"},
            {"command": "start_bot", "description": "Reanudar entradas automáticas"},
            {"command": "close_all", "description": "Cerrar todas las posiciones en MT5"},
            {"command": "help", "description": "Guía de comandos Prop Firm v3.0"},
        ]

        scopes: List[Optional[Dict[str, Any]]] = [None, {"type": "all_private_chats"}]
        if auth_chat_id:
            try:
                scopes.append({"type": "chat", "chat_id": int(auth_chat_id)})
            except ValueError:
                pass

        last_ok = True
        results: List[Dict[str, Any]] = []
        for scope in scopes:
            for lang in ("", "es"):
                base_payload: Dict[str, Any] = {}
                if scope is not None:
                    base_payload["scope"] = scope
                if lang:
                    base_payload["language_code"] = lang
                try:
                    del_req = urllib.request.Request(
                        f"https://api.telegram.org/bot{bot_token}/deleteMyCommands",
                        data=json.dumps(base_payload).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                    )
                    urllib.request.urlopen(del_req, timeout=6).close()
                except Exception:
                    pass

                # Registrar comandos en scope global/all_private_chats y chat específico
                set_payload = dict(base_payload)
                set_payload["commands"] = cmds
                try:
                    req = urllib.request.Request(
                        f"https://api.telegram.org/bot{bot_token}/setMyCommands",
                        data=json.dumps(set_payload).encode("utf-8"),
                        headers={"Content-Type": "application/json"},
                    )
                    with urllib.request.urlopen(req, timeout=6) as resp:
                        res = json.loads(resp.read().decode("utf-8"))
                        results.append({"scope": scope, "lang": lang, "ok": res.get("ok")})
                        if not res.get("ok"):
                            last_ok = False
                except Exception as exc:
                    results.append({"scope": scope, "lang": lang, "ok": False, "error": str(exc)})
                    last_ok = False
        return {"ok": last_ok, "results": results}

    def is_alive(self) -> bool:
        return bool(self.running and self.thread is not None and self.thread.is_alive())

    def start(self) -> bool:
        if self.is_alive():
            return True
        if not self._poller_lock.acquire():
            print(
                "[TelegramListener] Otro proceso activo ya posee el candado de getUpdates "
                "(OS lock) — omitiendo poller duplicado para evitar HTTP 409 Conflict."
            )
            return False
        self._owns_listener_role = True
        self.running = True
        threading.Thread(target=self._register_bot_commands, daemon=True).start()
        self.thread = threading.Thread(target=self._poll_loop, daemon=True, name="TelegramPoller")
        self.thread.start()
        return True

    def stop(self) -> None:
        self.running = False
        self._owns_listener_role = False
        self._poller_lock.release()

    def _poll_loop(self) -> None:
        bot_token = os.getenv("TELEGRAM_BOT_TOKEN") or TELEGRAM_BOT_TOKEN
        auth_chat_id = str(os.getenv("TELEGRAM_CHAT_ID") or TELEGRAM_CHAT_ID).strip()
        if not bot_token or not auth_chat_id:
            self._poller_lock.release()
            return

        try:
            while self.running:
                try:
                    url = f"https://api.telegram.org/bot{bot_token}/getUpdates?offset={self.last_update_id + 1}&timeout=8"
                    req = urllib.request.Request(url)
                    with urllib.request.urlopen(req, timeout=12) as resp:
                        data = json.loads(resp.read().decode("utf-8"))

                    self._conflict_streak = 0
                    if data.get("ok"):
                        updates = data.get("result", []) or []
                        self._handle_updates_batch(updates, auth_chat_id)
                except urllib.error.HTTPError as http_exc:
                    if http_exc.code == 409:
                        self._conflict_streak += 1
                        backoff_s = min(60, 10 * (2 ** (self._conflict_streak - 1)))
                        print(
                            f"[TelegramListener] ⚠️ HTTP 409 Conflict en getUpdates "
                            f"(intento #{self._conflict_streak}) — backoff {backoff_s}s."
                        )
                        self._sleep_interruptible(backoff_s)
                    else:
                        print(f"[TelegramListener] ⚠️ Error HTTP {http_exc.code} en getUpdates: {http_exc.reason}")
                        self._sleep_interruptible(3)
                except Exception:
                    self._sleep_interruptible(3)
        finally:
            self._poller_lock.release()

    def _handle_updates_batch(self, updates: List[Dict[str, Any]], auth_chat_id: str) -> None:
        """
        Avanza `last_update_id` de forma monótona y procesa comandos de emergencia
        (`/stop`, `/close_all`, `confirm_close_*`) con prioridad absoluta antes del resto del lote.
        """
        if not updates:
            return
        max_uid = max(int(u.get("update_id", 0)) for u in updates)
        if max_uid > self.last_update_id:
            self.last_update_id = max_uid

        emergency_first = [u for u in updates if self._is_emergency_update(u)]
        regular_next = [u for u in updates if not self._is_emergency_update(u)]
        for update in emergency_first + regular_next:
            self._handle_update(update, auth_chat_id)

    def _handle_update(self, update: Dict[str, Any], auth_chat_id: str) -> None:
        for _single in (update,):
            if True:
                if True:
                    for update in (_single,):
                        # 1. Procesar Callback Query (Botones inline pulsados para cerrar posiciones)
                        cb = update.get("callback_query")
                        if cb:
                            cb_id = cb.get("id")
                            cb_from_id = str(cb.get("from", {}).get("id", "")).strip()
                            cb_data = str(cb.get("data", "")).strip()

                            if cb_from_id == auth_chat_id:
                                from mt5_execution_engine import get_shared_mt5_engine
                                eng = self.engine or get_shared_mt5_engine()

                                if cb_data.startswith("close_"):
                                    param = cb_data.replace("close_", "")
                                    if param == "all":
                                        open_pos = eng.get_open_positions()
                                        if not open_pos:
                                            answer_callback_query(cb_id, text="No hay posiciones abiertas para cerrar.")
                                        else:
                                            tot_net = sum(calculate_position_net_pnl(p)[0] for p in open_pos)
                                            tot_net = round(tot_net, 2)
                                            tot_str = f"+${tot_net:.2f}" if tot_net >= 0 else f"-${abs(tot_net):.2f}"
                                            state_lbl = "Estado ✅ · Ganancia" if tot_net >= 0 else "Estado ❌ · Pérdida"
                                            state_emoji = "🟢" if tot_net >= 0 else "🔴"

                                            # Doble confirmación obligatoria (evita cierres accidentales desde el teléfono)
                                            answer_callback_query(cb_id, text="⚠️ Confirmación requerida antes de cerrar.")
                                            confirm_text = (
                                                f"⚠️ <b>CONFIRMACIÓN DE CIERRE TOTAL ({state_lbl})</b>\n"
                                                "━━━━━━━━━━━━━━\n"
                                                f"Flotante neto global actual: {state_emoji} <b>{tot_str} USD</b>.\n\n"
                                                f"¿Confirmas el cierre de <b>TODAS</b> las ({len(open_pos)}) posiciones en MT5?"
                                            )
                                            confirm_kb = {
                                                "inline_keyboard": [
                                                    [
                                                        {"text": f"⚠️ Confirmar Cierre Total ({tot_str})", "callback_data": "confirm_close_all"},
                                                        {"text": "↩️ Cancelar", "callback_data": "cancel_close"}
                                                    ]
                                                ]
                                            }
                                            send_telegram_message(confirm_text, chat_id=cb_from_id, reply_markup=confirm_kb)
                                    else:
                                        try:
                                            target_ticket = int(param)
                                            open_pos = eng.get_open_positions()
                                            target_pos = next((p for p in open_pos if int(p.get("ticket", 0)) == target_ticket), None)
                                            if not target_pos:
                                                answer_callback_query(cb_id, text=f"La posición #{target_ticket} ya no está abierta.")
                                            else:
                                                pos_net, total_fee = calculate_position_net_pnl(target_pos)
                                                clean_sym = clean_symbol(target_pos.get("symbol", "SYM"))

                                                # Doble confirmación obligatoria para CUALQUIER posición (✅ o ❌)
                                                is_pos_win = pos_net >= 0
                                                state_lbl = "Estado ✅ · Ganancia" if is_pos_win else "Estado ❌ · Pérdida"
                                                net_emoji = "🟢" if is_pos_win else "🔴"
                                                answer_callback_query(cb_id, text=f"⚠️ Confirma cierre de #{target_ticket}.")
                                                net_str = f"+${pos_net:.2f}" if is_pos_win else f"-${abs(pos_net):.2f}"
                                                p_profit = float(target_pos.get("profit", 0.0))
                                                gross_str = f"+${p_profit:.2f}" if p_profit >= 0 else f"-${abs(p_profit):.2f}"
                                                confirm_text = (
                                                    f"⚠️ <b>CONFIRMACIÓN DE CIERRE ({state_lbl})</b>\n"
                                                    "━━━━━━━━━━━━━━\n"
                                                    f"Posición <b>#{target_ticket} {clean_sym}</b>:\n\n"
                                                    f"• Flotante Bruto: <b>{gross_str} USD</b>\n"
                                                    f"• Comisión total: <code>-${total_fee:.2f} USD</code>\n"
                                                    f"• 💰 <b>Neto a liquidar:</b> {net_emoji} <b>{net_str} USD</b>\n\n"
                                                    f"¿Confirmas cerrar manualmente la orden <b>#{target_ticket}</b> ({net_str} USD)?"
                                                )
                                                confirm_kb = {
                                                    "inline_keyboard": [
                                                        [
                                                            {"text": f"⚠️ Confirmar Cierre #{target_ticket}", "callback_data": f"confirm_close_{target_ticket}"},
                                                            {"text": "↩️ Cancelar", "callback_data": "cancel_close"}
                                                        ]
                                                    ]
                                                }
                                                send_telegram_message(confirm_text, chat_id=cb_from_id, reply_markup=confirm_kb)
                                        except Exception as exc:
                                            answer_callback_query(cb_id, text="Error procesando ticket.")
                                            send_telegram_message(f"⚠️ Error: {html.escape(str(exc))}", chat_id=cb_from_id)

                                elif cb_data.startswith("confirm_close_"):
                                    param = cb_data.replace("confirm_close_", "")
                                    msg_obj = cb.get("message")
                                    msg_id = msg_obj.get("message_id") if msg_obj else None

                                    if param == "all":
                                        # Acción local prioritaria en MT5 ANTES de responder a Telegram
                                        results = eng.close_all_positions()
                                        closed_count = sum(1 for r in results if r.get("ok"))
                                        print(f"\n[Telegram] 🚨 CIERRE TOTAL ejecutado ({closed_count} posiciones cerradas en MT5).")
                                        def _notify_close_all(_cb=cb_id, _cid=cb_from_id, _mid=msg_id, _cnt=closed_count) -> None:
                                            answer_callback_query(_cb, text=f"Cierre confirmado: {_cnt} posiciones.")
                                            if _mid:
                                                edit_telegram_message_text(
                                                    f"🚨 <b>CIERRE TOTAL CONFIRMADO</b>\nSe liquidaron {_cnt} posiciones en MetaTrader 5.",
                                                    chat_id=_cid,
                                                    message_id=_mid,
                                                )
                                            else:
                                                send_telegram_message(
                                                    f"🚨 <b>Cierre Total Confirmado:</b> Se cerraron {_cnt} posiciones en MetaTrader 5.",
                                                    chat_id=_cid,
                                                )
                                        threading.Thread(target=_notify_close_all, daemon=True).start()
                                    else:
                                        try:
                                            target_ticket = int(param)
                                            res_close = eng.close_position(target_ticket)
                                            if res_close.get("ok"):
                                                sym_esc = html.escape(str(res_close.get("symbol", "")))
                                                def _notify_close_one(_cb=cb_id, _cid=cb_from_id, _mid=msg_id, _tk=target_ticket, _s=sym_esc) -> None:
                                                    answer_callback_query(_cb, text=f"Posición #{_tk} cerrada.")
                                                    if _mid:
                                                        edit_telegram_message_text(
                                                            f"🔴 <b>Posición #{_tk} ({_s}) CERRADA tras confirmación.</b>",
                                                            chat_id=_cid,
                                                            message_id=_mid,
                                                        )
                                                    else:
                                                        send_telegram_message(
                                                            f"🔴 <b>Posición #{_tk} ({_s}) CERRADA tras confirmación del usuario.</b>",
                                                            chat_id=_cid,
                                                        )
                                                threading.Thread(target=_notify_close_one, daemon=True).start()
                                            else:
                                                err = str(res_close.get("error", res_close.get("comment", "Error")))
                                                def _notify_close_err(_cb=cb_id, _cid=cb_from_id, _tk=target_ticket, _e=err) -> None:
                                                    answer_callback_query(_cb, text=f"Error: {_e[:120]}")
                                                    send_telegram_message(f"⚠️ No se pudo cerrar #{_tk}: {html.escape(_e)}", chat_id=_cid)
                                                threading.Thread(target=_notify_close_err, daemon=True).start()
                                        except Exception as exc:
                                            err_exc = str(exc)
                                            def _notify_close_exc(_cb=cb_id, _cid=cb_from_id, _e=err_exc) -> None:
                                                answer_callback_query(_cb, text="Error procesando ticket.")
                                                send_telegram_message(f"⚠️ Error: {html.escape(_e)}", chat_id=_cid)
                                            threading.Thread(target=_notify_close_exc, daemon=True).start()

                                elif cb_data == "cancel_close":
                                    answer_callback_query(cb_id, text="Cierre cancelado.")
                                    msg_obj = cb.get("message")
                                    msg_id = msg_obj.get("message_id") if msg_obj else None
                                    if msg_id:
                                        edit_telegram_message_text(
                                            "↩️ <b>Cierre cancelado.</b>\nLas posiciones se mantienen abiertas bajo la supervisión de SL y TP.",
                                            chat_id=cb_from_id,
                                            message_id=msg_id,
                                        )
                                    else:
                                        send_telegram_message(
                                            "↩️ <b>Cierre cancelado:</b> Las posiciones se mantienen abiertas bajo la supervisión de SL y TP.",
                                            chat_id=cb_from_id,
                                        )
                                elif cb_data in ("toggle_bot_pause", "bot_pause", "bot_resume"):
                                    # Acción local prioritaria atómica (bajo CONFIG_FILE_LOCK) ANTES de responder a Telegram
                                    cfg_path = Path(__file__).resolve().parent / "trader" / "config.json"
                                    new_paused_box = {"val": False}
                                    def _mut_pause(c: Dict[str, Any]) -> None:
                                        cur_p = bool(c.get("bot_paused", False))
                                        np = True if cb_data == "bot_pause" else (False if cb_data == "bot_resume" else (not cur_p))
                                        c["bot_paused"] = np
                                        new_paused_box["val"] = np
                                    update_json_atomic(cfg_path, _mut_pause)
                                    new_paused = new_paused_box["val"]
                                    lbl_p = "⏸️ Bot pausado" if new_paused else "🟢 Bot operando"
                                    print(f"\n[Telegram] {lbl_p} desde botón de control.")
                                    msg_obj = cb.get("message")
                                    _mid_pause = msg_obj.get("message_id") if msg_obj else None
                                    def _notify_pause(_cb=cb_id, _lbl=lbl_p, _cid=cb_from_id, _mid=_mid_pause) -> None:
                                        answer_callback_query(_cb, text=_lbl)
                                        menu_text, menu_markup = generate_main_menu_message(self.engine)
                                        if _mid:
                                            edit_telegram_message_text(
                                                menu_text,
                                                chat_id=_cid,
                                                message_id=_mid,
                                                reply_markup=menu_markup,
                                            )
                                        else:
                                            send_telegram_message(menu_text, chat_id=_cid, reply_markup=menu_markup)
                                    threading.Thread(target=_notify_pause, daemon=True).start()
                                elif cb_data == "toggle_be_sensitivity":
                                    cfg_path = Path(__file__).resolve().parent / "trader" / "config.json"
                                    be_box = {"val": 1.45}
                                    def _mut_be_cb(c: Dict[str, Any]) -> None:
                                        cur_v = _parse_be_value(c.get("break_even_trigger_r"))
                                        nxt_v = _next_be_value(cur_v)
                                        c["break_even_trigger_r"] = nxt_v
                                        be_box["val"] = nxt_v
                                    update_json_atomic(cfg_path, _mut_be_cb)
                                    new_be = be_box["val"]
                                    answer_callback_query(cb_id, text=f"BE+: {_format_be_label(new_be)}")
                                    menu_text, menu_markup = generate_main_menu_message(self.engine)
                                    msg_obj = cb.get("message")
                                    if msg_obj and msg_obj.get("message_id"):
                                        edit_telegram_message_text(
                                            menu_text,
                                            chat_id=cb_from_id,
                                            message_id=msg_obj["message_id"],
                                            reply_markup=menu_markup,
                                        )
                                    else:
                                        send_telegram_message(menu_text, chat_id=cb_from_id, reply_markup=menu_markup)
                                elif cb_data in ("refresh_menu", "back_to_menu"):
                                    answer_callback_query(cb_id, text="Estado actualizado")
                                    menu_text, menu_markup = generate_main_menu_message(self.engine)
                                    msg_obj = cb.get("message")
                                    if msg_obj and msg_obj.get("message_id"):
                                        edit_telegram_message_text(
                                            menu_text,
                                            chat_id=cb_from_id,
                                            message_id=msg_obj["message_id"],
                                            reply_markup=menu_markup,
                                        )
                                    else:
                                        send_telegram_message(menu_text, chat_id=cb_from_id, reply_markup=menu_markup)
                                elif cb_data == "cmd_status":
                                    answer_callback_query(cb_id)
                                    status_msg, markup = generate_account_status_message(self.engine)
                                    send_telegram_message(status_msg, chat_id=cb_from_id, reply_markup=markup)
                                    try:
                                        from trade_chart_renderer import dispatch_live_position_chart_telegram_async
                                        for _pos_st in (self.engine.get_open_positions() or [])[:3]:
                                            dispatch_live_position_chart_telegram_async(self.engine, _pos_st, chat_id=cb_from_id)
                                    except Exception:
                                        pass
                                elif cb_data == "cmd_horarios":
                                    answer_callback_query(cb_id)
                                    sch_msg, sch_markup = build_optimal_schedule_message()
                                    send_telegram_message(sch_msg, chat_id=cb_from_id, reply_markup=sch_markup)
                                elif cb_data == "cmd_calendario":
                                    answer_callback_query(cb_id, text="Consultando ForexFactory...")
                                    def _run_cb_cal(_cid: str = cb_from_id) -> None:
                                        cal_msg, cal_markup = build_calendar_message()
                                        send_telegram_message(cal_msg, chat_id=_cid, reply_markup=cal_markup)
                                    threading.Thread(target=_run_cb_cal, daemon=True).start()
                                elif cb_data == "cmd_regimen":
                                    answer_callback_query(cb_id, text="Analizando régimen MT5...")
                                    def _run_cb_reg(_cid: str = cb_from_id) -> None:
                                        reg_msg, reg_markup = build_regime_message(self.engine)
                                        send_telegram_message(reg_msg, chat_id=_cid, reply_markup=reg_markup)
                                    threading.Thread(target=_run_cb_reg, daemon=True).start()
                                elif cb_data == "cmd_aprendizaje":
                                    answer_callback_query(cb_id)
                                    l_msg, l_markup = build_learning_summary_message(self.engine)
                                    msg_obj = cb.get("message")
                                    if msg_obj and msg_obj.get("message_id"):
                                        edit_telegram_message_text(l_msg, chat_id=cb_from_id, message_id=msg_obj["message_id"], reply_markup=l_markup)
                                    else:
                                        send_telegram_message(l_msg, chat_id=cb_from_id, reply_markup=l_markup)
                                elif cb_data == "toggle_learning":
                                    cfg_path = Path(__file__).resolve().parent / "trader" / "config.json"
                                    learn_box = {"val": True}
                                    def _mut_learn_cb(c: Dict[str, Any]) -> None:
                                        nv = not bool(c.get("enable_learning", True))
                                        c["enable_learning"] = nv
                                        learn_box["val"] = nv
                                    update_json_atomic(cfg_path, _mut_learn_cb)
                                    answer_callback_query(cb_id, text=f"Autoaprendizaje {'ACTIVADO' if learn_box['val'] else 'PAUSADO'}")
                                    l_msg, l_markup = build_learning_summary_message(self.engine)
                                    msg_obj = cb.get("message")
                                    if msg_obj and msg_obj.get("message_id"):
                                        edit_telegram_message_text(l_msg, chat_id=cb_from_id, message_id=msg_obj["message_id"], reply_markup=l_markup)
                                    else:
                                        send_telegram_message(l_msg, chat_id=cb_from_id, reply_markup=l_markup)
                                elif cb_data == "cmd_help":
                                    answer_callback_query(cb_id)
                                    help_text, help_markup = build_help_message()
                                    send_telegram_message(help_text, chat_id=cb_from_id, reply_markup=help_markup)
                                elif cb_data == "cmd_estrategia" or cb_data.startswith("cmd_estrategia_"):
                                    p_idx = 0
                                    if cb_data.startswith("cmd_estrategia_"):
                                        tail_p = cb_data.replace("cmd_estrategia_", "").strip()
                                        if tail_p.isdigit():
                                            p_idx = int(tail_p)
                                    answer_callback_query(cb_id, text=f"Estrategia {STRATEGY_VERSION} · Pág. {p_idx + 1}/4")
                                    est_msg, est_kb = build_strategy_manual_message(p_idx)
                                    msg_obj = cb.get("message")
                                    if msg_obj and msg_obj.get("message_id"):
                                        edited_est = edit_telegram_message_text(
                                            est_msg,
                                            chat_id=cb_from_id,
                                            message_id=int(msg_obj["message_id"]),
                                            reply_markup=est_kb,
                                        )
                                        if not edited_est:
                                            send_telegram_message(est_msg, chat_id=cb_from_id, reply_markup=est_kb)
                                    else:
                                        send_telegram_message(est_msg, chat_id=cb_from_id, reply_markup=est_kb)
                                elif cb_data == "cmd_ia":
                                    answer_callback_query(cb_id)
                                    from ai_trade_advisor import build_ai_model_selector_message, build_ai_picker_message
                                    picker_msg, picker_kb, single_t = build_ai_picker_message(self.engine)
                                    if single_t:
                                        sel_msg, sel_kb = build_ai_model_selector_message(single_t, engine=self.engine)
                                        send_telegram_message(sel_msg, chat_id=cb_from_id, reply_markup=sel_kb)
                                    else:
                                        send_telegram_message(picker_msg, chat_id=cb_from_id, reply_markup=picker_kb)
                                elif cb_data == "ai_comm_menu":
                                    answer_callback_query(cb_id, text="Selector de modelo IA...")
                                    try:
                                        from ai_trade_advisor import build_committee_model_selector_message
                                        c_msg, c_kb = build_committee_model_selector_message()
                                        send_telegram_message(c_msg, chat_id=cb_from_id, reply_markup=c_kb)
                                    except Exception as comm_exc:
                                        send_telegram_message(
                                            f"⚠️ Error abriendo selector de modelo IA: {html.escape(str(comm_exc))}",
                                            chat_id=cb_from_id,
                                        )
                                elif cb_data.startswith("ai_comm_"):
                                    m_key_comm = cb_data.replace("ai_comm_", "").strip().lower()
                                    try:
                                        from ai_trade_advisor import (
                                            build_committee_model_selector_message,
                                            resolve_committee_model,
                                        )
                                        from llm_manager import get_llm_manager
                                        chosen = resolve_committee_model(m_key_comm)
                                        llm_mgr = get_llm_manager()
                                        llm_mgr.set_provider_and_model(
                                            chosen["provider"],
                                            chosen["model_id"],
                                            persist=True,
                                        )
                                        answer_callback_query(cb_id, text=f"✅ Modelo IA cambiado a {chosen['label']}")
                                        c_msg, c_kb = build_committee_model_selector_message(
                                            just_switched=f"{chosen['provider']} / {chosen['model_id']}"
                                        )
                                        cb_mid = (cb.get("message") or {}).get("message_id")
                                        if cb_mid:
                                            edited = edit_telegram_message_text(
                                                c_msg,
                                                chat_id=cb_from_id,
                                                message_id=int(cb_mid),
                                                reply_markup=c_kb,
                                            )
                                            if not edited:
                                                send_telegram_message(c_msg, chat_id=cb_from_id, reply_markup=c_kb)
                                        else:
                                            send_telegram_message(c_msg, chat_id=cb_from_id, reply_markup=c_kb)
                                    except Exception as comm_exc:
                                        answer_callback_query(cb_id, text="Error cambiando modelo")
                                        send_telegram_message(
                                            f"⚠️ Error cambiando modelo del Consenso: {html.escape(str(comm_exc))}",
                                            chat_id=cb_from_id,
                                        )
                                elif cb_data.startswith("ai_pos_"):
                                    try:
                                        target_ticket = int(cb_data.replace("ai_pos_", ""))
                                    except ValueError:
                                        target_ticket = 0
                                    answer_callback_query(cb_id, text=f"Elige IA para #{target_ticket}...")
                                    try:
                                        from ai_trade_advisor import build_ai_model_selector_message
                                        sel_msg, sel_kb = build_ai_model_selector_message(target_ticket, engine=self.engine)
                                        send_telegram_message(sel_msg, chat_id=cb_from_id, reply_markup=sel_kb)
                                    except Exception as ai_exc:
                                        send_telegram_message(
                                            f"⚠️ Error abriendo selector #{target_ticket}: {html.escape(str(ai_exc))}",
                                            chat_id=cb_from_id,
                                        )
                                elif cb_data.startswith("ai_run_"):
                                    parts_ai = cb_data.split("_")
                                    target_ticket = int(parts_ai[2]) if len(parts_ai) >= 3 and parts_ai[2].isdigit() else 0
                                    from ai_trade_advisor import analyze_open_position, get_active_advisor_model_key, resolve_advisor_model
                                    m_key = "_".join(parts_ai[3:]) if len(parts_ai) >= 4 else get_active_advisor_model_key()
                                    m_info = resolve_advisor_model(m_key)
                                    guard_k = f"ai_run:{cb_from_id}:{target_ticket}"
                                    ok_guard, guard_msg = self._try_acquire_ai_guard(guard_k)
                                    if not ok_guard:
                                        answer_callback_query(cb_id, text=guard_msg[:180])
                                        continue
                                    answer_callback_query(cb_id, text=f"Analizando #{target_ticket} con {m_info['label']}...")
                                    def _run_ai_pos_worker(
                                        _tk: int = target_ticket,
                                        _mi: Dict[str, Any] = m_info,
                                        _cid: str = cb_from_id,
                                        _gk: str = guard_k,
                                    ) -> None:
                                        try:
                                            send_telegram_chat_action("typing", chat_id=_cid)
                                            ai_msg, ai_kb, ai_meta = analyze_open_position(
                                                _tk,
                                                engine=self.engine,
                                                model_key=_mi["key"],
                                            )
                                            if ai_meta.get("ok"):
                                                with self._ai_conv_lock:
                                                    self.active_ai_ticket = _tk
                                                    self.ai_ticket_models[_tk] = _mi["key"]
                                                    self.ai_conversations[_tk] = [
                                                        {"role": "user", "content": str(ai_meta.get("initial_turn_user", ""))},
                                                        {"role": "assistant", "content": str(ai_meta.get("initial_turn_assistant", ""))},
                                                    ]
                                            send_telegram_long_html(ai_msg, chat_id=_cid, reply_markup=ai_kb, timeout=15)
                                            if ai_meta.get("context_data_html"):
                                                time.sleep(0.35)
                                                send_telegram_long_html(str(ai_meta["context_data_html"]), chat_id=_cid, timeout=15)
                                            try:
                                                from trade_chart_renderer import dispatch_live_position_chart_telegram_async
                                                _pos_ai = next(
                                                    (p for p in (self.engine.get_open_positions() or []) if int(p.get("ticket", 0)) == _tk),
                                                    None,
                                                )
                                                if _pos_ai is not None:
                                                    dispatch_live_position_chart_telegram_async(self.engine, _pos_ai, chat_id=_cid)
                                            except Exception:
                                                pass
                                        except Exception as ai_exc:
                                            send_telegram_message(
                                                f"⚠️ Error analizando #{_tk} ({html.escape(str(_mi['label']))}): {html.escape(str(ai_exc))}",
                                                chat_id=_cid,
                                            )
                                        finally:
                                            self._release_ai_guard(_gk)
                                    threading.Thread(target=_run_ai_pos_worker, daemon=True).start()
                                elif cb_data.startswith("ai_chat_"):
                                    try:
                                        target_ticket = int(cb_data.replace("ai_chat_", ""))
                                    except ValueError:
                                        target_ticket = 0
                                    open_pos = eng.get_open_positions()
                                    target_pos = next((p for p in open_pos if int(p.get("ticket", 0)) == target_ticket), None)
                                    if not target_pos:
                                        answer_callback_query(cb_id, text=f"#{target_ticket} ya no está abierta.")
                                        send_telegram_message(
                                            f"ℹ️ La posición <b>#{target_ticket}</b> ya no está abierta en MT5.",
                                            chat_id=cb_from_id,
                                            reply_markup={"inline_keyboard": [[{"text": "📂 Ver /status", "callback_data": "cmd_status"}]]},
                                        )
                                    else:
                                        from ai_trade_advisor import get_active_advisor_model_key, resolve_advisor_model
                                        m_key_act = self.ai_ticket_models.get(target_ticket) or get_active_advisor_model_key()
                                        m_info = resolve_advisor_model(m_key_act)
                                        self.active_ai_ticket = target_ticket
                                        self.ai_ticket_models[target_ticket] = m_info["key"]
                                        self.ai_conversations.setdefault(target_ticket, [])
                                        sym_c = clean_symbol(str(target_pos.get("symbol", "")))
                                        side_c = str(target_pos.get("side", ""))
                                        pos_net, _ = calculate_position_net_pnl(target_pos)
                                        answer_callback_query(cb_id, text=f"Chat {m_info['label']} fijado en #{target_ticket} {sym_c}")
                                        send_telegram_message(
                                            f"💬 <b>CHAT {html.escape(m_info['label'].upper())} ACTIVO · #{target_ticket} {html.escape(sym_c)} ({html.escape(side_c)})</b>\n"
                                            f"🧠 <b>Modelo:</b> {html.escape(m_info['btn'])} (<code>{html.escape(m_info['model_id'])}</code>)\n"
                                            "━━━━━━━━━━━━━━\n"
                                            f"• <b>Entrada:</b> <code>{target_pos.get('price_open')}</code> | <b>Actual:</b> <code>{target_pos.get('price_current')}</code>\n"
                                            f"• <b>SL:</b> <code>{target_pos.get('sl')}</code> | <b>TP:</b> <code>{target_pos.get('tp')}</code> | <b>Neto:</b> <b>${pos_net:+.2f}</b>\n\n"
                                            "✍️ <i>Escribe ahora cualquier pregunta y la IA elegida responderá SOLO sobre esta operación.</i>",
                                            chat_id=cb_from_id,
                                            reply_markup={
                                                "inline_keyboard": [
                                                    [
                                                        {"text": f"🔄 Analizar ({m_info['label']})", "callback_data": f"ai_run_{target_ticket}_{m_info['key']}"},
                                                        {"text": "🔀 Cambiar IA", "callback_data": f"ai_pos_{target_ticket}"},
                                                    ],
                                                    [
                                                        {"text": "🔒 Cerrar Chat IA", "callback_data": f"ai_close_{target_ticket}"},
                                                    ],
                                                ]
                                            },
                                        )
                                elif cb_data.startswith("ai_close"):
                                    t_closed = self.active_ai_ticket
                                    if "_" in cb_data and cb_data.replace("ai_close_", "").isdigit():
                                        t_btn = int(cb_data.replace("ai_close_", ""))
                                        self.ai_conversations.pop(t_btn, None)
                                        self.ai_ticket_models.pop(t_btn, None)
                                        if self.active_ai_ticket == t_btn:
                                            self.active_ai_ticket = None
                                        t_closed = t_btn
                                    else:
                                        if self.active_ai_ticket is not None:
                                            self.ai_conversations.pop(self.active_ai_ticket, None)
                                            self.ai_ticket_models.pop(self.active_ai_ticket, None)
                                        self.active_ai_ticket = None
                                    answer_callback_query(cb_id, text="Chat IA cerrado.")
                                    lbl_t = f" de #{t_closed}" if t_closed else ""
                                    send_telegram_message(
                                        f"🔒 <b>Conversación IA{lbl_t} cerrada.</b>\n"
                                        "Los comandos normales siguen activos y tus SL/TP continúan vigilados en MT5.\n"
                                        "Cuando quieras volver a analizar una operación, pulsa su botón en <code>/status</code> o usa <code>/ia</code>.",
                                        chat_id=cb_from_id,
                                        reply_markup={
                                            "inline_keyboard": [
                                                [
                                                    {"text": "📊 Ver /status", "callback_data": "cmd_status"},
                                                    {"text": "🎛️ Menú Principal", "callback_data": "back_to_menu"},
                                                ]
                                            ]
                                        },
                                    )
                                else:
                                    answer_callback_query(cb_id)
                            else:
                                answer_callback_query(cb_id, text="No autorizado.")
                            continue

                        # 2. Procesar Mensajes de texto normales
                        msg = update.get("message") or update.get("edited_message")
                        if not msg:
                            continue

                        sender_chat_id = str(msg.get("chat", {}).get("id", "")).strip()
                        # Medida estricta de seguridad: solo responder al dueño autorizado
                        if sender_chat_id != auth_chat_id:
                            continue

                        raw_text = str(msg.get("text", "")).strip()
                        cmd = raw_text.lower()
                        if cmd.startswith("/") and "@" in cmd.split()[0]:
                            first_tok = cmd.split()[0]
                            cmd = first_tok.split("@")[0] + cmd[len(first_tok):]

                        if cmd in ("menu", "/menu", "panel", "/panel"):
                            menu_msg, menu_markup = generate_main_menu_message(self.engine)
                            send_telegram_message(menu_msg, chat_id=sender_chat_id, reply_markup=menu_markup)
                        elif cmd in ("stop", "/stop", "parar", "pausar", "/pause"):
                            # Acción local prioritaria atómica (bajo CONFIG_FILE_LOCK) ANTES de notificar a Telegram
                            cfg_path = Path(__file__).resolve().parent / "trader" / "config.json"
                            update_json_atomic(cfg_path, lambda c: c.__setitem__("bot_paused", True))
                            print("\n[Telegram] ⏸️ /stop ejecutado localmente (bot_paused=True).")
                            send_telegram_message_async(
                                "⏸️ <b>BOT PAUSADO</b>\n"
                                "━━━━━━━━━━━━━━\n"
                                "Se han suspendido las nuevas órdenes. Las posiciones existentes continúan protegidas por sus SL y TP.\n"
                                "Para reanudar, escribe <code>/start</code> o <code>/menu</code>.",
                                chat_id=sender_chat_id,
                            )
                        elif cmd in ("start_bot", "/start_bot", "reanudar", "/resume"):
                            cfg_path = Path(__file__).resolve().parent / "trader" / "config.json"
                            update_json_atomic(cfg_path, lambda c: c.__setitem__("bot_paused", False))
                            print("\n[Telegram] ▶️ /start_bot ejecutado localmente (bot_paused=False).")
                            send_telegram_message_async(
                                "▶️ <b>BOT REANUDADO</b>\n"
                                "━━━━━━━━━━━━━━\n"
                                "El bot está activo y vigilando oportunidades dentro de las Killzones recomendadas.",
                                chat_id=sender_chat_id,
                            )
                        elif cmd in ("status", "/status", "estatus", "balance", "/balance", "cuenta", "/cuenta"):
                            status_msg, markup = generate_account_status_message(self.engine)
                            send_telegram_message(status_msg, chat_id=sender_chat_id, reply_markup=markup)
                            try:
                                from trade_chart_renderer import dispatch_live_position_chart_telegram_async
                                for _pos_st in (self.engine.get_open_positions() or [])[:3]:
                                    dispatch_live_position_chart_telegram_async(self.engine, _pos_st, chat_id=sender_chat_id)
                            except Exception:
                                pass
                        elif cmd in ("/start", "start"):
                            # Si estaba pausado, reanudar de forma atómica bajo CONFIG_FILE_LOCK
                            cfg_path = Path(__file__).resolve().parent / "trader" / "config.json"
                            def _mut_start(c: Dict[str, Any]) -> None:
                                if c.get("bot_paused", False):
                                    c["bot_paused"] = False
                            update_json_atomic(cfg_path, _mut_start)
                            menu_msg, menu_markup = generate_main_menu_message(self.engine)
                            send_telegram_message(menu_msg, chat_id=sender_chat_id, reply_markup=menu_markup)
                        elif cmd in ("/horarios", "horarios", "/sesiones", "sesiones"):
                            sch_msg, sch_markup = build_optimal_schedule_message()
                            send_telegram_message(sch_msg, chat_id=sender_chat_id, reply_markup=sch_markup)
                        elif (
                            cmd in ("/estrategia", "estrategia", "/manual", "manual", "/strategy", "strategy")
                            or cmd.startswith("/estrategia ")
                            or cmd.startswith("estrategia ")
                        ):
                            parts_e = raw_text.split()
                            p_num = 0
                            if len(parts_e) >= 2 and parts_e[1].strip().isdigit():
                                p_num = max(0, int(parts_e[1].strip()) - 1)
                            est_msg, est_kb = build_strategy_manual_message(p_num)
                            send_telegram_message(est_msg, chat_id=sender_chat_id, reply_markup=est_kb)
                        elif cmd in ("/be", "be") or cmd.startswith("/be ") or cmd.startswith("be "):
                            cfg_path = Path(__file__).resolve().parent / "trader" / "config.json"
                            parts = raw_text.split()
                            arg = parts[1].replace(",", ".").strip().lower() if len(parts) >= 2 else ""
                            be_cmd_box = {"val": 1.45}
                            def _mut_be_cmd(c: Dict[str, Any]) -> None:
                                if arg in ("off", "0", "0.0"):
                                    nb = 0.0
                                elif arg in ("0.8", "1.0", "1.2", "1.45", "1.5"):
                                    nb = float(arg)
                                else:
                                    nb = _next_be_value(_parse_be_value(c.get("break_even_trigger_r")))
                                c["break_even_trigger_r"] = nb
                                be_cmd_box["val"] = nb
                            update_json_atomic(cfg_path, _mut_be_cmd)
                            new_be = be_cmd_box["val"]
                            menu_msg, menu_markup = generate_main_menu_message(self.engine)
                            send_telegram_message(
                                f"🛡️ <b>BE+ fijado en {_format_be_label(new_be)}</b>\n━━━━━━━━━━━━━━\n" + menu_msg,
                                chat_id=sender_chat_id,
                                reply_markup=menu_markup,
                            )
                        elif cmd in ("/cambiar_cuenta", "cambiar_cuenta", "/fondeo", "fondeo", "/deriv", "deriv"):
                            menu_msg, menu_markup = generate_main_menu_message(self.engine)
                            send_telegram_message(
                                "🏦 <b>Cuenta única activa:</b> <code>For Traders [FT-15K]</code>.\n━━━━━━━━━━━━━━\n"
                                + menu_msg,
                                chat_id=sender_chat_id,
                                reply_markup=menu_markup,
                            )
                        elif (
                            cmd.startswith("/riesgo")
                            or cmd.startswith("riesgo")
                            or cmd.startswith("/dll")
                            or cmd.startswith("dll")
                            or cmd.startswith("/drawdown")
                            or cmd.startswith("drawdown")
                            or cmd.startswith("/maxtrades")
                            or cmd.startswith("maxtrades")
                            or cmd.startswith("/posiciones")
                            or cmd.startswith("posiciones")
                            or cmd.startswith("/maxpos")
                            or cmd.startswith("maxpos")
                            or cmd.startswith("/compounding")
                            or cmd.startswith("compounding")
                            or cmd.startswith("/target")
                            or cmd.startswith("target")
                        ):
                            send_telegram_message(
                                f"🔒 <b>PARÁMETRO BLOQUEADO (Candado Inmutable {html.escape(STRATEGY_VERSION)})</b>\n"
                                "━━━━━━━━━━━━━━\n"
                                "• <b>Riesgo Prop Firm:</b> <code>0.50% FIJO</code> sobre <code>min(Balance, Equidad)</code> (sin recorte en racha perdedora)\n"
                                "• <b>Máx. diario:</b> <code>6 trades/día</code> | <b>DLL:</b> <code>-2.00% / 3 SLs</code> | <b>Suelo estático:</b> <code>-8.0%</code>\n"
                                "<i>Estos candados protegen tu cuenta For Traders y no pueden alterarse desde Telegram.</i>",
                                chat_id=sender_chat_id,
                            )
                        elif cmd in ("/pares", "pares", "/symbols", "symbols", "/watchlist"):
                            cfg_path = Path(__file__).resolve().parent / "trader" / "config.json"
                            cfg = read_json_safe(cfg_path, {})
                            wl = cfg.get("watchlist_symbols", DEFAULT_WATCHLIST)
                            pairs_msg = (
                                f"🎯 <b>PARES NORMALIZADOS ({len(wl)}):</b>\n"
                                f"━━━━━━━━━━━━━━\n"
                                + "\n".join([f"• <code>{clean_symbol(p)}</code> (Mapeo automático de sufijo)" for p in wl])
                            )
                            send_telegram_message(pairs_msg, chat_id=sender_chat_id)
                        elif cmd in ("/calendario", "calendario", "/macro", "macro"):
                            def _run_cmd_cal(_cid: str = sender_chat_id) -> None:
                                cal_msg, cal_markup = build_calendar_message()
                                send_telegram_message(cal_msg, chat_id=_cid, reply_markup=cal_markup)
                            threading.Thread(target=_run_cmd_cal, daemon=True).start()
                        elif cmd in ("/regimen", "regimen"):
                            def _run_cmd_reg(_cid: str = sender_chat_id) -> None:
                                reg_msg, reg_markup = build_regime_message(self.engine)
                                send_telegram_message(reg_msg, chat_id=_cid, reply_markup=reg_markup)
                            threading.Thread(target=_run_cmd_reg, daemon=True).start()
                        elif cmd in ("/aprendizaje", "aprendizaje", "/diario", "diario", "/learning", "learning"):
                            l_msg, l_markup = build_learning_summary_message(self.engine)
                            send_telegram_message(l_msg, chat_id=sender_chat_id, reply_markup=l_markup)
                        elif cmd in ("/aprendizaje on", "/aprendizaje off"):
                            cfg_path = Path(__file__).resolve().parent / "trader" / "config.json"
                            en_val = cmd.endswith("on")
                            update_json_atomic(cfg_path, lambda c: c.__setitem__("enable_learning", en_val))
                            l_msg, l_markup = build_learning_summary_message(self.engine)
                            send_telegram_message(l_msg, chat_id=sender_chat_id, reply_markup=l_markup)
                        elif cmd in ("/horario", "horario", "/horario 24/5", "/horario killzones"):
                            cfg_path = Path(__file__).resolve().parent / "trader" / "config.json"
                            def _mut_sched(c: Dict[str, Any]) -> None:
                                if "24/5" in cmd:
                                    c["allow_24_5_killzones"] = True
                                elif "killzones" in cmd:
                                    c["allow_24_5_killzones"] = False
                                else:
                                    c["allow_24_5_killzones"] = not bool(c.get("allow_24_5_killzones", False))
                            cfg = update_json_atomic(cfg_path, _mut_sched)
                            lbl_h = get_schedule_label(cfg)
                            menu_msg, menu_markup = generate_main_menu_message(self.engine)
                            send_telegram_message(
                                f"🕒 <b>HORARIO ACTUALIZADO:</b> {lbl_h}\n━━━━━━━━━━━━━━\n" + menu_msg,
                                chat_id=sender_chat_id,
                                reply_markup=menu_markup,
                            )
                        elif cmd in ("/audit", "audit") or cmd.startswith("/audit ") or cmd.startswith("audit "):
                            raw_arg = cmd.split(maxsplit=1)[1].strip() if len(cmd.split(maxsplit=1)) > 1 else ""
                            t_arg = int(raw_arg.lstrip("#")) if raw_arg.lstrip("#").isdigit() else None
                            guard_k = f"audit:{sender_chat_id}:{t_arg if t_arg is not None else 'latest'}"
                            ok_guard, guard_msg = self._try_acquire_ai_guard(guard_k)
                            if not ok_guard:
                                send_telegram_message_async(f"ℹ️ {html.escape(guard_msg)}", chat_id=sender_chat_id)
                                continue
                            send_telegram_message_async(
                                f"🔬 <b>Iniciando Auditoría Cuantitativa Neon (effort=high)</b>"
                                + (f" para ticket <code>#{t_arg}</code>..." if t_arg else " para último ticket activo..."),
                                chat_id=sender_chat_id,
                            )
                            def _run_manual_audit(_t: Optional[int] = t_arg, _cid: str = sender_chat_id, _gk: str = guard_k) -> None:
                                try:
                                    send_telegram_chat_action("typing", chat_id=_cid)
                                    from neon_quant_auditor import run_manual_neon_audit
                                    run_manual_neon_audit(ticket=_t, engine=self.engine, chat_id=_cid)
                                except Exception as _a_exc:
                                    send_telegram_message(
                                        f"⚠️ <b>Error en /audit:</b> <code>{html.escape(str(_a_exc))}</code>",
                                        chat_id=_cid,
                                    )
                                finally:
                                    self._release_ai_guard(_gk)
                            threading.Thread(target=_run_manual_audit, daemon=True).start()
                        elif cmd in ("/ia", "ia", "/analizar", "analizar", "/ai", "ai"):
                            from ai_trade_advisor import build_ai_model_selector_message, build_ai_picker_message
                            picker_msg, picker_kb, single_t = build_ai_picker_message(self.engine)
                            if single_t:
                                sel_msg, sel_kb = build_ai_model_selector_message(single_t, engine=self.engine)
                                send_telegram_message(sel_msg, chat_id=sender_chat_id, reply_markup=sel_kb)
                            else:
                                send_telegram_message(picker_msg, chat_id=sender_chat_id, reply_markup=picker_kb)
                        elif cmd in ("/cerrar_chat", "cerrar_chat", "/salir_chat", "cerrar chat", "cerrar ia", "salir chat"):
                            with self._ai_conv_lock:
                                prev_t = self.active_ai_ticket
                                if prev_t is not None:
                                    self.ai_conversations.pop(prev_t, None)
                                    self.ai_ticket_models.pop(prev_t, None)
                                self.active_ai_ticket = None
                            lbl_p = f" de #{prev_t}" if prev_t else ""
                            send_telegram_message(
                                f"🔒 <b>Conversación IA{lbl_p} cerrada.</b>\n"
                                "Usa <code>/status</code> o <code>/ia</code> cuando quieras volver a consultar sobre una posición.",
                                chat_id=sender_chat_id,
                                reply_markup={"inline_keyboard": [[{"text": "📊 Ver /status", "callback_data": "cmd_status"}]]},
                            )
                        elif cmd in ("close_all", "/close_all"):
                            # Acción local prioritaria en MT5 ANTES de responder a Telegram
                            from mt5_execution_engine import get_shared_mt5_engine
                            eng = self.engine or get_shared_mt5_engine()
                            results = eng.close_all_positions()
                            closed_count = sum(1 for r in results if r.get("ok"))
                            print(f"\n[Telegram] 🚨 /close_all ejecutado en MT5 ({closed_count} posiciones cerradas).")
                            send_telegram_message_async(
                                f"🚨 <b>Cierre Total:</b> Se cerraron {closed_count} posiciones en MT5.",
                                chat_id=sender_chat_id,
                            )
                        elif (
                            cmd.startswith("/close ")
                            or cmd.startswith("/cerrar ")
                            or (
                                (cmd.startswith("close ") or cmd.startswith("cerrar "))
                                and (
                                    self.active_ai_ticket is None
                                    or (
                                        len(raw_text.split()) == 2
                                        and "?" not in raw_text
                                        and (
                                            raw_text.split()[1].strip().isdigit()
                                            or raw_text.split()[1].strip().lower() in (
                                                "all", "todas", "todo", "eurusd", "gbpusd", "usdjpy", "usdcad",
                                                "usdchf", "audusd", "nzdusd", "xauusd", "btcusd", "us100", "ustec", "nas100"
                                            )
                                        )
                                    )
                                )
                            )
                        ):
                            parts = raw_text.split()
                            if len(parts) >= 2:
                                target = parts[1].strip()
                                from mt5_execution_engine import get_shared_mt5_engine
                                eng = self.engine or get_shared_mt5_engine()
                                if target.lower() in ("all", "todas", "todo"):
                                    results = eng.close_all_positions()
                                    closed_count = sum(1 for r in results if r.get("ok"))
                                    print(f"\n[Telegram] 🚨 /close all ejecutado en MT5 ({closed_count} posiciones cerradas).")
                                    send_telegram_message_async(
                                        f"🚨 <b>Cierre Total:</b> Se cerraron {closed_count} posiciones en MT5.",
                                        chat_id=sender_chat_id,
                                    )
                                elif target.isdigit():
                                    res_close = eng.close_position(int(target))
                                    if res_close.get("ok"):
                                        send_telegram_message_async(
                                            f"✅ <b>Posición #{html.escape(target)} ({html.escape(str(res_close.get('symbol', '')))}) CERRADA con éxito.</b>",
                                            chat_id=sender_chat_id,
                                        )
                                    else:
                                        err = str(res_close.get("error", res_close.get("comment", "Error")))
                                        send_telegram_message_async(
                                            f"⚠️ Fallo al cerrar #{html.escape(target)}: {html.escape(err)}",
                                            chat_id=sender_chat_id,
                                        )
                                else:
                                    # Intentar cerrar por símbolo (ej: EURUSD, US100 o EURUSD.0)
                                    results = eng.close_all_positions(symbol=target)
                                    closed_count = sum(1 for r in results if r.get("ok"))
                                    send_telegram_message_async(
                                        f"ℹ️ Cerradas {closed_count} posiciones para {html.escape(target)}.",
                                        chat_id=sender_chat_id,
                                    )
                        elif cmd in ("help", "/help", "ayuda", "/ayuda"):
                            help_msg, help_markup = build_help_message()
                            send_telegram_message(help_msg, chat_id=sender_chat_id, reply_markup=help_markup)
                        elif raw_text and self.active_ai_ticket is not None:
                            if cmd in ("salir", "exit", "cerrar", "fin", "terminar"):
                                with self._ai_conv_lock:
                                    prev_t = self.active_ai_ticket
                                    self.ai_conversations.pop(prev_t, None)
                                    self.ai_ticket_models.pop(prev_t, None)
                                    self.active_ai_ticket = None
                                send_telegram_message(
                                    f"🔒 <b>Conversación IA de #{prev_t} cerrada.</b>",
                                    chat_id=sender_chat_id,
                                    reply_markup={"inline_keyboard": [[{"text": "📊 Ver /status", "callback_data": "cmd_status"}]]},
                                )
                            else:
                                with self._ai_conv_lock:
                                    active_t = int(self.active_ai_ticket) if self.active_ai_ticket is not None else 0
                                    active_m_key = self.ai_ticket_models.get(active_t, "deepseek")
                                    hist_snapshot = list(self.ai_conversations.get(active_t, []))
                                guard_k = f"ai_chat:{sender_chat_id}:{active_t}"
                                ok_guard, guard_msg = self._try_acquire_ai_guard(guard_k)
                                if not ok_guard:
                                    send_telegram_message_async(f"ℹ️ {html.escape(guard_msg)}", chat_id=sender_chat_id)
                                    continue
                                def _run_ai_chat_worker(
                                    _t: int = active_t,
                                    _q: str = raw_text,
                                    _hist: List[Dict[str, str]] = hist_snapshot,
                                    _mk: str = active_m_key,
                                    _cid: str = sender_chat_id,
                                    _gk: str = guard_k,
                                ) -> None:
                                    try:
                                        send_telegram_chat_action("typing", chat_id=_cid)
                                        from ai_trade_advisor import answer_position_question
                                        ans_html, ans_kb, new_hist = answer_position_question(
                                            _t,
                                            _q,
                                            _hist,
                                            engine=self.engine,
                                            model_key=_mk,
                                        )
                                        with self._ai_conv_lock:
                                            self.ai_conversations[_t] = new_hist
                                            if "ya se cerró en MT5" in ans_html or "ya no está abierta en MT5" in ans_html:
                                                self.ai_conversations.pop(_t, None)
                                                self.ai_ticket_models.pop(_t, None)
                                                if self.active_ai_ticket == _t:
                                                    self.active_ai_ticket = None
                                        send_telegram_long_html(ans_html, chat_id=_cid, reply_markup=ans_kb, timeout=15)
                                    except Exception as q_exc:
                                        send_telegram_message(
                                            f"⚠️ Error respondiendo sobre #{_t}: {html.escape(str(q_exc))}",
                                            chat_id=_cid,
                                        )
                                    finally:
                                        self._release_ai_guard(_gk)
                                threading.Thread(target=_run_ai_chat_worker, daemon=True).start()
                        elif raw_text:
                            unknown_msg = (
                                "ℹ️ Comando no reconocido. Usa <code>/menu</code>, <code>/estrategia</code>, <code>/status</code>, <code>/audit</code>, <code>/ia</code> o <code>/help</code>."
                            )
                            send_telegram_message(
                                unknown_msg,
                                chat_id=sender_chat_id,
                                reply_markup={"inline_keyboard": [[{"text": "🎛️ Abrir Menú Principal", "callback_data": "back_to_menu"}]]},
                            )


_global_listener: Optional[TelegramCommandListener] = None


def get_telegram_listener(engine: Optional[Any] = None) -> TelegramCommandListener:
    global _global_listener
    if _global_listener is None:
        _global_listener = TelegramCommandListener(engine=engine)
    elif engine is not None and _global_listener.engine is None:
        _global_listener.engine = engine
    return _global_listener
