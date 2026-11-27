"""
FASE 2: Gestor Dinámico de API Keys y Selector de Modelos IA (llm_manager.py)
Soporta Google Gemini (google-genai / google-generativeai), OpenAI, Anthropic Claude, DeepSeek y Groq.
Incluye validación inteligente de endpoint, mapeo dinámico anti-404, recarga en caliente (.env) y test de latencia.
"""

from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Type, TypeVar

import questionary
from dotenv import dotenv_values, load_dotenv, set_key
from pydantic import BaseModel
from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table

T = TypeVar("T", bound=BaseModel)

PROJECT_ROOT = Path(__file__).resolve().parent
ENV_PATH = PROJECT_ROOT / ".env"

PROVIDER_CONFIGS: Dict[str, Dict[str, Any]] = {
    "gemini": {
        "display_name": "Google Gemini",
        "env_key": "GEMINI_API_KEY",
        "default_model": "gemini-3.5-flash-lite",
        "models": [
            "gemini-3.5-flash-lite",
            "gemini-3.5-flash",
            "gemini-3.8-flash",
            "gemini-4-argon",
            "gemini-3.1-flash-lite",
            "gemini-2.5-flash-lite",
            "gemini-2.5-flash",
            "gemini-2.5-pro",
        ],
    },
    "openai": {
        "display_name": "OpenAI",
        "env_key": "OPENAI_API_KEY",
        "default_model": "gpt-4o",
        "models": [
            "gpt-4o",
            "gpt-4o-mini",
            "o3-mini",
            "gpt-4.1",
            "gpt-4.1-mini",
        ],
    },
    "anthropic": {
        "display_name": "Anthropic Claude",
        "env_key": "ANTHROPIC_API_KEY",
        "default_model": "claude-3-7-sonnet-latest",
        "models": [
            "claude-3-7-sonnet-latest",
            "claude-3-5-sonnet-latest",
            "claude-3-5-haiku-latest",
            "claude-sonnet-4-20250514",
        ],
    },
    "deepseek": {
        "display_name": "DeepSeek",
        "env_key": "DEEPSEEK_API_KEY",
        "default_model": "deepseek-reasoner",
        "models": [
            "deepseek-reasoner",
            "deepseek-chat",
        ],
    },
    "groq": {
        "display_name": "Groq",
        "env_key": "GROQ_API_KEY",
        "default_model": "llama-3.3-70b-versatile",
        "models": [
            "llama-3.3-70b-versatile",
            "llama-3.1-8b-instant",
            "deepseek-r1-distill-llama-70b",
            "qwen-qwq-32b",
        ],
    },
    "openrouter": {
        "display_name": "OpenRouter",
        "env_key": "OPENROUTER_API_KEY",
        "default_model": "deepseek/deepseek-v4.1-flash-1017",
        "models": [
            "deepseek/deepseek-v4.1-flash-1017",
            "deepseek/deepseek-v4.1",
            "google/gemini-4-neon",
            "deepseek/deepseek-v4-flash",
            "deepseek/deepseek-v3.2",
            "google/gemini-2.5-flash",
            "anthropic/claude-haiku-5.5",
            "openai/gpt-4.1-mini",
            "qwen/qwen-2.5-72b-instruct",
            "google/gemini-2.5-flash-lite",
            "google/gemini-2.5-pro",
            "openai/gpt-4o-mini",
            "anthropic/claude-3.5-haiku",
        ],
    },
}


class LLMManager:
    """Gestor centralizado y en caliente de proveedores de IA, API Keys y modelos."""

    def __init__(self, env_path: Path = ENV_PATH, auto_validate: bool = True) -> None:
        self.env_path = env_path
        load_dotenv(dotenv_path=self.env_path, override=True)

        self.provider: str = os.getenv("ACTIVE_LLM_PROVIDER", "gemini").strip().lower()
        if self.provider not in PROVIDER_CONFIGS:
            self.provider = "gemini"

        # Modelo predeterminado obligatorio según especificación: gemini-3.5-flash-lite
        self.configured_model: str = os.getenv(
            "ACTIVE_LLM_MODEL",
            PROVIDER_CONFIGS[self.provider]["default_model"],
        ).strip()
        self.resolved_model: str = self.configured_model
        self.endpoint_alias_note: Optional[str] = None
        self.available_remote_models: List[str] = []
        self.last_latency_ms: Optional[float] = None
        self.last_usage: Dict[str, Any] = {}

        self._gemini_client: Any = None
        self._openai_client: Any = None
        self._anthropic_client: Any = None
        self._groq_client: Any = None

        self._init_client()
        if auto_validate:
            self.validate_and_resolve_endpoint()

    # ------------------------------------------------------------------
    # Gestión de Credenciales y Clientes
    # ------------------------------------------------------------------

    def get_api_key(self, provider: Optional[str] = None) -> str:
        prov = (provider or self.provider).lower()
        env_key = PROVIDER_CONFIGS[prov]["env_key"]
        if self.env_path.exists():
            raw_content = self.env_path.read_text(encoding="utf-8").strip()
            if raw_content and "=" not in raw_content.splitlines()[0]:
                # Si el usuario pegó la clave directamente sin 'GEMINI_API_KEY=', normalizar formato .env
                first_token = raw_content.splitlines()[0].strip()
                self.env_path.write_text(f"GEMINI_API_KEY={first_token}\n", encoding="utf-8")
        load_dotenv(dotenv_path=self.env_path, override=True)
        val = os.getenv(env_key, "")
        if not val and self.env_path.exists():
            vals = dotenv_values(self.env_path)
            val = vals.get(env_key, "") or ""
        return val.strip().strip('"').strip("'")

    def mask_api_key(self, key: str) -> str:
        if not key:
            return "[NO CONFIGURADA]"
        if len(key) <= 10:
            return "*" * len(key)
        return f"{key[:6]}...{key[-4:]}"

    def _init_client(self) -> None:
        """Inicializa o recarga el cliente SDK en memoria para el proveedor activo."""
        api_key = self.get_api_key(self.provider)
        if not api_key:
            return

        if self.provider == "gemini":
            try:
                from google import genai
                from google.genai import types as genai_types
                self._gemini_client = genai.Client(
                    api_key=api_key,
                    http_options=genai_types.HttpOptions(timeout=90_000),
                )
            except Exception:
                self._gemini_client = None
        elif self.provider == "openai":
            try:
                from openai import OpenAI
                self._openai_client = OpenAI(api_key=api_key, timeout=90.0, max_retries=1)
            except Exception:
                self._openai_client = None
        elif self.provider == "deepseek":
            try:
                from openai import OpenAI
                self._openai_client = OpenAI(
                    api_key=api_key,
                    base_url="https://api.deepseek.com",
                    timeout=90.0,
                    max_retries=1,
                )
            except Exception:
                self._openai_client = None
        elif self.provider == "openrouter":
            try:
                from openai import OpenAI
                self._openai_client = OpenAI(
                    api_key=api_key,
                    base_url="https://openrouter.ai/api/v1",
                    timeout=90.0,
                    max_retries=1,
                )
            except Exception:
                self._openai_client = None
        elif self.provider == "anthropic":
            try:
                from anthropic import Anthropic
                self._anthropic_client = Anthropic(api_key=api_key, timeout=90.0, max_retries=1)
            except Exception:
                self._anthropic_client = None
        elif self.provider == "groq":
            try:
                from groq import Groq
                self._groq_client = Groq(api_key=api_key, timeout=90.0, max_retries=1)
            except Exception:
                self._groq_client = None

    def update_api_key(self, provider: str, new_key: str) -> None:
        """Guarda la nueva API Key de forma persistente en .env y recarga el cliente en memoria."""
        prov = provider.lower()
        env_key = PROVIDER_CONFIGS[prov]["env_key"]
        clean_key = new_key.strip().strip('"').strip("'")
        if not self.env_path.exists():
            self.env_path.write_text(f"{env_key}={clean_key}\n", encoding="utf-8")
        else:
            set_key(str(self.env_path), env_key, clean_key, quote_mode="never")
        os.environ[env_key] = clean_key
        self._init_client()
        if prov == self.provider:
            self.validate_and_resolve_endpoint()

    def set_provider_and_model(self, provider: str, model: str, persist: bool = True) -> None:
        """Cambia en caliente el proveedor y modelo activo."""
        self.provider = provider.lower()
        self.configured_model = model.strip()
        self.resolved_model = self.configured_model
        self.endpoint_alias_note = None
        os.environ["ACTIVE_LLM_PROVIDER"] = self.provider
        os.environ["ACTIVE_LLM_MODEL"] = self.configured_model

        if persist and self.env_path.exists():
            try:
                set_key(str(self.env_path), "ACTIVE_LLM_PROVIDER", self.provider, quote_mode="never")
                set_key(str(self.env_path), "ACTIVE_LLM_MODEL", self.configured_model, quote_mode="never")
            except Exception:
                pass

        self._init_client()
        self.validate_and_resolve_endpoint()

    # ------------------------------------------------------------------
    # Validación Inteligente de Endpoint y Descubrimiento de Modelos
    # ------------------------------------------------------------------

    def list_available_models(self) -> List[str]:
        """Consulta en vivo los modelos disponibles en la cuenta del proveedor activo."""
        if self.provider == "gemini":
            if self._gemini_client is None:
                self._init_client()
            if self._gemini_client is None:
                return PROVIDER_CONFIGS["gemini"]["models"]
            try:
                models_iter = self._gemini_client.models.list()
                names: List[str] = []
                for m in models_iter:
                    raw_name = getattr(m, "name", "") or ""
                    short_name = raw_name.replace("models/", "")
                    if "gemini" in short_name.lower() and "embedding" not in short_name.lower():
                        names.append(short_name)
                if names:
                    self.available_remote_models = sorted(list(dict.fromkeys(names)))
                    return self.available_remote_models
            except Exception:
                pass
        return PROVIDER_CONFIGS.get(self.provider, {}).get("models", [])

    def validate_and_resolve_endpoint(self) -> Tuple[bool, str]:
        """
        Verifica mediante la API de Gemini que el identificador del modelo responda correctamente.
        Si el endpoint de Google requiere un alias específico (ej. cuando se solicita
        'gemini-3.5-flash-lite' pero el catálogo de la cuenta expone 'gemini-2.5-flash-lite'
        o 'gemini-2.5-flash'), lo mapea dinámicamente sin detener el programa por errores 404.
        """
        if self.provider != "gemini":
            self.resolved_model = self.configured_model
            self.endpoint_alias_note = None
            return True, f"Proveedor {self.provider} configurado con {self.resolved_model}"

        api_key = self.get_api_key("gemini")
        if not api_key:
            return False, "GEMINI_API_KEY no encontrada en .env"

        if self._gemini_client is None:
            self._init_client()
        if self._gemini_client is None:
            return False, "No se pudo inicializar el cliente google-genai"

        remote_models = self.list_available_models()
        target = self.configured_model.replace("models/", "")

        if target in remote_models:
            self.resolved_model = target
            self.endpoint_alias_note = None
            return True, f"Modelo '{target}' verificado directamente en el catálogo de Gemini."

        # Prioridad de resolución inteligente para familias flash-lite / flash
        preferred_fallbacks = [
            target,
            "gemini-3.5-flash-lite",
            "gemini-3.5-flash-lite-preview",
            "gemini-3.1-flash-lite-preview",
            "gemini-2.5-flash-lite",
            "gemini-2.5-flash-lite-preview-06-17",
            "gemini-2.5-flash",
            "gemini-2.0-flash-lite",
            "gemini-2.0-flash",
            "gemini-flash-lite-latest",
            "gemini-flash-latest",
        ]

        # 1. Buscar coincidencia en el catálogo remoto devuelto por client.models.list()
        if remote_models:
            for candidate in preferred_fallbacks:
                if candidate in remote_models:
                    self.resolved_model = candidate
                    if candidate != target:
                        self.endpoint_alias_note = f"{target} -> {candidate} (Dynamic Endpoint Alias)"
                    else:
                        self.endpoint_alias_note = None
                    return True, (
                        f"Modelo '{target}' mapeado dinámicamente al endpoint activo '{candidate}' "
                        f"({len(remote_models)} modelos detectados en cuenta)."
                    )

            # Si ninguno de la lista fija coincidió, buscar cualquier flash-lite o flash en la cuenta
            flash_lite_matches = [m for m in remote_models if "flash-lite" in m.lower()]
            flash_matches = [m for m in remote_models if "flash" in m.lower()]
            chosen = (flash_lite_matches or flash_matches or remote_models)[0]
            self.resolved_model = chosen
            self.endpoint_alias_note = f"{target} -> {chosen} (Dynamic Endpoint Alias)"
            return True, f"Modelo '{target}' mapeado dinámicamente a '{chosen}'."

        # 2. Si client.models.list() no devolvió lista, probar ping directo
        self.resolved_model = "gemini-2.5-flash-lite" if target == "gemini-3.5-flash-lite" else target
        self.endpoint_alias_note = f"{target} -> {self.resolved_model}"
        return True, f"Endpoint configurado: {self.resolved_model}"

    def get_model_display_label(self) -> str:
        """Devuelve la etiqueta del modelo para mostrar en la cabecera TUI."""
        if self.endpoint_alias_note and self.resolved_model != self.configured_model:
            return f"{self.configured_model} [alias: {self.resolved_model}]"
        return self.configured_model

    # ------------------------------------------------------------------
    # Test de Latencia y Cuota (Ping en Vivo)
    # ------------------------------------------------------------------

    def ping_model(self) -> Dict[str, Any]:
        """Envía un ping JSON estructurado al modelo activo y mide la latencia en ms."""
        t0 = time.perf_counter()
        try:
            prompt = (
                'Responde ÚNICAMENTE con un objeto JSON válido con las claves: '
                '{"status": "OK", "engine": "READY", "signal": "BULLISH", "confidence": 95}'
            )
            raw_text = self._call_raw_llm(
                system_prompt="Eres un validador cuantitativo de baja latencia. Responde solo JSON.",
                user_prompt=prompt,
                temperature=0.0,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            self.last_latency_ms = elapsed_ms
            parsed = self._extract_json_dict(raw_text)
            return {
                "ok": True,
                "provider": self.provider,
                "configured_model": self.configured_model,
                "resolved_model": self.resolved_model,
                "latency_ms": round(elapsed_ms, 2),
                "response": parsed,
                "raw": raw_text[:200],
            }
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return {
                "ok": False,
                "provider": self.provider,
                "configured_model": self.configured_model,
                "resolved_model": self.resolved_model,
                "latency_ms": round(elapsed_ms, 2),
                "error": str(exc),
            }

    # ------------------------------------------------------------------
    # Llamada Unificada y Generación Estructurada (Pydantic JSON)
    # ------------------------------------------------------------------

    def _call_raw_llm(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
        response_schema: Optional[Type[BaseModel]] = None,
    ) -> str:
        """Invoca al proveedor activo con fallback automático anti-404/429 en Gemini."""
        if self.provider == "gemini":
            return self._call_gemini(system_prompt, user_prompt, temperature, response_schema)
        elif self.provider in ("openai", "deepseek", "openrouter"):
            return self._call_openai_compatible(system_prompt, user_prompt, temperature)
        elif self.provider == "anthropic":
            return self._call_anthropic(system_prompt, user_prompt, temperature)
        elif self.provider == "groq":
            return self._call_groq(system_prompt, user_prompt, temperature)
        else:
            raise ValueError(f"Proveedor no soportado: {self.provider}")

    def _call_gemini(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
        response_schema: Optional[Type[BaseModel]] = None,
    ) -> str:
        if self._gemini_client is None:
            self._init_client()
        if self._gemini_client is None:
            raise RuntimeError("Cliente Gemini no inicializado. Verifica GEMINI_API_KEY en .env")

        from google.genai import types

        candidates_to_try = [self.resolved_model]
        for fallback in [
            "gemini-2.5-flash-lite",
            "gemini-2.5-flash",
            "gemini-2.0-flash",
            "gemini-2.0-flash-lite",
        ]:
            if fallback not in candidates_to_try:
                candidates_to_try.append(fallback)

        last_err: Optional[Exception] = None
        for model_id in candidates_to_try:
            try:
                config_kwargs: Dict[str, Any] = {
                    "system_instruction": system_prompt,
                    "temperature": temperature,
                    "response_mime_type": "application/json",
                }
                if response_schema is not None:
                    config_kwargs["response_schema"] = response_schema

                t0 = time.perf_counter()
                response = self._gemini_client.models.generate_content(
                    model=model_id,
                    contents=user_prompt,
                    config=types.GenerateContentConfig(**config_kwargs),
                )
                self.last_latency_ms = (time.perf_counter() - t0) * 1000.0
                if model_id != self.resolved_model:
                    self.resolved_model = model_id
                    self.endpoint_alias_note = f"{self.configured_model} -> {model_id}"
                if response and getattr(response, "text", None):
                    return response.text
            except Exception as exc:
                last_err = exc
                err_str = str(exc).lower()
                # Si es error 404 / not found / model not supported, probar siguiente alias
                if "404" in err_str or "not_found" in err_str or "not found" in err_str or "429" in err_str:
                    continue
                # Si falló por response_schema estricto, reintentar sin response_schema pero con JSON mime_type
                try:
                    t0 = time.perf_counter()
                    response = self._gemini_client.models.generate_content(
                        model=model_id,
                        contents=user_prompt,
                        config=types.GenerateContentConfig(
                            system_instruction=system_prompt,
                            temperature=temperature,
                            response_mime_type="application/json",
                        ),
                    )
                    self.last_latency_ms = (time.perf_counter() - t0) * 1000.0
                    if response and getattr(response, "text", None):
                        return response.text
                except Exception as inner_exc:
                    last_err = inner_exc
                    continue

        raise RuntimeError(f"Error al invocar Gemini ({self.resolved_model}): {last_err}")

    def _call_openai_compatible(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
    ) -> str:
        if self._openai_client is None:
            self._init_client()
        if self._openai_client is None:
            raise RuntimeError(f"Cliente {self.provider} no inicializado. Verifica la API Key.")
        t0 = time.perf_counter()
        create_kwargs: Dict[str, Any] = {
            "model": self.resolved_model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": temperature,
            "response_format": {"type": "json_object"},
        }
        if self.provider == "openrouter":
            create_kwargs["extra_body"] = {"usage": {"include": True}}
        resp = self._openai_client.chat.completions.create(**create_kwargs)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.last_latency_ms = elapsed_ms
        self.last_usage = self._extract_openai_usage(resp, self.resolved_model, elapsed_ms)
        return resp.choices[0].message.content or "{}"

    def _call_anthropic(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
    ) -> str:
        if self._anthropic_client is None:
            self._init_client()
        if self._anthropic_client is None:
            raise RuntimeError("Cliente Anthropic no inicializado. Verifica ANTHROPIC_API_KEY.")
        t0 = time.perf_counter()
        resp = self._anthropic_client.messages.create(
            model=self.resolved_model,
            max_tokens=2048,
            temperature=temperature,
            system=system_prompt,
            messages=[{"role": "user", "content": user_prompt}],
        )
        self.last_latency_ms = (time.perf_counter() - t0) * 1000.0
        return resp.content[0].text if resp.content else "{}"

    def _call_groq(
        self,
        system_prompt: str,
        user_prompt: str,
        temperature: float = 0.1,
    ) -> str:
        if self._groq_client is None:
            self._init_client()
        if self._groq_client is None:
            raise RuntimeError("Cliente Groq no inicializado. Verifica GROQ_API_KEY.")
        t0 = time.perf_counter()
        resp = self._groq_client.chat.completions.create(
            model=self.resolved_model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=temperature,
            response_format={"type": "json_object"},
        )
        self.last_latency_ms = (time.perf_counter() - t0) * 1000.0
        return resp.choices[0].message.content or "{}"

    @staticmethod
    def _extract_json_dict(raw_text: str) -> Dict[str, Any]:
        """Extrae de forma robusta un diccionario JSON de la respuesta del LLM."""
        if not raw_text:
            return {}
        cleaned = raw_text.strip()
        if cleaned.startswith("```"):
            cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
            cleaned = re.sub(r"\s*```$", "", cleaned)
        try:
            data = json.loads(cleaned)
            if isinstance(data, dict):
                return data
        except Exception:
            pass

        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if match:
            try:
                data = json.loads(match.group(0))
                if isinstance(data, dict):
                    return data
            except Exception:
                pass
        return {}

    def generate_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        response_model: Type[T],
        fallback_factory: Optional[Any] = None,
        temperature: float = 0.15,
    ) -> T:
        """
        Genera una respuesta estructurada validada con Pydantic (JSON).
        Si el LLM omite algún campo menor o hay error de red, utiliza fallback_factory o repara el JSON.
        """
        schema_json = json.dumps(response_model.model_json_schema(), ensure_ascii=False)
        full_user_prompt = (
            f"{user_prompt}\n\n"
            f"DEBES responder EXCLUSIVAMENTE con un objeto JSON válido que cumpla este esquema:\n"
            f"{schema_json}"
        )
        try:
            raw = self._call_raw_llm(
                system_prompt=system_prompt,
                user_prompt=full_user_prompt,
                temperature=temperature,
                response_schema=response_model,
            )
            try:
                return response_model.model_validate_json(raw)
            except Exception:
                parsed_dict = self._extract_json_dict(raw)
                return response_model.model_validate(parsed_dict)
        except Exception as exc:
            if fallback_factory is not None:
                return fallback_factory(str(exc))
            raise

    # ------------------------------------------------------------------
    # Contabilidad Real de Tokens, Costo USD y Balance OpenRouter
    # ------------------------------------------------------------------

    def _fetch_openrouter_generation_cost(self, generation_id: str, timeout: float = 4.0) -> Dict[str, Any]:
        """Consulta el endpoint oficial de OpenRouter /generation como respaldo si usage.cost no vino embebido."""
        if not generation_id:
            return {}
        api_key = self.get_api_key("openrouter")
        if not api_key:
            return {}
        try:
            import requests
            resp = requests.get(
                "https://openrouter.ai/api/v1/generation",
                params={"id": generation_id},
                headers={"Authorization": f"Bearer {api_key}"},
                timeout=timeout,
            )
            if resp.status_code == 200:
                data = (resp.json() or {}).get("data") or {}
                if isinstance(data, dict):
                    return data
        except Exception:
            pass
        return {}

    def get_openrouter_balance(self, timeout: float = 5.0) -> Dict[str, Any]:
        """
        Consulta en vivo el balance disponible de la cuenta OpenRouter (`GET /api/v1/credits`).
        Retorna `{"ok": True, "total_credits": float, "total_usage": float, "balance_usd": float}`.
        """
        api_key = self.get_api_key("openrouter")
        if not api_key:
            return {"ok": False, "error": "OPENROUTER_API_KEY no configurada"}
        try:
            import requests
            resp = requests.get(
                "https://openrouter.ai/api/v1/credits",
                headers={"Authorization": f"Bearer {api_key}"},
                timeout=timeout,
            )
            if resp.status_code == 200:
                data = (resp.json() or {}).get("data") or {}
                total_credits = float(data.get("total_credits") or 0.0)
                total_usage = float(data.get("total_usage") or 0.0)
                balance_usd = max(0.0, total_credits - total_usage)
                return {
                    "ok": True,
                    "total_credits": round(total_credits, 6),
                    "total_usage": round(total_usage, 6),
                    "balance_usd": round(balance_usd, 4),
                }
            return {"ok": False, "error": f"HTTP {resp.status_code}"}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def _extract_openai_usage(
        self,
        resp: Any,
        model_id: str,
        latency_ms: float,
    ) -> Dict[str, Any]:
        """Extrae tokens reales (prompt, completion, reasoning, cached) y costo USD exacto de la respuesta."""
        usage = getattr(resp, "usage", None)
        gen_id = str(getattr(resp, "id", "") or "")
        prompt_t = 0
        comp_t = 0
        total_t = 0
        reasoning_t = 0
        cached_t = 0
        cost_usd: Optional[float] = None
        cost_source = "unavailable"

        if usage is not None:
            prompt_t = int(getattr(usage, "prompt_tokens", 0) or 0)
            comp_t = int(getattr(usage, "completion_tokens", 0) or 0)
            total_t = int(getattr(usage, "total_tokens", 0) or (prompt_t + comp_t))

            # Extraer cost directo de OpenRouter (atributo o model_extra)
            raw_cost = getattr(usage, "cost", None)
            if raw_cost is None:
                extra = getattr(usage, "model_extra", None) or {}
                if isinstance(extra, dict):
                    raw_cost = extra.get("cost")
            if raw_cost is not None:
                try:
                    cost_usd = float(raw_cost)
                    cost_source = "openrouter_usage"
                except Exception:
                    cost_usd = None

            # Reasoning tokens (si el modelo generó tokens internos de razonamiento)
            comp_det = getattr(usage, "completion_tokens_details", None)
            if comp_det is not None:
                reasoning_t = int(getattr(comp_det, "reasoning_tokens", 0) or 0)
            elif isinstance(getattr(usage, "model_extra", None), dict):
                cd_extra = usage.model_extra.get("completion_tokens_details") or {}
                if isinstance(cd_extra, dict):
                    reasoning_t = int(cd_extra.get("reasoning_tokens", 0) or 0)

            # Cached tokens
            prompt_det = getattr(usage, "prompt_tokens_details", None)
            if prompt_det is not None:
                cached_t = int(getattr(prompt_det, "cached_tokens", 0) or 0)
            elif isinstance(getattr(usage, "model_extra", None), dict):
                pd_extra = usage.model_extra.get("prompt_tokens_details") or {}
                if isinstance(pd_extra, dict):
                    cached_t = int(pd_extra.get("cached_tokens", 0) or 0)

        # Fallback oficial OpenRouter /generation si el costo no vino embebido en resp.usage
        if self.provider == "openrouter" and cost_usd is None and gen_id:
            gen_data = self._fetch_openrouter_generation_cost(gen_id)
            if gen_data:
                if gen_data.get("total_cost") is not None:
                    try:
                        cost_usd = float(gen_data["total_cost"])
                        cost_source = "openrouter_generation"
                    except Exception:
                        pass
                if total_t <= 0:
                    prompt_t = int(gen_data.get("native_tokens_prompt") or gen_data.get("tokens_prompt") or prompt_t)
                    comp_t = int(gen_data.get("native_tokens_completion") or gen_data.get("tokens_completion") or comp_t)
                    total_t = prompt_t + comp_t
                if reasoning_t <= 0 and gen_data.get("native_tokens_reasoning"):
                    reasoning_t = int(gen_data.get("native_tokens_reasoning") or 0)
                if cached_t <= 0 and gen_data.get("native_tokens_cached"):
                    cached_t = int(gen_data.get("native_tokens_cached") or 0)

        return {
            "provider": self.provider,
            "model": model_id,
            "generation_id": gen_id,
            "prompt_tokens": prompt_t,
            "completion_tokens": comp_t,
            "reasoning_tokens": reasoning_t,
            "cached_tokens": cached_t,
            "total_tokens": total_t if total_t > 0 else (prompt_t + comp_t),
            "cost_usd": cost_usd,
            "cost_source": cost_source,
            "latency_ms": round(float(latency_ms), 1),
        }

    def generate_chat_text_with_usage(
        self,
        system_prompt: str,
        messages: List[Dict[str, str]],
        temperature: float = 0.2,
        max_tokens: int = 900,
        model_override: Optional[str] = None,
        reasoning_effort: Optional[str] = None,
        response_format: Optional[Dict[str, Any]] = None,
    ) -> Tuple[str, Optional[str], Dict[str, Any]]:
        """
        Genera texto conversacional multi-turno (sin forzar json_object) y devuelve telemetría real
        de tokens, latencia y costo exacto de la llamada de forma segura para hilos concurrentes.
        Retorna `(texto, error_str_opcional, usage_dict)`.
        """
        empty_usage: Dict[str, Any] = {
            "provider": self.provider,
            "model": str(model_override).strip() if model_override else self.resolved_model,
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "reasoning_tokens": 0,
            "cached_tokens": 0,
            "total_tokens": 0,
            "cost_usd": None,
            "cost_source": "unavailable",
            "latency_ms": 0.0,
        }
        if not self.get_api_key(self.provider):
            return "", f"No hay API Key configurada para {self.provider}", empty_usage

        target_model = str(model_override).strip() if model_override else self.resolved_model

        if self.provider in ("openrouter", "openai", "deepseek"):
            if self._openai_client is None:
                self._init_client()
            if self._openai_client is None:
                return "", f"Cliente {self.provider} no inicializado", empty_usage

            chat_msgs = [{"role": "system", "content": system_prompt}]
            for m in messages:
                role = str(m.get("role", "user")).strip().lower()
                if role not in ("user", "assistant"):
                    role = "user"
                content = str(m.get("content", "")).strip()
                if content:
                    chat_msgs.append({"role": role, "content": content})

            _expect_json = isinstance(response_format, dict) and str(response_format.get("type", "")).lower() in ("json_object", "json_schema")

            def _invoke_single_model(m_id: str) -> Tuple[str, Optional[str], Dict[str, Any]]:
                try:
                    t0 = time.perf_counter()
                    create_kwargs: Dict[str, Any] = {
                        "model": m_id,
                        "messages": chat_msgs,
                        "temperature": temperature,
                        "max_tokens": max_tokens,
                    }
                    if response_format is not None:
                        create_kwargs["response_format"] = response_format
                    if self.provider == "openrouter":
                        tl = m_id.lower()
                        extra_body: Dict[str, Any] = {"usage": {"include": True}}
                        eff_clean = str(reasoning_effort or "").strip().lower()
                        if eff_clean in ("low", "medium", "high"):
                            extra_body["reasoning"] = {"effort": eff_clean}
                        elif "claude-haiku-5.5" in tl:
                            extra_body["reasoning"] = {"enabled": False}
                        elif "deepseek-v3.2" in tl:
                            extra_body["reasoning"] = {"enabled": False}
                            extra_body["provider"] = {"ignore": ["GMICloud"], "sort": "latency", "allow_fallbacks": True}
                        elif "deepseek-v4" in tl or "deepseek-r1" in tl:
                            extra_body["reasoning"] = {"enabled": True, "max_tokens": 2500}
                            create_kwargs["max_tokens"] = max(int(max_tokens), 5500)
                        elif "gemini-4-neon" in tl or "gemini-4-hydrogen" in tl or "gemini-4-argon" in tl:
                            extra_body["reasoning"] = {"effort": "medium"}
                            create_kwargs["max_tokens"] = max(int(max_tokens), 8000)
                        create_kwargs["extra_body"] = extra_body
                    resp = self._openai_client.chat.completions.create(**create_kwargs)
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    self.last_latency_ms = elapsed_ms
                    usage_info = self._extract_openai_usage(resp, m_id, elapsed_ms)
                    self.last_usage = usage_info
                    txt = (resp.choices[0].message.content or "").strip()
                    fin = getattr(resp.choices[0], "finish_reason", None)
                    usage_info["finish_reason"] = str(fin or "")
                    _truncated_json = bool(
                        _expect_json
                        and str(fin or "").lower() == "length"
                        and (not txt or not txt.rstrip().endswith("}"))
                    )
                    if self.provider == "openrouter" and str(fin or "").lower() == "length" and ((not txt) or _truncated_json):
                        retry_kwargs = dict(create_kwargs)
                        retry_extra = dict(retry_kwargs.get("extra_body") or {})
                        tl_r = m_id.lower()
                        if "gemini-4-" in tl_r:
                            retry_extra["reasoning"] = {"effort": "low"}
                            retry_kwargs["max_tokens"] = max(int(max_tokens) + 6000, 16000)
                        else:
                            retry_extra["reasoning"] = {"enabled": False}
                            retry_kwargs["max_tokens"] = max(int(max_tokens), 4000)
                        retry_kwargs["extra_body"] = retry_extra
                        t_r = time.perf_counter()
                        resp_r = self._openai_client.chat.completions.create(**retry_kwargs)
                        elapsed_ms += (time.perf_counter() - t_r) * 1000.0
                        self.last_latency_ms = elapsed_ms
                        usage_info = self._extract_openai_usage(resp_r, m_id, elapsed_ms)
                        fin = getattr(resp_r.choices[0], "finish_reason", None)
                        usage_info["finish_reason"] = str(fin or "")
                        self.last_usage = usage_info
                        txt = (resp_r.choices[0].message.content or "").strip()
                    if not txt:
                        return "", f"Respuesta vacía del modelo (finish_reason={fin})", usage_info
                    if _expect_json and not self._extract_json_dict(txt):
                        return "", f"JSON inválido/incompleto emitido por {m_id}", usage_info
                    return txt, None, usage_info
                except Exception as exc:
                    return "", str(exc), {**empty_usage, "model": m_id}

            txt1, err1, u1 = _invoke_single_model(target_model)
            if not err1 and txt1:
                return txt1, None, u1

            # Cascada determinista OpenRouter: deepseek/deepseek-v4.1-flash-1017 -> deepseek/deepseek-v4.1
            if self.provider == "openrouter" and target_model == "deepseek/deepseek-v4.1-flash-1017":
                fallback_model = "deepseek/deepseek-v4.1"
                txt2, err2, u2 = _invoke_single_model(fallback_model)
                if not err2 and txt2:
                    u2["cascade_fallback_from"] = target_model
                    u2["cascade_primary_error"] = str(err1 or "")[:160]
                    return txt2, None, u2
                return "", f"Cascada fallida ({target_model}: {err1} | {fallback_model}: {err2})", u2

            return "", str(err1 or "Error desconocido"), u1

        if self.provider == "groq":
            if self._groq_client is None:
                self._init_client()
            if self._groq_client is None:
                return "", "Cliente Groq no inicializado", empty_usage
            try:
                t0 = time.perf_counter()
                chat_msgs = [{"role": "system", "content": system_prompt}] + [
                    {"role": m.get("role", "user"), "content": m.get("content", "")}
                    for m in messages
                    if m.get("content")
                ]
                resp = self._groq_client.chat.completions.create(
                    model=self.resolved_model,
                    messages=chat_msgs,
                    temperature=temperature,
                    max_tokens=max_tokens,
                )
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                self.last_latency_ms = elapsed_ms
                usage_info = self._extract_openai_usage(resp, self.resolved_model, elapsed_ms)
                self.last_usage = usage_info
                txt = (resp.choices[0].message.content or "").strip()
                return txt, (None if txt else "Respuesta vacía del modelo"), usage_info
            except Exception as exc:
                return "", str(exc), empty_usage

        if self.provider == "anthropic":
            if self._anthropic_client is None:
                self._init_client()
            if self._anthropic_client is None:
                return "", "Cliente Anthropic no inicializado", empty_usage
            try:
                t0 = time.perf_counter()
                chat_msgs = [
                    {"role": ("assistant" if m.get("role") == "assistant" else "user"), "content": str(m.get("content", ""))}
                    for m in messages
                    if m.get("content")
                ]
                resp = self._anthropic_client.messages.create(
                    model=self.resolved_model,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    system=system_prompt,
                    messages=chat_msgs,
                )
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                self.last_latency_ms = elapsed_ms
                u_ant = getattr(resp, "usage", None)
                in_t = int(getattr(u_ant, "input_tokens", 0) or 0) if u_ant else 0
                out_t = int(getattr(u_ant, "output_tokens", 0) or 0) if u_ant else 0
                usage_info = {
                    **empty_usage,
                    "model": self.resolved_model,
                    "prompt_tokens": in_t,
                    "completion_tokens": out_t,
                    "total_tokens": in_t + out_t,
                    "latency_ms": round(elapsed_ms, 1),
                }
                self.last_usage = usage_info
                parts = [getattr(b, "text", "") for b in getattr(resp, "content", [])]
                txt = "".join(parts).strip()
                return txt, (None if txt else "Respuesta vacía del modelo"), usage_info
            except Exception as exc:
                return "", str(exc), empty_usage

        if self.provider == "gemini":
            if self._gemini_client is None:
                self._init_client()
            if self._gemini_client is None:
                return "", "Cliente Gemini no inicializado", empty_usage
            try:
                t0 = time.perf_counter()
                from google.genai import types as gtypes
                convo = "\n".join(
                    f"{'Usuario' if m.get('role') != 'assistant' else 'Asistente'}: {m.get('content', '')}"
                    for m in messages
                    if m.get("content")
                )
                resp = self._gemini_client.models.generate_content(
                    model=self.resolved_model,
                    contents=convo,
                    config=gtypes.GenerateContentConfig(
                        system_instruction=system_prompt,
                        temperature=temperature,
                        max_output_tokens=max_tokens,
                    ),
                )
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                self.last_latency_ms = elapsed_ms
                u_gem = getattr(resp, "usage_metadata", None)
                in_t = int(getattr(u_gem, "prompt_token_count", 0) or 0) if u_gem else 0
                out_t = int(getattr(u_gem, "candidates_token_count", 0) or 0) if u_gem else 0
                tot_t = int(getattr(u_gem, "total_token_count", 0) or (in_t + out_t)) if u_gem else (in_t + out_t)
                usage_info = {
                    **empty_usage,
                    "model": self.resolved_model,
                    "prompt_tokens": in_t,
                    "completion_tokens": out_t,
                    "total_tokens": tot_t,
                    "latency_ms": round(elapsed_ms, 1),
                }
                self.last_usage = usage_info
                txt = (getattr(resp, "text", "") or "").strip()
                return txt, (None if txt else "Respuesta vacía del modelo"), usage_info
            except Exception as exc:
                return "", str(exc), empty_usage

        return "", f"Proveedor no soportado: {self.provider}", empty_usage

    def generate_chat_text(
        self,
        system_prompt: str,
        messages: List[Dict[str, str]],
        temperature: float = 0.2,
        max_tokens: int = 900,
        model_override: Optional[str] = None,
    ) -> Tuple[str, Optional[str]]:
        """
        Genera texto conversacional multi-turno (sin forzar json_object).
        Permite especificar `model_override` por llamada sin mutar el modelo global.
        Retorna `(texto, error_str_opcional)`.
        """
        txt, err, _usage = self.generate_chat_text_with_usage(
            system_prompt=system_prompt,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
            model_override=model_override,
        )
        return txt, err

    # ------------------------------------------------------------------
    # Menú Interactivo en Caliente (TUI)
    # ------------------------------------------------------------------

    def interactive_config_menu(self, console: Optional[Console] = None) -> None:
        """
        Menú interactivo en caliente para:
        a) Actualizar o cambiar la API Key (guarda en .env y recarga en memoria)
        b) Cambiar el Proveedor de IA (Google Gemini, OpenAI, Anthropic Claude, DeepSeek, Groq)
        c) Cambiar el Modelo Activo según la API introducida (lista + entrada manual)
        d) Test de Latencia y Cuota (ping en ms)
        """
        if console is None:
            console = Console()

        while True:
            console.print()
            info_table = Table(
                title="[bold #22d3ee]⚙️  GESTOR DINÁMICO DE IA Y ENDPOINTS EN CALIENTE[/]",
                box=box.ROUNDED,
                border_style="#22d3ee",
                expand=False,
            )
            info_table.add_column("Parámetro", style="bold #d9e6e0")
            info_table.add_column("Valor Actual", style="#2bd97c")

            prov_info = PROVIDER_CONFIGS.get(self.provider, {})
            api_key_masked = self.mask_api_key(self.get_api_key(self.provider))
            info_table.add_row("Proveedor Activo", f"{prov_info.get('display_name', self.provider)} ({self.provider.upper()})")
            info_table.add_row("Variable .env", f"{prov_info.get('env_key', 'N/A')} = {api_key_masked}")
            info_table.add_row("Modelo Configurado", self.configured_model)
            info_table.add_row("Endpoint Resuelto", self.resolved_model)
            if self.endpoint_alias_note:
                info_table.add_row("Mapeo Inteligente", f"[yellow]{self.endpoint_alias_note}[/]")
            if self.last_latency_ms is not None:
                info_table.add_row("Última Latencia", f"{self.last_latency_ms:.1f} ms")

            console.print(info_table)

            choice = questionary.select(
                "Selecciona una acción de configuración de IA:",
                choices=[
                    "a) 🔑 Actualizar o cambiar la API Key (Guardar en .env y recargar en caliente)",
                    "b) 🌐 Cambiar el Proveedor de IA (Gemini, OpenAI, Anthropic, DeepSeek, Groq)",
                    "c) 🧠 Cambiar el Modelo Activo (Catálogo de cuenta / Nombre personalizado)",
                    "d) ⚡ Test de Latencia y Cuota (Ping en vivo en milisegundos)",
                    "e) 📋 Listar modelos remotos disponibles en la cuenta (client.models.list)",
                    "f) 🔙 Volver al Menú Principal",
                ],
            ).ask()

            if not choice or choice.startswith("f)"):
                break

            if choice.startswith("a)"):
                env_key_name = PROVIDER_CONFIGS[self.provider]["env_key"]
                new_key = questionary.password(
                    f"Introduce la nueva clave para {env_key_name} (deja vacío para cancelar):"
                ).ask()
                if new_key and new_key.strip():
                    self.update_api_key(self.provider, new_key.strip())
                    console.print(
                        Panel(
                            f"[bold #2bd97c]✓ Clave {env_key_name} guardada en {self.env_path} y cliente recargado en memoria.[/]\n"
                            f"Endpoint activo: [cyan]{self.resolved_model}[/]",
                            border_style="#2bd97c",
                        )
                    )
                else:
                    console.print("[yellow]Operación cancelada; se mantiene la clave actual.[/]")

            elif choice.startswith("b)"):
                prov_choices = [
                    questionary.Choice(
                        title=f"{cfg['display_name']} ({key.upper()}) - Default: {cfg['default_model']}",
                        value=key,
                    )
                    for key, cfg in PROVIDER_CONFIGS.items()
                ]
                selected_prov = questionary.select(
                    "Selecciona el Proveedor de IA:",
                    choices=prov_choices,
                ).ask()
                if selected_prov:
                    default_mod = PROVIDER_CONFIGS[selected_prov]["default_model"]
                    self.set_provider_and_model(selected_prov, default_mod)
                    if not self.get_api_key(selected_prov):
                        console.print(
                            f"[yellow]⚠️  No se detectó {PROVIDER_CONFIGS[selected_prov]['env_key']} en .env.[/]"
                        )
                        ask_key = questionary.password(
                            f"Introduce tu {PROVIDER_CONFIGS[selected_prov]['env_key']} ahora (opcional):"
                        ).ask()
                        if ask_key and ask_key.strip():
                            self.update_api_key(selected_prov, ask_key.strip())
                    console.print(
                        f"[bold #2bd97c]✓ Proveedor actualizado a {PROVIDER_CONFIGS[selected_prov]['display_name']} "
                        f"con modelo {self.configured_model} (Endpoint: {self.resolved_model}).[/]"
                    )

            elif choice.startswith("c)"):
                base_models = list(PROVIDER_CONFIGS[self.provider]["models"])
                if self.provider == "gemini":
                    remote = self.list_available_models()
                    for rm in remote[:15]:
                        if rm not in base_models:
                            base_models.append(rm)
                base_models.append("✏️  Escribir el nombre exacto de otro modelo...")

                selected_mod = questionary.select(
                    f"Selecciona el modelo activo para {PROVIDER_CONFIGS[self.provider]['display_name']}:",
                    choices=base_models,
                ).ask()
                if selected_mod:
                    if selected_mod.startswith("✏️"):
                        custom_mod = questionary.text(
                            "Escribe el identificador exacto del modelo (ej. gemini-3.5-flash-lite, gpt-4o):"
                        ).ask()
                        if custom_mod and custom_mod.strip():
                            self.set_provider_and_model(self.provider, custom_mod.strip())
                    else:
                        self.set_provider_and_model(self.provider, selected_mod)
                    console.print(
                        f"[bold #2bd97c]✓ Modelo activo actualizado a:[/] [cyan]{self.configured_model}[/] "
                        f"(Endpoint resuelto: [bold]{self.resolved_model}[/])"
                    )

            elif choice.startswith("d)"):
                with console.status(
                    f"[cyan]Enviando ping a {self.provider.upper()} ({self.resolved_model})...[/]",
                    spinner="dots",
                ):
                    res = self.ping_model()
                if res["ok"]:
                    console.print(
                        Panel(
                            f"[bold #2bd97c]✓ PING EXITOSO[/]\n"
                            f"• Proveedor: [bold]{res['provider'].upper()}[/]\n"
                            f"• Modelo Configurado: [cyan]{res['configured_model']}[/]\n"
                            f"• Endpoint Utilizado: [cyan]{res['resolved_model']}[/]\n"
                            f"• Tiempo de Respuesta (Latencia): [bold yellow]{res['latency_ms']:.2f} ms[/]\n"
                            f"• Respuesta JSON: [dim]{json.dumps(res['response'], ensure_ascii=False)}[/]",
                            title="[bold #2bd97c]Test de Latencia y Cuota[/]",
                            border_style="#2bd97c",
                        )
                    )
                else:
                    console.print(
                        Panel(
                            f"[bold #f87171]✗ ERROR EN PING[/]\n"
                            f"• Modelo: {res['configured_model']} ({res['resolved_model']})\n"
                            f"• Latencia hasta fallo: {res['latency_ms']:.2f} ms\n"
                            f"• Detalle: {res.get('error')}",
                            title="[bold #f87171]Fallo de Conexión IA[/]",
                            border_style="#f87171",
                        )
                    )

            elif choice.startswith("e)"):
                with console.status("[cyan]Consultando catálogo de modelos en vivo...[/]", spinner="dots"):
                    models = self.list_available_models()
                console.print(
                    Panel(
                        ", ".join(models) if models else "No se pudieron listar modelos remotos.",
                        title=f"[bold #22d3ee]Modelos Disponibles ({len(models)})[/]",
                        border_style="#22d3ee",
                    )
                )


# Instancia global compartida para acceso rápido
_global_llm_manager: Optional[LLMManager] = None


def get_llm_manager() -> LLMManager:
    global _global_llm_manager
    if _global_llm_manager is None:
        _global_llm_manager = LLMManager()
    return _global_llm_manager
