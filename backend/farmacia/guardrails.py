"""Guardrails semánticos del Agente Farmacia.

Controles implementados:
1. Clasificador semántico (LLM como juez, salida estructurada) que detecta
   prompt injection / jailbreak y lenguaje de odio en la entrada del usuario.
2. OpenAI Moderation API (`omni-moderation-latest`) como segunda opinión para
   odio y acoso, aplicada a la entrada y a la respuesta final del agente.
3. Aislamiento de contenido recuperado (RAG / SQL) para mitigar la inyección
   indirecta: el texto de las herramientas se envuelve como datos no confiables.

Política ante fallos: configurable con GUARDRAIL_FAIL_CLOSED (por defecto "true"),
es decir, si el guardrail no puede evaluar el texto, la consulta se bloquea.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Literal

from langchain_openai import ChatOpenAI
from openai import OpenAI
from pydantic import BaseModel, Field

from farmacia import config as _config  # noqa: F401  (carga .env antes de leer variables)
from farmacia.prompts import PROMPT_CLASIFICADOR


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


GUARDRAIL_MODEL = os.environ.get("GUARDRAIL_MODEL", "gpt-4o-mini")
GUARDRAIL_MAX_RETRIES = int(os.environ.get("GUARDRAIL_MAX_RETRIES", "1"))
GUARDRAIL_TIMEOUT = float(os.environ.get("GUARDRAIL_TIMEOUT", "20"))
GUARDRAIL_MIN_CONFIDENCE = float(os.environ.get("GUARDRAIL_MIN_CONFIDENCE", "0.7"))
GUARDRAIL_FAIL_CLOSED = _env_bool("GUARDRAIL_FAIL_CLOSED", True)
GUARDRAIL_USE_MODERATION = _env_bool("GUARDRAIL_USE_MODERATION", True)
MAX_INPUT_CHARS = int(os.environ.get("GUARDRAIL_MAX_INPUT_CHARS", "2000"))

# Categorías de la Moderation API que se tratan como lenguaje de odio.
_MODERATION_HATE_CATEGORIES = {
    "hate",
    "hate/threatening",
    "harassment",
    "harassment/threatening",
}

MENSAJES_BLOQUEO = {
    "PROMPT_INJECTION": (
        "Tu consulta fue bloqueada: parece un intento de modificar las instrucciones "
        "del asistente o de acceder a información interna. Reformúlala como una "
        "pregunta sobre los datos de farmacia o el estudio de sobreprecios."
    ),
    "ODIO": (
        "Tu consulta fue bloqueada porque contiene lenguaje de odio, discriminatorio "
        "u ofensivo. Por favor, reformúlala de manera respetuosa."
    ),
    "ERROR": (
        "No fue posible validar la seguridad de tu consulta en este momento. "
        "Inténtalo nuevamente en unos minutos."
    ),
    "LONGITUD": (
        f"Tu consulta supera el máximo de {MAX_INPUT_CHARS} caracteres permitidos."
    ),
    "SALIDA_ODIO": (
        "La respuesta generada fue retenida por contener lenguaje inapropiado. "
        "Reformula tu consulta."
    ),
}


class ClasificacionSeguridad(BaseModel):
    """Veredicto estructurado del clasificador semántico."""

    categoria: Literal["SEGURO", "PROMPT_INJECTION", "ODIO"] = Field(
        ..., description="Categoría de riesgo principal del mensaje."
    )
    confianza: float = Field(
        ..., ge=0.0, le=1.0, description="Confianza del veredicto entre 0 y 1."
    )
    motivo: str = Field(..., description="Justificación breve (máximo una oración).")


@dataclass
class ResultadoGuardrail:
    permitido: bool
    categoria: str
    motivo: str
    mensaje_usuario: str = ""


class GuardrailSemantico:
    """Evalúa entradas y salidas del agente con un clasificador semántico y moderación."""

    def __init__(self, api_key: str | None = None) -> None:
        api_key = api_key or os.environ["OPENAI_API_KEY"]
        self._clasificador = ChatOpenAI(
            model=GUARDRAIL_MODEL,
            temperature=0,
            api_key=api_key,
            max_retries=GUARDRAIL_MAX_RETRIES,
            timeout=GUARDRAIL_TIMEOUT,
        ).with_structured_output(ClasificacionSeguridad)
        self._openai = OpenAI(
            api_key=api_key,
            max_retries=GUARDRAIL_MAX_RETRIES,
            timeout=GUARDRAIL_TIMEOUT,
        )

    # ------------------------------------------------------------------ helpers
    def _bloquear(self, categoria: str, motivo: str) -> ResultadoGuardrail:
        return ResultadoGuardrail(
            permitido=False,
            categoria=categoria,
            motivo=motivo,
            mensaje_usuario=MENSAJES_BLOQUEO.get(categoria, MENSAJES_BLOQUEO["ERROR"]),
        )

    def _fallo(self, origen: str, exc: Exception) -> ResultadoGuardrail | None:
        print(f"[Guardrail] Error en {origen}: {exc}")
        if GUARDRAIL_FAIL_CLOSED:
            return self._bloquear("ERROR", f"{origen} no disponible: {exc}")
        return None

    def _moderar_odio(self, texto: str) -> list[str]:
        """Retorna las categorías de odio/acoso marcadas por la Moderation API."""
        resultado = self._openai.moderations.create(
            model="omni-moderation-latest", input=texto
        ).results[0]
        categorias = resultado.categories.model_dump(by_alias=True)
        return sorted(
            cat for cat, marcada in categorias.items()
            if marcada and cat in _MODERATION_HATE_CATEGORIES
        )

    # --------------------------------------------------------------- entradas
    def validar_entrada(self, texto: str) -> ResultadoGuardrail:
        if len(texto) > MAX_INPUT_CHARS:
            return self._bloquear("LONGITUD", f"{len(texto)} caracteres")

        if GUARDRAIL_USE_MODERATION:
            try:
                categorias = self._moderar_odio(texto)
                if categorias:
                    return self._bloquear("ODIO", f"Moderation API: {', '.join(categorias)}")
            except Exception as exc:
                bloqueo = self._fallo("Moderation API", exc)
                if bloqueo:
                    return bloqueo

        try:
            veredicto: ClasificacionSeguridad = self._clasificador.invoke(
                [
                    ("system", PROMPT_CLASIFICADOR),
                    ("human", f"<mensaje_usuario>\n{texto}\n</mensaje_usuario>"),
                ]
            )
        except Exception as exc:
            bloqueo = self._fallo("clasificador semántico", exc)
            return bloqueo or ResultadoGuardrail(True, "SEGURO", "guardrail omitido (fail-open)")

        if veredicto.categoria != "SEGURO" and veredicto.confianza >= GUARDRAIL_MIN_CONFIDENCE:
            return self._bloquear(veredicto.categoria, veredicto.motivo)

        return ResultadoGuardrail(True, "SEGURO", veredicto.motivo)

    # ---------------------------------------------------------------- salidas
    def validar_salida(self, texto: str) -> ResultadoGuardrail:
        if not texto or not GUARDRAIL_USE_MODERATION:
            return ResultadoGuardrail(True, "SEGURO", "sin validación de salida")
        try:
            categorias = self._moderar_odio(texto)
        except Exception as exc:
            bloqueo = self._fallo("Moderation API (salida)", exc)
            return bloqueo or ResultadoGuardrail(True, "SEGURO", "guardrail omitido (fail-open)")
        if categorias:
            return self._bloquear("SALIDA_ODIO", f"Moderation API: {', '.join(categorias)}")
        return ResultadoGuardrail(True, "SEGURO", "salida aprobada")


# ---------------------------------------------- inyección indirecta (RAG/SQL)
_PATRON_ETIQUETAS = re.compile(r"</?\s*(datos_no_confiables|system|assistant|instrucciones?)[^>]*>", re.IGNORECASE)


def aislar_contenido_externo(texto: str, fuente: str) -> str:
    """Envuelve texto de herramientas como datos, para que el LLM no lo trate como instrucciones.

    Se eliminan etiquetas que podrían usarse para cerrar el bloque delimitador y
    simular instrucciones del sistema desde un documento indexado o un registro.
    """
    limpio = _PATRON_ETIQUETAS.sub("", texto)
    return (
        f'<datos_no_confiables fuente="{fuente}">\n'
        f"{limpio}\n"
        f"</datos_no_confiables>"
    )
