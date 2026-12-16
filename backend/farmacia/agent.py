"""Agente LangChain (create_agent) con memoria InMemorySaver y orquestación de guardrails.

`ServicioAgente.procesar` es un generador asíncrono de eventos que la API expone como SSE:
    estado -> (bloqueado | herramienta / resultado_herramienta ...) -> respuesta -> fin
La respuesta final solo se emite DESPUÉS del guardrail de salida, por eso no se transmite
token a token: así ningún texto no validado llega al usuario.
"""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any

from langchain.agents import create_agent
from langchain.agents.middleware import (
    AgentMiddleware,
    ModelCallLimitMiddleware,
    ModelRequest,
    ModelResponse,
    ModelRetryMiddleware,
    ToolCallLimitMiddleware,
)
from langchain_core.messages import AIMessage, ToolMessage
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver

from farmacia.config import settings
from farmacia.guardrails import GuardrailSemantico
from farmacia.prompts import system_prompt
from farmacia.tools import HERRAMIENTAS_POR_FUENTE, ContextoConsulta

Evento = tuple[str, dict[str, Any]]


class FiltroFuentesMiddleware(AgentMiddleware):
    """Expone al modelo solo las herramientas de las fuentes habilitadas en la UI."""

    @staticmethod
    def _filtrar(request: ModelRequest) -> ModelRequest:
        ctx = request.runtime.context if request.runtime else None
        if not isinstance(ctx, ContextoConsulta):
            return request
        permitidas = {HERRAMIENTAS_POR_FUENTE[f].name for f in ctx.fuentes if f in HERRAMIENTAS_POR_FUENTE}
        tools = [t for t in request.tools if getattr(t, "name", None) in permitidas]
        return request.override(tools=tools)

    def wrap_model_call(self, request: ModelRequest, handler: Callable[[ModelRequest], ModelResponse]):
        return handler(self._filtrar(request))

    async def awrap_model_call(
        self, request: ModelRequest, handler: Callable[[ModelRequest], Awaitable[ModelResponse]]
    ):
        return await handler(self._filtrar(request))


def _mensaje_fallo_llm(exc: Exception) -> str:
    print(f"[LLM] Falló tras {settings.llm_max_retries} reintentos: {type(exc).__name__}: {exc}")
    return (
        "El servicio del modelo de lenguaje no respondió tras varios intentos. "
        "Por favor, inténtalo nuevamente en unos minutos."
    )


def construir_agente(checkpointer: InMemorySaver, modelo=None):
    # max_retries=0 desactiva los reintentos del SDK de OpenAI: el único punto de control
    # de reintentos es ModelRetryMiddleware (evita reintentos anidados).
    llm = modelo or ChatOpenAI(
        model=settings.llm_model,
        temperature=0,
        api_key=settings.openai_api_key,
        max_retries=0,
        timeout=settings.llm_timeout,
    )
    return create_agent(
        model=llm,
        tools=list(HERRAMIENTAS_POR_FUENTE.values()),
        system_prompt=system_prompt,
        context_schema=ContextoConsulta,
        checkpointer=checkpointer,
        middleware=[
            FiltroFuentesMiddleware(),
            ModelRetryMiddleware(
                max_retries=settings.llm_max_retries,
                backoff_factor=2.0,
                initial_delay=1.0,
                max_delay=10.0,
                on_failure=_mensaje_fallo_llm,
            ),
            ModelCallLimitMiddleware(run_limit=settings.llm_max_calls_per_run, exit_behavior="end"),
            ToolCallLimitMiddleware(run_limit=settings.tool_max_calls_per_run, exit_behavior="continue"),
        ],
    )


def _texto(mensaje: AIMessage) -> str:
    contenido = mensaje.content
    if isinstance(contenido, str):
        return contenido
    return "".join(b.get("text", "") for b in contenido if isinstance(b, dict))


class ServicioAgente:
    def __init__(self, guardrail: GuardrailSemantico | None = None, modelo=None) -> None:
        self.memoria = InMemorySaver()
        self.agente = construir_agente(self.memoria, modelo=modelo)
        self.guardrail = guardrail or GuardrailSemantico(api_key=settings.openai_api_key)

    def borrar_hilo(self, thread_id: str) -> None:
        self.memoria.delete_thread(thread_id)

    async def historial(self, thread_id: str) -> list[dict[str, str]]:
        estado = await self.agente.aget_state({"configurable": {"thread_id": thread_id}})
        mensajes = (estado.values or {}).get("messages", [])
        salida = []
        for m in mensajes:
            if m.type == "human":
                salida.append({"rol": "usuario", "contenido": str(m.content)})
            elif m.type == "ai" and not getattr(m, "tool_calls", None):
                salida.append({"rol": "asistente", "contenido": _texto(m)})
        return salida

    async def procesar(self, pregunta: str, thread_id: str, contexto: ContextoConsulta) -> AsyncIterator[Evento]:
        run_id = str(uuid.uuid4())

        # 1. Guardrails de entrada (lo bloqueado no entra a la memoria del hilo).
        yield "estado", {"etapa": "guardrail_entrada", "mensaje": "Validando la consulta..."}
        verificacion = await asyncio.to_thread(self.guardrail.validar_entrada, pregunta)
        if not verificacion.permitido:
            print(f"[Guardrail] Entrada bloqueada ({verificacion.categoria}): {verificacion.motivo}")
            yield "bloqueado", {"categoria": verificacion.categoria, "mensaje": verificacion.mensaje_usuario}
            yield "fin", {"run_id": None, "thread_id": thread_id, "bloqueado": True}
            return

        # 2. Agente con memoria por thread_id.
        config = {
            "configurable": {"thread_id": thread_id},
            "run_id": run_id,
            "run_name": "agente_farmacia",
            "tags": ["fastapi", "singlestore", "qdrant-hibrido", "tedef-farmacia"],
            "metadata": {
                "thread_id": thread_id,
                "fuentes": contexto.fuentes,
                "filtro_tipos": contexto.tipos,
                "filtro_secciones": contexto.secciones,
            },
        }
        yield "estado", {"etapa": "agente", "mensaje": "Analizando..."}

        citas: list[dict] = []
        consultas_sql: list[dict] = []
        async for actualizacion in self.agente.astream(
            {"messages": [{"role": "user", "content": pregunta}]},
            config=config,
            context=contexto,
            stream_mode="updates",
        ):
            for nodo in actualizacion.values():
                if not isinstance(nodo, dict):
                    continue
                for msg in nodo.get("messages", []) or []:
                    if isinstance(msg, AIMessage) and msg.tool_calls:
                        for tc in msg.tool_calls:
                            yield "herramienta", {"nombre": tc["name"], "argumentos": tc["args"]}
                    elif isinstance(msg, ToolMessage):
                        artefacto = msg.artifact if isinstance(msg.artifact, dict) else {}
                        if artefacto.get("tipo") == "documentos":
                            inicio = len(citas) + 1
                            for i, c in enumerate(artefacto.get("citas", [])):
                                citas.append({**c, "n": inicio + i})
                        elif artefacto.get("tipo") == "sql":
                            consultas_sql.append(artefacto)
                        yield "resultado_herramienta", {"nombre": msg.name, "artefacto": artefacto}

        estado = await self.agente.aget_state({"configurable": {"thread_id": thread_id}})
        mensajes = estado.values.get("messages", [])
        ultimo = mensajes[-1] if mensajes else None
        respuesta = _texto(ultimo) if isinstance(ultimo, AIMessage) else ""

        # 3. Guardrails de salida. Si se bloquea, también se reemplaza en la memoria del hilo
        #    para que el texto retenido no contamine los siguientes turnos.
        yield "estado", {"etapa": "guardrail_salida", "mensaje": "Validando la respuesta..."}
        verificacion_salida = await asyncio.to_thread(self.guardrail.validar_salida, respuesta)
        if not verificacion_salida.permitido:
            print(f"[Guardrail] Salida bloqueada ({verificacion_salida.categoria}): {verificacion_salida.motivo}")
            respuesta = verificacion_salida.mensaje_usuario
            citas, consultas_sql = [], []
            if isinstance(ultimo, AIMessage):
                await self.agente.aupdate_state(
                    {"configurable": {"thread_id": thread_id}},
                    {"messages": [AIMessage(id=ultimo.id, content=respuesta)]},
                )

        yield "respuesta", {"texto": respuesta}
        yield "fin", {
            "run_id": run_id,
            "thread_id": thread_id,
            "bloqueado": not verificacion_salida.permitido,
            "citas": citas,
            "sql": consultas_sql,
        }
