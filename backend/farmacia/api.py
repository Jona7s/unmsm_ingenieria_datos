"""API FastAPI del Agente Farmacia (REST + SSE).

Endpoints:
    GET    /health                     estado del servicio
    GET    /filtros                    opciones de filtros para la UI (fuentes, tipos, secciones)
    POST   /chat                       respuesta completa en JSON
    POST   /chat/stream                eventos SSE (estado, herramienta, respuesta, fin, ...)
    POST   /feedback                   calificación del usuario -> LangSmith
    GET    /threads/{thread_id}        historial del hilo (memoria InMemorySaver)
    DELETE /threads/{thread_id}        borra la memoria del hilo

Ejecutar en local (desde backend/):  uvicorn farmacia.api:app --port 8000
Importante: InMemorySaver vive en el proceso, por eso se usa un único worker de uvicorn.
"""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from farmacia.config import configurar_langsmith, settings
from farmacia.tools import FUENTE_DOCUMENTOS, FUENTE_SQL, ContextoConsulta, get_buscador

log = logging.getLogger("farmacia.api")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

estado_app: dict = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    estado_app["langsmith"] = configurar_langsmith()
    from farmacia.agent import ServicioAgente  # después de configurar LangSmith

    estado_app["servicio"] = ServicioAgente()
    # Precarga BM25 y reranker en segundo plano (la primera vez descarga los modelos).
    estado_app["calentamiento"] = asyncio.create_task(asyncio.to_thread(get_buscador().calentar))
    log.info("API lista | LangSmith: %s | Qdrant: %s", estado_app["langsmith"], settings.qdrant_url)
    yield


app = FastAPI(
    title="Agente Farmacia API",
    description="Agente analítico TEDEF-SUSALUD: SingleStore (solo lectura) + Qdrant híbrido, con guardrails.",
    version="2.0.0",
    lifespan=lifespan,
)


# ------------------------------------------------------------------ modelos
class Filtros(BaseModel):
    fuentes: list[Literal["sql", "documentos"]] = Field(default_factory=lambda: [FUENTE_SQL, FUENTE_DOCUMENTOS])
    tipos: list[Literal["texto", "tabla"]] | None = None
    secciones: list[str] | None = None
    k_max: int = Field(default=6, ge=1, le=10)


class ChatRequest(BaseModel):
    pregunta: str = Field(..., min_length=1, max_length=4000)
    thread_id: str | None = Field(default=None, description="Identificador de la conversación (memoria).")
    filtros: Filtros = Field(default_factory=Filtros)

    model_config = {
        "json_schema_extra": {
            "example": {
                "pregunta": "¿Cuál es el monto total facturado de Paracetamol por departamento?",
                "thread_id": "demo-1",
                "filtros": {"fuentes": ["sql", "documentos"], "tipos": None, "secciones": None, "k_max": 6},
            }
        }
    }


class ChatResponse(BaseModel):
    thread_id: str
    run_id: str | None
    respuesta: str
    bloqueado: bool = False
    categoria: str | None = None
    citas: list[dict] = Field(default_factory=list)
    sql: list[dict] = Field(default_factory=list)


class FeedbackRequest(BaseModel):
    run_id: str
    puntuacion: int = Field(..., ge=0, le=1, description="1 = útil, 0 = no útil")
    comentario: str | None = Field(default=None, max_length=2000)


# ------------------------------------------------------------------ helpers
def _servicio():
    servicio = estado_app.get("servicio")
    if servicio is None:
        raise HTTPException(status_code=503, detail="El agente no está inicializado")
    return servicio


def _contexto(filtros: Filtros) -> ContextoConsulta:
    return ContextoConsulta(
        fuentes=list(filtros.fuentes) or [FUENTE_SQL, FUENTE_DOCUMENTOS],
        tipos=list(filtros.tipos) if filtros.tipos else None,
        secciones=filtros.secciones or None,
        k_max=filtros.k_max,
    )


def _sse(evento: str, datos: dict) -> str:
    return f"event: {evento}\ndata: {json.dumps(datos, ensure_ascii=False, default=str)}\n\n"


# ------------------------------------------------------------------ endpoints
@app.get("/health")
async def health():
    calentamiento = estado_app.get("calentamiento")
    return {
        "status": "ok",
        "langsmith": estado_app.get("langsmith", False),
        "modelos_locales_listos": bool(calentamiento and calentamiento.done() and not calentamiento.exception()),
    }


@app.get("/filtros")
async def filtros():
    try:
        secciones = await asyncio.to_thread(get_buscador().secciones)
    except Exception as exc:
        log.warning("No se pudieron leer las secciones de Qdrant: %s", exc)
        secciones = []
    return {"fuentes": [FUENTE_SQL, FUENTE_DOCUMENTOS], "tipos": ["texto", "tabla"], "secciones": secciones}


@app.post("/chat", response_model=ChatResponse)
async def chat(req: ChatRequest):
    servicio = _servicio()
    thread_id = req.thread_id or str(uuid.uuid4())
    resultado = ChatResponse(thread_id=thread_id, run_id=None, respuesta="")
    try:
        async for evento, datos in servicio.procesar(req.pregunta, thread_id, _contexto(req.filtros)):
            if evento == "bloqueado":
                resultado.respuesta, resultado.bloqueado = datos["mensaje"], True
                resultado.categoria = datos["categoria"]
            elif evento == "respuesta":
                resultado.respuesta = datos["texto"]
            elif evento == "fin":
                resultado.run_id = datos.get("run_id")
                resultado.bloqueado = resultado.bloqueado or datos.get("bloqueado", False)
                resultado.citas = datos.get("citas", [])
                resultado.sql = datos.get("sql", [])
    except Exception as exc:
        log.exception("Error en /chat")
        raise HTTPException(status_code=500, detail=f"Error del agente: {exc}") from exc
    return resultado


@app.post("/chat/stream")
async def chat_stream(req: ChatRequest):
    servicio = _servicio()
    thread_id = req.thread_id or str(uuid.uuid4())

    async def generador():
        yield _sse("inicio", {"thread_id": thread_id})
        try:
            async for evento, datos in servicio.procesar(req.pregunta, thread_id, _contexto(req.filtros)):
                yield _sse(evento, datos)
        except Exception as exc:
            log.exception("Error en /chat/stream")
            yield _sse("error", {"mensaje": f"Error del agente: {exc}"})
            yield _sse("fin", {"run_id": None, "thread_id": thread_id, "bloqueado": False})

    return StreamingResponse(
        generador(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no", "Connection": "keep-alive"},
    )


@app.post("/feedback")
async def feedback(req: FeedbackRequest):
    log.info("Feedback run_id=%s puntuacion=%s comentario=%r", req.run_id, req.puntuacion, req.comentario)
    if not estado_app.get("langsmith"):
        return {"registrado": "log", "detalle": "LangSmith desactivado: el feedback solo quedó en el log."}
    try:
        from langsmith import Client

        await asyncio.to_thread(
            Client().create_feedback,
            run_id=req.run_id,
            key="calificacion_usuario",
            score=req.puntuacion,
            comment=req.comentario,
        )
    except Exception as exc:
        log.exception("No se pudo registrar el feedback en LangSmith")
        raise HTTPException(status_code=502, detail=f"No se pudo registrar el feedback: {exc}") from exc
    return {"registrado": "langsmith"}


@app.get("/threads/{thread_id}")
async def historial(thread_id: str):
    return {"thread_id": thread_id, "mensajes": await _servicio().historial(thread_id)}


@app.delete("/threads/{thread_id}")
async def borrar_hilo(thread_id: str):
    _servicio().borrar_hilo(thread_id)
    return {"thread_id": thread_id, "borrado": True}
