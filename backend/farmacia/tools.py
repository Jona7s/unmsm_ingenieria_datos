"""Herramientas del agente: `consultar_sql` (SingleStore, solo SELECT) y `buscar_documentos` (Qdrant híbrido).

Ambas devuelven (contenido para el LLM, artefacto para la UI): el artefacto viaja en el
ToolMessage y la API lo reenvía a Streamlit como citas / SQL ejecutado, sin pasar por el LLM.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date, datetime
from decimal import Decimal
from functools import lru_cache
from typing import Annotated, Any

from langchain.tools import ToolRuntime
from langchain_core.tools import tool
from pydantic import Field
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

from farmacia.config import settings
from farmacia.guardrails import aislar_contenido_externo
from farmacia.retrieval import BuscadorHibrido
from farmacia.sql_validator import SQLNoPermitido, validar_sql

FUENTE_SQL = "sql"
FUENTE_DOCUMENTOS = "documentos"


@dataclass
class ContextoConsulta:
    """Contexto de ejecución por consulta (filtros elegidos en la UI)."""

    fuentes: list[str] = field(default_factory=lambda: [FUENTE_SQL, FUENTE_DOCUMENTOS])
    tipos: list[str] | None = None        # "texto" / "tabla"
    secciones: list[str] | None = None    # valores de metadata.seccion
    k_max: int = 6


# ------------------------------------------------------------------ recursos
@lru_cache(maxsize=1)
def get_engine() -> Engine:
    # El usuario configurado debe ser de SOLO LECTURA (ver sql/usuario_solo_lectura.sql).
    return create_engine(
        settings.database_url,
        pool_size=5,
        max_overflow=10,
        pool_pre_ping=True,
        pool_recycle=1800,
        connect_args={"read_timeout": settings.sql_timeout, "connect_timeout": 10},
    )


@lru_cache(maxsize=1)
def get_buscador() -> BuscadorHibrido:
    return BuscadorHibrido(settings)


def _serializable(valor: Any) -> Any:
    if isinstance(valor, Decimal):
        return float(valor)
    if isinstance(valor, (date, datetime)):
        return valor.isoformat()
    if isinstance(valor, bytes):
        return valor.decode("utf-8", errors="replace")
    return valor


# ------------------------------------------------------------------ herramientas
@tool("consultar_sql", response_format="content_and_artifact")
def consultar_sql(
    sql_query: Annotated[
        str,
        Field(
            description=(
                "Consulta SQL de solo lectura (SELECT o WITH ... SELECT, o DESCRIBE Farmacia) sobre la tabla "
                "`Farmacia` de `bd_unmsm_farmacia`. Usa agregaciones (COUNT, SUM, AVG, GROUP BY) y filtros WHERE."
            )
        ),
    ],
) -> tuple[str, dict]:
    """Ejecuta una consulta SQL de solo lectura sobre la tabla Farmacia (bd_unmsm_farmacia, ~2.6 millones de registros) en SingleStore."""
    try:
        sql_seguro = validar_sql(
            sql_query,
            tablas_permitidas=settings.sql_tablas_permitidas,
            max_filas=settings.sql_max_rows,
            base_datos=settings.singlestore_db,
        )
    except SQLNoPermitido as exc:
        return f"Consulta rechazada por el validador SQL: {exc}", {"tipo": "sql", "sql": sql_query, "error": str(exc)}

    try:
        with get_engine().connect() as conn:
            filas = [
                {k: _serializable(v) for k, v in fila.items()}
                for fila in conn.execute(text(sql_seguro)).mappings().all()
            ]
    except Exception as exc:
        return (
            f"Error al consultar bd_unmsm_farmacia.Farmacia: {exc}",
            {"tipo": "sql", "sql": sql_seguro, "error": str(exc)},
        )

    artefacto = {"tipo": "sql", "sql": sql_seguro, "filas": filas, "n_filas": len(filas)}
    if not filas:
        return f"SQL ejecutado: {sql_seguro}\nLa consulta no devolvió registros.", artefacto
    return (
        f"SQL ejecutado: {sql_seguro}\nFilas devueltas ({len(filas)}):\n"
        + aislar_contenido_externo(str(filas), "bd_unmsm_farmacia.Farmacia"),
        artefacto,
    )


@tool("buscar_documentos", response_format="content_and_artifact")
def buscar_documentos(
    query: Annotated[
        str,
        Field(
            description=(
                "Consulta en lenguaje natural sobre el documento de análisis de dispersión y sobreprecios "
                "de medicamentos (Isolation Forest, LOF, enfoques E0/E1/E2, sobrecostos, distritos, IAFAS, "
                "Salbutamol, Paracetamol y metodología TEDEF-SUSALUD)."
            )
        ),
    ],
    runtime: ToolRuntime[ContextoConsulta],
    k: Annotated[int, Field(ge=1, le=10, description="Cantidad de fragmentos a recuperar (1 a 10).")] = 4,
) -> tuple[str, dict]:
    """Busca en el documento de sobreprecios de medicamentos (TEDEF-SUSALUD) con búsqueda híbrida (densa + BM25) y reranker."""
    ctx = runtime.context or ContextoConsulta()
    buscador = get_buscador()
    try:
        if not buscador.coleccion_disponible():
            msg = f"La colección '{settings.qdrant_collection}' no existe. Ejecuta el worker de ingesta."
            return msg, {"tipo": "documentos", "citas": [], "error": msg}
        fragmentos = buscador.buscar(query, k=min(k, ctx.k_max), tipos=ctx.tipos, secciones=ctx.secciones)
    except Exception as exc:
        return f"Error al consultar Qdrant: {exc}", {"tipo": "documentos", "citas": [], "error": str(exc)}

    citas = [f.como_cita() for f in fragmentos]
    if not fragmentos:
        return "No se encontraron fragmentos relevantes con los filtros actuales.", {"tipo": "documentos", "citas": []}

    bloques = []
    for i, f in enumerate(fragmentos, start=1):
        ubicacion = f.seccion + (f" > {f.subseccion}" if f.subseccion else "")
        extra = f" | {f.tabla_titulo}" if f.tabla_titulo else ""
        bloques.append(f"[Fuente {i} | tipo={f.tipo} | {ubicacion}{extra}]\n{f.texto}")
    contenido = aislar_contenido_externo("\n\n---\n\n".join(bloques), settings.qdrant_collection)
    return contenido, {"tipo": "documentos", "consulta": query, "citas": citas}


HERRAMIENTAS_POR_FUENTE = {FUENTE_SQL: consultar_sql, FUENTE_DOCUMENTOS: buscar_documentos}
