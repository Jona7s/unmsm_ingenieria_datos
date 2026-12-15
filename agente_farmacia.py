import os
import re
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.tools import tool
from langchain_core.tracers.context import tracing_v2_enabled
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_qdrant import QdrantVectorStore
from pydantic import BaseModel, Field
from qdrant_client import QdrantClient
from sqlalchemy import create_engine, text
from sqlalchemy.pool import QueuePool

from prompts_agente import system_prompt
from prompts_agente import DICCIONARIO_FARMACIA

load_dotenv()


def _configure_langsmith() -> bool:
    """Configura variables de trazabilidad de LangSmith y retorna si está activa."""
    tracing_raw = os.environ.get(
        "LANGSMITH_TRACING",
        os.environ.get("LANGCHAIN_TRACING_V2", "false"),
    ).strip().lower()
    tracing_enabled = tracing_raw in {"1", "true", "yes", "on"}

    api_key = (
        os.environ.get("LANGSMITH_API_KEY")
        or os.environ.get("LANGCHAIN_API_KEY")
        or ""
    ).strip()
    endpoint = (
        os.environ.get("LANGSMITH_ENDPOINT")
        or os.environ.get("LANGCHAIN_ENDPOINT")
        or "https://api.smith.langchain.com"
    ).strip()
    project = (
        os.environ.get("LANGSMITH_PROJECT")
        or os.environ.get("LANGCHAIN_PROJECT")
        or "agente-farmacia-rag"
    ).strip()

    if tracing_enabled and api_key:
        os.environ["LANGSMITH_TRACING"] = "true"
        os.environ["LANGCHAIN_TRACING_V2"] = "true"
        os.environ["LANGSMITH_API_KEY"] = api_key
        os.environ["LANGCHAIN_API_KEY"] = api_key
        os.environ["LANGSMITH_ENDPOINT"] = endpoint
        os.environ["LANGCHAIN_ENDPOINT"] = endpoint
        os.environ["LANGSMITH_PROJECT"] = project
        os.environ["LANGCHAIN_PROJECT"] = project
        return True

    return False


LANGSMITH_ENABLED = _configure_langsmith()


class ConsoleCallbackHandler(BaseCallbackHandler):
    """Muestra en consola cuándo se invoca o finaliza una herramienta."""

    def on_tool_start(self, serialized, input_str, **kwargs):
        tool_name = (serialized or {}).get("name", "tool")
        print(f"[LangSmith / Tool ->] {tool_name} | input={input_str}")

    def on_tool_end(self, output, **kwargs):
        print("[LangSmith / Tool <-] Finalizada.")


console_callback = ConsoleCallbackHandler()

# 1. Configuración de conexión a SingleStore (BD_Farmacia)
SINGLESTORE_HOST = os.environ["SINGLESTORE_HOST"]
SINGLESTORE_PORT = os.environ.get("SINGLESTORE_PORT", "3306")
SINGLESTORE_USER = os.environ["SINGLESTORE_USER"]
SINGLESTORE_PASSWORD = os.environ["SINGLESTORE_PASSWORD"]
SINGLESTORE_DB = os.environ.get("SINGLESTORE_DB", "BD_Farmacia")

DATABASE_URL = (
    f"mysql+pymysql://{SINGLESTORE_USER}:{SINGLESTORE_PASSWORD}"
    f"@{SINGLESTORE_HOST}:{SINGLESTORE_PORT}/{SINGLESTORE_DB}"
    f"?charset=utf8mb4"
)

engine = create_engine(
    DATABASE_URL,
    poolclass=QueuePool,
    pool_size=5,
    max_overflow=10,
    pool_pre_ping=True,
)


def _enforce_safe_select(sql_query: str, max_rows: int = 50) -> str:
    """Valida que la consulta sea un SELECT seguro y aplica un límite de filas."""
    cleaned = sql_query.strip().rstrip(";")
    if not cleaned:
        raise ValueError("La consulta SQL está vacía.")

    if ";" in cleaned:
        raise ValueError("Solo se permite una única sentencia SQL por consulta.")

    forbidden_pattern = re.compile(
        r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|TRUNCATE|CREATE|GRANT|REVOKE|REPLACE|MERGE|INTO\s+OUTFILE|LOAD\s+DATA)\b",
        re.IGNORECASE,
    )
    if forbidden_pattern.search(cleaned):
        raise ValueError("Solo se permiten consultas de lectura SELECT sobre la tabla Farmacia.")

    if not re.match(r"^(SELECT|WITH)\b", cleaned, re.IGNORECASE):
        raise ValueError("La consulta debe comenzar con SELECT o WITH.")

    limit_match = re.search(r"\bLIMIT\s+(\d+)(?:\s*,\s*(\d+))?\s*$", cleaned, re.IGNORECASE)
    if limit_match:
        if limit_match.group(2) is not None:
            row_count = int(limit_match.group(2))
            start_offset = int(limit_match.group(1))
            capped = min(row_count, max_rows)
            cleaned = re.sub(
                r"\bLIMIT\s+\d+\s*,\s*\d+\s*$",
                f"LIMIT {start_offset}, {capped}",
                cleaned,
                flags=re.IGNORECASE,
            )
        else:
            row_count = int(limit_match.group(1))
            if row_count > max_rows:
                cleaned = re.sub(
                    r"\bLIMIT\s+\d+\s*$",
                    f"LIMIT {max_rows}",
                    cleaned,
                    flags=re.IGNORECASE,
                )
    else:
        cleaned = f"{cleaned} LIMIT {max_rows}"

    return cleaned


class ConsultaFarmaciaInput(BaseModel):
    sql_query: str = Field(
        ...,
        description=(
            "Consulta SQL de solo lectura (SELECT o WITH) sobre la tabla `Farmacia` "
            "en la base de datos `BD_Farmacia`. Usa agregaciones (COUNT, SUM, AVG, GROUP BY) "
            "y filtros WHERE para consultas analíticas sobre los 2 millones de registros."
        ),
    )


@tool("consultar_tabla_farmacia", args_schema=ConsultaFarmaciaInput)
def consultar_tabla_farmacia(sql_query: str) -> str:
    """Ejecuta una consulta SQL SELECT sobre la tabla Farmacia (base de datos BD_Farmacia, ~2 millones de registros) en SingleStore."""
    try:
        safe_sql = _enforce_safe_select(sql_query, max_rows=50)
        with engine.connect() as conn:
            result = conn.execute(text(safe_sql))
            rows = result.mappings().all()

        if not rows:
            return "La consulta no devolvió registros."

        formatted_rows = [dict(row) for row in rows]
        return (
            f"SQL ejecutado: {safe_sql}\n"
            f"Filas devueltas ({len(formatted_rows)}):\n"
            f"{formatted_rows}"
        )
    except Exception as exc:
        return f"Error al consultar BD_Farmacia.Farmacia: {exc}"


# 2. Configuración de búsqueda semántica (RAG) en Qdrant
QDRANT_URL = os.environ.get("QDRANT_URL", "http://localhost:6333")
QDRANT_API_KEY = os.environ.get("QDRANT_API_KEY") or None
QDRANT_COLLECTION = os.environ.get("QDRANT_COLLECTION", "analisis_sobreprecios_tedef")
EMBEDDING_MODEL = os.environ.get("EMBEDDING_MODEL", "text-embedding-3-small")

_qdrant_client_kwargs = {"url": QDRANT_URL}
if QDRANT_API_KEY:
    _qdrant_client_kwargs["api_key"] = QDRANT_API_KEY

qdrant_client = QdrantClient(**_qdrant_client_kwargs)
embeddings = OpenAIEmbeddings(
    model=EMBEDDING_MODEL,
    api_key=os.environ["OPENAI_API_KEY"],
)
vector_store = QdrantVectorStore(
    client=qdrant_client,
    collection_name=QDRANT_COLLECTION,
    embedding=embeddings,
)


class BuscarDocumentoQdrantInput(BaseModel):
    query: str = Field(
        ...,
        description=(
            "Consulta en lenguaje natural para buscar en el documento de análisis "
            "sobre dispersión y sobreprecios de medicamentos (Isolation Forest, LOF, "
            "enfoques E0/E1/E2, sobrecostos, distritos, IAFAS, Salbutamol, Paracetamol "
            "y metodología TEDEF-SUSALUD)."
        ),
    )
    k: int = Field(
        default=4,
        ge=1,
        le=10,
        description="Cantidad de fragmentos relevantes a recuperar desde Qdrant (1 a 10).",
    )


@tool("buscar_documento_qdrant", args_schema=BuscarDocumentoQdrantInput)
def buscar_documento_qdrant(query: str, k: int = 4) -> str:
    """Busca semánticamente en Qdrant dentro del documento de análisis de sobreprecios de medicamentos (TEDEF-SUSALUD)."""
    try:
        if not qdrant_client.collection_exists(QDRANT_COLLECTION):
            return (
                f"La colección '{QDRANT_COLLECTION}' no existe en Qdrant ({QDRANT_URL}). "
                "Ejecuta primero el script de ingesta."
            )

        results = vector_store.similarity_search_with_score(query=query, k=k)
        if not results:
            return "No se encontraron fragmentos relevantes en el documento."

        formatted_chunks = []
        for idx, (doc, score) in enumerate(results, start=1):
            meta = doc.metadata or {}
            seccion = meta.get("seccion", "Sin sección")
            subseccion = meta.get("subseccion", "")
            tipo = meta.get("tipo", "texto")
            tabla_titulo = meta.get("tabla_titulo", "")

            ubicacion = seccion + (f" > {subseccion}" if subseccion else "")
            extra_info = f" | {tabla_titulo}" if tabla_titulo else ""
            formatted_chunks.append(
                f"[Fragmento {idx} | score={score:.4f} | tipo={tipo} | {ubicacion}{extra_info}]\n"
                f"{doc.page_content}"
            )

        return "\n\n---\n\n".join(formatted_chunks)
    except Exception as exc:
        return f"Error al consultar Qdrant ('{QDRANT_COLLECTION}'): {exc}"


# 3. Inicializar LLM de OpenAI
llm = ChatOpenAI(
    model="gpt-4o-mini",
    temperature=0,
    api_key=os.environ["OPENAI_API_KEY"],
)

# 4. Crear el agente de LangChain con ambas herramientas
agent = create_agent(
    model=llm,
    tools=[consultar_tabla_farmacia, buscar_documento_qdrant],
    system_prompt=system_prompt,
)


def preguntar(pregunta: str) -> str:
    project_name = os.environ.get("LANGSMITH_PROJECT", "agente-farmacia-rag")
    invoke_config = {
        "callbacks": [console_callback],
        "run_name": "consulta_agente_farmacia_rag",
        "tags": ["singlestore", "qdrant-rag", "tedef-farmacia"],
        "metadata": {"fuentes": ["BD_Farmacia.Farmacia", QDRANT_COLLECTION]},
    }

    if LANGSMITH_ENABLED:
        with tracing_v2_enabled(project_name=project_name):
            response = agent.invoke({"messages": [{"role": "user", "content": pregunta}]}, config=invoke_config)
    else:
        response = agent.invoke({"messages": [{"role": "user", "content": pregunta}]}, config=invoke_config)

    messages = response.get("messages", [])
    return messages[-1].content if messages else ""


def iniciar_consola() -> None:
    estado_ls = (
        f"ACTIVA (proyecto: '{os.environ.get('LANGSMITH_PROJECT', 'agente-farmacia-rag')}')"
        if LANGSMITH_ENABLED
        else "DESACTIVADA (revisa LANGSMITH_TRACING=true y LANGSMITH_API_KEY en .env)"
    )
    print("=== Agente Analítico BD_Farmacia (SingleStore + Qdrant RAG) ===")
    print(f"Trazabilidad LangSmith: {estado_ls}")
    print("Escribe tu consulta y presiona Enter (escribe 'salir' para terminar).\n")

    while True:
        try:
            consulta = input("Consulta > ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nSesión finalizada.")
            break

        if not consulta:
            continue

        if consulta.lower() in {"salir", "exit", "quit"}:
            print("Sesión finalizada.")
            break

        print("Consultando fuentes...\n")
        respuesta = preguntar(consulta)
        print(f"Agente > {respuesta}\n")
        print("-" * 60)


if __name__ == "__main__":
    iniciar_consola()