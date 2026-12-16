"""UI Streamlit del Agente Farmacia: chat, citas, filtros y feedback (no muestra el SQL ejecutado).

Se comunica con la API FastAPI por REST + SSE (POST /chat/stream con pregunta + thread_id).
"""

from __future__ import annotations

import json
import os
import uuid
from collections.abc import Iterator

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000").rstrip("/")
TIMEOUT_STREAM = (5, float(os.getenv("API_TIMEOUT", "300")))

ETIQUETAS_HERRAMIENTA = {
    "consultar_sql": "🗄️ Consultando SingleStore",
    "buscar_documentos": "📄 Buscando en el documento (híbrido + reranker)",
}

st.set_page_config(page_title="Agente Farmacia", page_icon="💊", layout="wide")


# ------------------------------------------------------------------ API
@st.cache_data(ttl=300, show_spinner=False)
def obtener_filtros() -> dict:
    try:
        r = requests.get(f"{API_URL}/filtros", timeout=10)
        r.raise_for_status()
        return r.json()
    except requests.RequestException:
        return {"fuentes": ["sql", "documentos"], "tipos": ["texto", "tabla"], "secciones": []}


def estado_api() -> dict | None:
    try:
        r = requests.get(f"{API_URL}/health", timeout=5)
        return r.json() if r.ok else None
    except requests.RequestException:
        return None


def eventos_sse(pregunta: str, thread_id: str, filtros: dict) -> Iterator[tuple[str, dict]]:
    """Consume POST /chat/stream y devuelve (evento, datos) por cada mensaje SSE."""
    with requests.post(
        f"{API_URL}/chat/stream",
        json={"pregunta": pregunta, "thread_id": thread_id, "filtros": filtros},
        stream=True,
        timeout=TIMEOUT_STREAM,
        headers={"Accept": "text/event-stream"},
    ) as r:
        if r.status_code != 200:
            detalle = r.text[:500]
            yield "error", {"mensaje": f"La API respondió {r.status_code}: {detalle}"}
            return
        evento, datos = "message", []
        for linea in r.iter_lines(decode_unicode=True):
            if linea is None:
                continue
            if linea == "":
                if datos:
                    yield evento, json.loads("\n".join(datos))
                evento, datos = "message", []
            elif linea.startswith("event:"):
                evento = linea[6:].strip()
            elif linea.startswith("data:"):
                datos.append(linea[5:].strip())


def enviar_feedback(run_id: str, puntuacion: int, comentario: str | None) -> tuple[bool, str]:
    try:
        r = requests.post(
            f"{API_URL}/feedback",
            json={"run_id": run_id, "puntuacion": puntuacion, "comentario": comentario or None},
            timeout=15,
        )
        if r.ok:
            return True, r.json().get("registrado", "ok")
        return False, r.text[:300]
    except requests.RequestException as exc:
        return False, str(exc)


# ------------------------------------------------------------------ estado
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
if "mensajes" not in st.session_state:
    st.session_state.mensajes = []
if "feedback_enviado" not in st.session_state:
    st.session_state.feedback_enviado = {}


def nueva_conversacion() -> None:
    anterior = st.session_state.thread_id
    try:
        requests.delete(f"{API_URL}/threads/{anterior}", timeout=5)
    except requests.RequestException:
        pass
    st.session_state.thread_id = str(uuid.uuid4())
    st.session_state.mensajes = []


# ------------------------------------------------------------------ sidebar: filtros
opciones = obtener_filtros()
with st.sidebar:
    st.header("💊 Agente Farmacia")
    salud = estado_api()
    if salud is None:
        st.error("API no disponible")
    else:
        st.caption(
            f"API ✅ · LangSmith {'✅' if salud.get('langsmith') else '—'} · "
            f"Modelos locales {'✅' if salud.get('modelos_locales_listos') else '⏳'}"
        )

    st.subheader("Filtros")
    usar_sql = st.checkbox("Datos transaccionales (SingleStore)", value=True)
    usar_docs = st.checkbox("Documento de sobreprecios (Qdrant)", value=True)
    tipos = st.multiselect(
        "Tipo de fragmento", options=opciones.get("tipos", ["texto", "tabla"]),
        default=[], placeholder="Todos", disabled=not usar_docs,
    )
    secciones = st.multiselect(
        "Secciones del documento", options=opciones.get("secciones", []),
        default=[], placeholder="Todas", disabled=not usar_docs,
    )
    k_max = st.slider("Máximo de fragmentos citados por búsqueda", 1, 10, 6, disabled=not usar_docs)

    st.divider()
    st.button("🗨️ Nueva conversación", on_click=nueva_conversacion, use_container_width=True)
    st.caption(f"thread_id: `{st.session_state.thread_id[:8]}…`")

fuentes = [f for f, activo in (("sql", usar_sql), ("documentos", usar_docs)) if activo]
filtros = {"fuentes": fuentes, "tipos": tipos or None, "secciones": secciones or None, "k_max": k_max}


# ------------------------------------------------------------------ render
def mostrar_citas(citas: list[dict]) -> None:
    if citas:
        with st.expander(f"📚 Citas del documento ({len(citas)})"):
            for c in citas:
                ubicacion = c.get("seccion", "") + (f" › {c['subseccion']}" if c.get("subseccion") else "")
                score = c.get("score_rerank") if c.get("score_rerank") is not None else c.get("score_hibrido")
                st.markdown(f"**[Fuente {c.get('n', '?')}]** {ubicacion}  \n"
                            f"`{c.get('tipo', 'texto')}` · relevancia {score} · {c.get('fuente', '')}")
                if c.get("tabla_titulo"):
                    st.caption(c["tabla_titulo"])
                st.markdown(c.get("texto", ""))
                st.divider()


def mostrar_feedback(idx: int, run_id: str | None) -> None:
    if not run_id:
        return
    if run_id in st.session_state.feedback_enviado:
        st.caption(f"Gracias por tu valoración ({st.session_state.feedback_enviado[run_id]}).")
        return
    valor = st.feedback("thumbs", key=f"fb_{run_id}")
    if valor is not None:
        comentario = st.text_input("Comentario (opcional)", key=f"fbc_{run_id}")
        if st.button("Enviar valoración", key=f"fbs_{run_id}"):
            ok, detalle = enviar_feedback(run_id, int(valor), comentario)
            if ok:
                st.session_state.feedback_enviado[run_id] = "👍" if valor == 1 else "👎"
                st.rerun()
            else:
                st.error(f"No se pudo enviar: {detalle}")


st.title("Agente analítico TEDEF-SUSALUD")
st.caption("Consulta la tabla Farmacia (SingleStore) y el estudio de dispersión y sobreprecios de medicamentos.")

for i, m in enumerate(st.session_state.mensajes):
    with st.chat_message("user" if m["rol"] == "usuario" else "assistant"):
        st.markdown(m["contenido"])
        if m["rol"] == "asistente":
            mostrar_citas(m.get("citas", []))
            mostrar_feedback(i, m.get("run_id"))

if not fuentes:
    st.info("Activa al menos una fuente en los filtros para consultar.")

pregunta = st.chat_input("Escribe tu consulta…", disabled=not fuentes)
if pregunta:
    st.session_state.mensajes.append({"rol": "usuario", "contenido": pregunta})
    with st.chat_message("user"):
        st.markdown(pregunta)

    with st.chat_message("assistant"):
        respuesta, citas, run_id = "", [], None
        with st.status("Procesando…", expanded=False) as estado:
            try:
                for evento, datos in eventos_sse(pregunta, st.session_state.thread_id, filtros):
                    if evento == "estado":
                        estado.update(label=datos.get("mensaje", "Procesando…"))
                    elif evento == "herramienta":
                        # Solo se indica la fuente consultada; la consulta SQL no se muestra al usuario.
                        st.write(ETIQUETAS_HERRAMIENTA.get(datos["nombre"], datos["nombre"]))
                    elif evento == "bloqueado":
                        respuesta = f"🛡️ {datos['mensaje']}"
                        estado.update(label="Consulta bloqueada por guardrails", state="error")
                    elif evento == "respuesta":
                        respuesta = datos["texto"]
                    elif evento == "error":
                        respuesta = f"⚠️ {datos['mensaje']}"
                        estado.update(label="Error", state="error")
                    elif evento == "fin":
                        run_id = datos.get("run_id")
                        citas = datos.get("citas", [])
                        if not datos.get("bloqueado") and not respuesta.startswith("⚠️"):
                            estado.update(label="Listo", state="complete")
            except requests.RequestException as exc:
                respuesta = f"⚠️ No se pudo contactar a la API: {exc}"
                estado.update(label="Error de conexión", state="error")

        st.markdown(respuesta or "_Sin respuesta._")
        mostrar_citas(citas)

    st.session_state.mensajes.append(
        {"rol": "asistente", "contenido": respuesta, "citas": citas, "run_id": run_id}
    )
    st.rerun()
