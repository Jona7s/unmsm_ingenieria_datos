# Agente Farmacia (TEDEF-SUSALUD)

Agente analítico que responde preguntas sobre la tabla `Farmacia` (SingleStore, base `bd_unmsm_farmacia`, ~4 millones de registros) y sobre el estudio de dispersión y sobreprecios de medicamentos (indexado en Qdrant).

## Arquitectura

```
[Usuario]
   │ HTTP(S) :80/:443 → Caddy (clave de acceso) → :8501
═══▼═════════════ CONTABO VPS · Docker Compose ════════════════════════
┌───────────────────────────────────┐
│ Streamlit UI (ui/)                │  chat, citas, filtros, feedback
└──┬────────────────────────────────┘
   │ REST + SSE (pregunta + thread_id)
   ▼
┌───────────────────────────────────┐
│ FastAPI (backend/farmacia/api.py) │
│  · Guardrails de entrada          │
│  · Agente LangChain (create_agent)│
│     └ Memoria: InMemorySaver      │
│  · Guardrails de salida           │
└──┬───────────────┬────────────────┘
   │ consultar_sql │ buscar_documentos
   ▼               ▼
┌────────────┐  ┌──────────────────────────┐
│ Validador  │  │ Qdrant: búsqueda híbrida │
│ SQL        │  │ densa + dispersa (BM25)  │
│ solo SELECT│  │ y luego reranker         │
└──┬─────────┘  └──────────────────────────┘
═══╪═══════════════════════════════════════════════════════════════════
   │ usuario de solo lectura
   ▼
[SingleStore]        [LLM & Embeddings API]        [LangSmith]
                      ▲ llamado por API y Worker    ▲ trazas de API y Worker
```

| Componente | Archivo | Detalle |
|---|---|---|
| UI | `ui/app.py` | Chat con estado de cada paso, citas `[Fuente n]`, SQL ejecutado y sus filas, filtros (fuentes, tipo de fragmento, sección, k) y 👍/👎 con comentario |
| API | `backend/farmacia/api.py` | `POST /chat/stream` (SSE), `POST /chat`, `POST /feedback`, `GET /filtros`, `GET/DELETE /threads/{id}`, `GET /health` |
| Agente | `backend/farmacia/agent.py` | `create_agent` + `InMemorySaver` por `thread_id`; reintentos acotados (`ModelRetryMiddleware`), topes de llamadas al LLM y a herramientas, filtro de fuentes |
| Guardrails | `backend/farmacia/guardrails.py` | Entrada: clasificador LLM (prompt injection / odio) + OpenAI Moderation. Salida: Moderation. Contenido de herramientas aislado como datos no confiables |
| Validador SQL | `backend/farmacia/sql_validator.py` | Árbol sintáctico (sqlglot): una sola sentencia SELECT/WITH/DESCRIBE, solo tablas permitidas, sin funciones peligrosas, LIMIT acotado |
| Búsqueda | `backend/farmacia/retrieval.py` | Densa (OpenAI) + BM25 en español (fastembed) → fusión RRF en Qdrant → reranker `BAAI/bge-reranker-v2-m3-int8`. Si la colección solo tiene vector denso, hace búsqueda densa + reranker |
| Worker | `backend/farmacia/worker/ingest.py` | `.docx` → chunks por sección → vectores densos + BM25 → Qdrant |

La respuesta se envía a la UI recién **después** del guardrail de salida, así que no se transmite token a token. Por SSE se transmiten el progreso y las herramientas que se están usando.

## Despliegue en el VPS (Contabo)

Requisitos: Ubuntu 24.04 con al menos 4 GB de RAM (el reranker los necesita).

```bash
# 1. Preparar el servidor (una sola vez, como root)
curl -fsSL https://get.docker.com | sh
ufw allow OpenSSH && ufw allow 80 && ufw allow 443 && ufw enable

# 2. Código
git clone https://github.com/Jona7s/unmsm_ingenieria_datos.git agente && cd agente
```

```powershell
# 3. Desde tu PC: subir la configuración y el documento (no están en GitHub)
scp .env usuario@IP_DEL_VPS:~/agente/.env
scp data\Trabajo_final_Machine_learning.docx usuario@IP_DEL_VPS:~/agente/data/
```

```bash
# 4. Desplegar (en el VPS)
chmod 600 .env
./deploy.sh              # --ingesta fuerza la reindexación (reemplaza la colección en el Qdrant externo)
```

### Acceso con clave (Caddy)

Caddy es la única entrada (puertos 80/443) y pide usuario y clave. La UI y la API quedan en la red interna de Docker; Qdrant y SingleStore son servicios externos configurados en el `.env` (`QDRANT_URL`, `QDRANT_API_KEY`). Se configura en el `.env`:

| Variable | Valor por defecto | Uso |
|---|---|---|
| `ACCESS_USER` | `clase` | Usuario que se comparte con los compañeros |
| `ACCESS_PASSWORD` | `1234` | Clave de acceso. `deploy.sh` la convierte en `caddy/auth.caddy`, que no se versiona |
| `SITE_ADDRESS` | `:80` | `:80` para entrar por `http://IP_DEL_VPS`. Con un dominio o `IP-CON-GUIONES.sslip.io` (por ejemplo `203-0-113-10.sslip.io`) Caddy activa HTTPS automático |

Para cambiar la clave, edita el `.env` y vuelve a ejecutar `./deploy.sh`.

### Otros pasos y notas

- **SingleStore:** ejecuta `sql/usuario_solo_lectura.sql` y agrega la IP del VPS a la lista de acceso del workspace.
- **Modelos locales:** BM25 y el reranker (~0.6 GB) se descargan la primera vez al volumen `models_cache`.
- **Memoria:** `InMemorySaver` vive en el proceso de la API. Las conversaciones se pierden al reiniciar el contenedor.

| Tarea | Comando |
|---|---|
| Ver logs | `docker compose logs -f api` |
| Actualizar el código | `git pull && ./deploy.sh` |
| Reindexar el documento | `./deploy.sh --ingesta` |

## Desarrollo local

```bash
python -m venv venv && venv\Scripts\activate
pip install -r backend/requirements.txt -r ui/requirements.txt
# QDRANT_URL / QDRANT_API_KEY del .env apuntan al Qdrant externo

cd backend
python -m farmacia.worker.ingest --docx ../data/Trabajo_final_Machine_learning.docx --recrear
uvicorn farmacia.api:app --port 8000
# en otra terminal
streamlit run ui/app.py
```

## Configuración

Todas las variables están documentadas en `.env.example`: modelos, reintentos y topes del LLM, guardrails, SingleStore, Qdrant, reranker y LangSmith.
