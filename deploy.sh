#!/usr/bin/env bash
# Despliegue en el VPS: genera la clave de acceso de Caddy, levanta el stack e indexa el documento.
#   ./deploy.sh            -> despliega (indexa solo si la colección aún no existe)
#   ./deploy.sh --ingesta  -> despliega y fuerza la reindexación del documento
set -euo pipefail
cd "$(dirname "$0")"

[ -f .env ] || { echo "Falta el archivo .env (copia .env.example y complétalo)."; exit 1; }

leer_env() { grep -E "^$1=" .env | tail -n 1 | cut -d= -f2- | tr -d '\r"' || true; }
USUARIO="$(leer_env ACCESS_USER)";   USUARIO="${USUARIO:-clase}"
CLAVE="$(leer_env ACCESS_PASSWORD)"; CLAVE="${CLAVE:-1234}"
SITIO="$(leer_env SITE_ADDRESS)";    SITIO="${SITIO:-:80}"

echo "==> Generando clave de acceso para el usuario '${USUARIO}'"
HASH="$(docker run --rm caddy:2 caddy hash-password --plaintext "${CLAVE}")"
printf 'basic_auth {\n\t%s %s\n}\n' "${USUARIO}" "${HASH}" > caddy/auth.caddy

echo "==> Construyendo y levantando el stack"
docker compose up -d --build --wait

DOCX="data/$(leer_env INGEST_DOCX_NAME)"
[ "${DOCX}" = "data/" ] && DOCX="data/Trabajo_final_Machine_learning.docx"
if [ "${1:-}" = "--ingesta" ] || ! docker compose exec -T api python -c \
    "import sys; from farmacia.tools import get_buscador; sys.exit(0 if get_buscador().coleccion_disponible() else 1)"; then
    [ -f "${DOCX}" ] || { echo "Falta ${DOCX} para la ingesta."; exit 1; }
    echo "==> Indexando el documento en Qdrant"
    docker compose --profile ingesta run --rm worker
fi

echo
echo "Listo. Acceso: ${SITIO} (usuario: ${USUARIO})"
