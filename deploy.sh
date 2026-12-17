#!/usr/bin/env bash
# Despliegue (VPS o local): genera la clave de acceso de Caddy, levanta el stack e indexa el documento.
#   ./deploy.sh            -> despliega (indexa solo si la colección aún no existe)
#   ./deploy.sh --ingesta  -> despliega y fuerza la reindexación del documento
set -euo pipefail
cd "$(dirname "$0")"

# Motor de contenedores: Docker (VPS) o, si no está instalado, Podman (p. ej. Podman Desktop en local).
if command -v docker >/dev/null 2>&1; then MOTOR=docker
elif command -v podman >/dev/null 2>&1; then MOTOR=podman
else echo "No se encontró docker ni podman."; exit 1; fi
echo "==> Usando ${MOTOR}"

[ -f .env ] || { echo "Falta el archivo .env (copia .env.example y complétalo)."; exit 1; }

leer_env() { grep -E "^$1=" .env | tail -n 1 | cut -d= -f2- | tr -d '\r"' || true; }
USUARIO="$(leer_env ACCESS_USER)";   USUARIO="${USUARIO:-clase}"
CLAVE="$(leer_env ACCESS_PASSWORD)"; CLAVE="${CLAVE:-1234}"
SITIO="$(leer_env SITE_ADDRESS)";    SITIO="${SITIO:-:80}"

echo "==> Generando clave de acceso para el usuario '${USUARIO}'"
# Nombre completo de la imagen: Podman no siempre resuelve nombres cortos como "caddy:2".
HASH="$("${MOTOR}" run --rm docker.io/library/caddy:2 caddy hash-password --plaintext "${CLAVE}" | tr -d '\r')"
printf 'basic_auth {\n\t%s %s\n}\n' "${USUARIO}" "${HASH}" > caddy/auth.caddy

echo "==> Construyendo y levantando el stack"
"${MOTOR}" compose up -d --build --wait

DOCX="data/$(leer_env INGEST_DOCX_NAME)"
[ "${DOCX}" = "data/" ] && DOCX="data/Trabajo_final_Machine_learning.docx"
if [ "${1:-}" = "--ingesta" ] || ! "${MOTOR}" compose exec -T api python -c \
    "import sys; from farmacia.tools import get_buscador; sys.exit(0 if get_buscador().coleccion_disponible() else 1)"; then
    [ -f "${DOCX}" ] || { echo "Falta ${DOCX} para la ingesta."; exit 1; }
    echo "==> Indexando el documento en Qdrant"
    "${MOTOR}" compose --profile ingesta run --rm worker
fi

echo
echo "Listo. Acceso: ${SITIO} (usuario: ${USUARIO})"
