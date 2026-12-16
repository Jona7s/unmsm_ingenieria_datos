"""Validador SQL: solo lectura (SELECT / WITH ... SELECT / DESCRIBE) sobre tablas permitidas.

Se analiza el árbol sintáctico con sqlglot en lugar de usar expresiones regulares,
para no bloquear funciones legítimas (p. ej. REPLACE()) y detectar sentencias
escondidas en subconsultas o CTE. Es una defensa en profundidad: el usuario de
SingleStore también debe tener solo permisos SELECT (ver sql/usuario_solo_lectura.sql).
"""

from __future__ import annotations

import sqlglot
from sqlglot import exp

# Nodos que nunca pueden aparecer en ninguna parte del árbol.
_NODOS_PROHIBIDOS: tuple[type[exp.Expression], ...] = tuple(
    getattr(exp, nombre)
    for nombre in (
        "Insert", "Update", "Delete", "Merge", "Create", "Drop", "Alter", "TruncateTable",
        "Grant", "Revoke", "Command", "Set", "Use", "Into", "LoadData", "Copy", "Transaction",
        "Commit", "Rollback", "Lock", "Kill", "Pragma",
    )
    if hasattr(exp, nombre)
)

# Funciones peligrosas (lectura de archivos, denegación de servicio, información del servidor).
_FUNCIONES_PROHIBIDAS = {
    "sleep", "benchmark", "load_file", "get_lock", "release_lock", "user", "current_user",
    "session_user", "system_user", "version", "database", "connection_id", "schema",
    "current_version", "current_schema", "current_database", "current_role", "sys_exec", "sys_eval",
}

_ESQUEMAS_PROHIBIDOS = {"information_schema", "mysql", "performance_schema", "sys", "memsql", "cluster"}


class SQLNoPermitido(ValueError):
    """La consulta no supera la validación de solo lectura."""


def _nombre_funcion(nodo: exp.Func) -> str:
    if isinstance(nodo, exp.Anonymous):
        return str(nodo.this).lower()
    return nodo.sql_name().lower()


def validar_sql(
    sql: str,
    tablas_permitidas: tuple[str, ...],
    max_filas: int,
    base_datos: str | None = None,
) -> str:
    """Valida la consulta y la devuelve normalizada con un LIMIT acotado a `max_filas`."""
    if not sql or not sql.strip():
        raise SQLNoPermitido("La consulta SQL está vacía.")

    if "INTO OUTFILE" in sql.upper() or "INTO DUMPFILE" in sql.upper():
        raise SQLNoPermitido("No se permite escribir archivos desde SQL.")

    try:
        sentencias = [s for s in sqlglot.parse(sql, read="mysql") if s is not None]
    except sqlglot.errors.ParseError as exc:
        raise SQLNoPermitido(f"SQL inválido: {exc}") from exc

    if len(sentencias) != 1:
        raise SQLNoPermitido("Solo se permite una única sentencia SQL por consulta.")
    arbol = sentencias[0]

    permitidas = {t.lower() for t in tablas_permitidas}

    # DESCRIBE <tabla permitida> para inspeccionar el esquema.
    if isinstance(arbol, exp.Describe):
        tablas = [t.name.lower() for t in arbol.find_all(exp.Table)]
        if not tablas or any(t not in permitidas for t in tablas):
            raise SQLNoPermitido("DESCRIBE solo está permitido sobre las tablas autorizadas.")
        return arbol.sql(dialect="mysql")

    if not isinstance(arbol, exp.Query):
        raise SQLNoPermitido("Solo se permiten consultas de lectura (SELECT o WITH ... SELECT).")

    for nodo in arbol.walk():
        if isinstance(nodo, _NODOS_PROHIBIDOS):
            raise SQLNoPermitido(f"Operación no permitida: {type(nodo).__name__.upper()}.")
        if isinstance(nodo, exp.Func) and _nombre_funcion(nodo) in _FUNCIONES_PROHIBIDAS:
            raise SQLNoPermitido(f"Función no permitida: {_nombre_funcion(nodo).upper()}().")

    nombres_cte = {cte.alias_or_name.lower() for cte in arbol.find_all(exp.CTE)}
    for tabla in arbol.find_all(exp.Table):
        nombre = tabla.name.lower()
        esquema = (tabla.db or "").lower()
        if esquema in _ESQUEMAS_PROHIBIDOS or (esquema and base_datos and esquema != base_datos.lower()):
            raise SQLNoPermitido(f"Acceso no permitido al esquema '{esquema}'.")
        if nombre in nombres_cte and not esquema:
            continue
        if nombre not in permitidas:
            raise SQLNoPermitido(
                f"Tabla no permitida: '{tabla.sql(dialect='mysql')}'. "
                f"Solo se puede consultar: {', '.join(tablas_permitidas)}."
            )

    # Acotar el número de filas devueltas.
    limite = arbol.args.get("limit")
    actual = None
    if limite is not None:
        valor = limite.args.get("expression") or limite.this
        if isinstance(valor, exp.Literal) and valor.is_int:
            actual = int(valor.this)
    if actual is None or actual > max_filas:
        arbol = arbol.limit(max_filas, copy=False)

    return arbol.sql(dialect="mysql")
