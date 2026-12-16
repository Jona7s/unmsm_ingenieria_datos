-- Usuario de SOLO LECTURA para el agente (ejecutar con un usuario administrador en SingleStore).
-- El validador SQL de la API es la primera barrera; este usuario es la barrera definitiva.

CREATE USER IF NOT EXISTS 'agente_ro'@'%' IDENTIFIED BY 'CAMBIAR_POR_UNA_CLAVE_SEGURA';

-- Solo SELECT sobre la tabla Farmacia (sin INSERT/UPDATE/DELETE/DDL ni acceso a otras tablas).
GRANT SELECT ON bd_unmsm_farmacia.Farmacia TO 'agente_ro'@'%';

-- Recomendado: restringir el host a la IP del VPS en lugar de '%', por ejemplo:
-- CREATE USER 'agente_ro'@'203.0.113.10' IDENTIFIED BY '...';
-- GRANT SELECT ON bd_unmsm_farmacia.Farmacia TO 'agente_ro'@'203.0.113.10';

SHOW GRANTS FOR 'agente_ro'@'%';
