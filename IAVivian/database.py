"""Base de datos SQLite nativa de Vivian v2.0.

Inicializa automáticamente las tablas `usuarios`, `dinamicas` e
`interacciones_log`, y expone helpers para XP/niveles, onboarding,
ranking, dinámicas y métricas de uso. No requiere dependencias externas.
"""

from __future__ import annotations

import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

BASE_DIR = Path(__file__).resolve().parent
DB_PATH = Path(os.environ.get("VIVIAN_DB_PATH", str(BASE_DIR / "db.sqlite3")))

XP_POR_NIVEL = 100
TIPOS_DINAMICA = ("reto", "encuesta", "trivia")

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS usuarios (
    user_id INTEGER PRIMARY KEY,
    username TEXT NOT NULL DEFAULT '',
    xp INTEGER NOT NULL DEFAULT 0,
    nivel INTEGER NOT NULL DEFAULT 1,
    rol_creador TEXT NOT NULL DEFAULT '',
    onboarding_paso INTEGER NOT NULL DEFAULT 0,
    mensajes_totales INTEGER NOT NULL DEFAULT 0,
    ultima_actividad TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS dinamicas (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    titulo TEXT NOT NULL,
    descripcion TEXT NOT NULL DEFAULT '',
    tipo TEXT NOT NULL CHECK (tipo IN ('reto', 'encuesta', 'trivia')),
    activa INTEGER NOT NULL DEFAULT 1,
    creada_en TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS interacciones_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL,
    intent_detectado TEXT NOT NULL,
    confianza REAL NOT NULL DEFAULT 0.0,
    timestamp TEXT DEFAULT CURRENT_TIMESTAMP
);

CREATE INDEX IF NOT EXISTS idx_usuarios_xp ON usuarios (xp DESC);
CREATE INDEX IF NOT EXISTS idx_dinamicas_activa ON dinamicas (activa, tipo);
CREATE INDEX IF NOT EXISTS idx_interacciones_user ON interacciones_log (user_id);
CREATE INDEX IF NOT EXISTS idx_interacciones_ts ON interacciones_log (timestamp);
"""

DINAMICAS_INICIALES = [
    (
        "Reto semanal: presenta tu proyecto",
        "Comparte en el canal general qué estás creando esta semana y suma puntos de comunidad.",
        "reto",
    ),
    (
        "Encuesta de la semana",
        "¿Qué contenido te gustaría ver más en la comunidad: tutoriales, entrevistas o directos?",
        "encuesta",
    ),
    (
        "Trivia creativa",
        "Responde nuestro quiz sobre herramientas y tendencias creativas para ganar XP extra.",
        "trivia",
    ),
]


def configurar_db(ruta: str | Path) -> None:
    """Cambia la ruta de la base de datos (útil para pruebas)."""
    global DB_PATH
    DB_PATH = Path(ruta)


def _resolver_ruta(db_path: str | Path | None = None) -> Path:
    return Path(db_path) if db_path is not None else DB_PATH


@contextmanager
def conexion(db_path: str | Path | None = None) -> Iterator[sqlite3.Connection]:
    ruta = _resolver_ruta(db_path)
    ruta.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(ruta), timeout=10)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA foreign_keys = ON")
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def inicializar_db(db_path: str | Path | None = None) -> Path:
    """Crea las tablas e índices si no existen y siembra dinámicas demo."""
    ruta = _resolver_ruta(db_path)
    with conexion(ruta) as conn:
        conn.executescript(SCHEMA_SQL)
        total = conn.execute("SELECT COUNT(*) FROM dinamicas").fetchone()[0]
        if total == 0:
            conn.executemany(
                "INSERT INTO dinamicas (titulo, descripcion, tipo, activa) VALUES (?, ?, ?, 1)",
                DINAMICAS_INICIALES,
            )
    return ruta


def calcular_nivel(xp: int, xp_por_nivel: int = XP_POR_NIVEL) -> int:
    """Nivel = 1 + cada 100 XP acumulados."""
    xp = max(0, int(xp))
    return 1 + xp // max(1, int(xp_por_nivel))


def _fila_a_dict(fila: sqlite3.Row | None) -> dict[str, Any] | None:
    return dict(fila) if fila is not None else None


def obtener_usuario(user_id: int, db_path: str | Path | None = None) -> dict[str, Any] | None:
    with conexion(db_path) as conn:
        fila = conn.execute(
            "SELECT * FROM usuarios WHERE user_id = ?", (int(user_id),)
        ).fetchone()
    return _fila_a_dict(fila)


def asegurar_usuario(
    user_id: int,
    username: str = "",
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    """Devuelve el usuario creándolo si aún no existe."""
    user_id = int(user_id)
    username = (username or "").strip()[:100]
    with conexion(db_path) as conn:
        fila = conn.execute(
            "SELECT * FROM usuarios WHERE user_id = ?", (user_id,)
        ).fetchone()
        if fila is None:
            conn.execute(
                "INSERT INTO usuarios (user_id, username, ultima_actividad) VALUES (?, ?, CURRENT_TIMESTAMP)",
                (user_id, username),
            )
            fila = conn.execute(
                "SELECT * FROM usuarios WHERE user_id = ?", (user_id,)
            ).fetchone()
    return dict(fila)


def registrar_actividad(
    user_id: int,
    username: str = "",
    xp: int = 10,
    db_path: str | Path | None = None,
    xp_por_nivel: int = XP_POR_NIVEL,
) -> dict[str, Any]:
    """Suma XP/mensajes al usuario, recalcula su nivel y devuelve el resultado."""
    user_id = int(user_id)
    username = (username or "").strip()[:100]
    xp_ganado = max(0, int(xp))

    with conexion(db_path) as conn:
        fila = conn.execute(
            "SELECT * FROM usuarios WHERE user_id = ?", (user_id,)
        ).fetchone()
        if fila is None:
            nivel_anterior = 1
            xp_anterior = 0
            nuevo_username = username
            conn.execute(
                """INSERT INTO usuarios (user_id, username, xp, nivel, mensajes_totales, ultima_actividad)
                   VALUES (?, ?, ?, ?, 1, CURRENT_TIMESTAMP)""",
                (user_id, nuevo_username, xp_ganado, calcular_nivel(xp_ganado, xp_por_nivel)),
            )
        else:
            nivel_anterior = int(fila["nivel"])
            xp_anterior = int(fila["xp"])
            nuevo_username = username or fila["username"]
            conn.execute(
                """UPDATE usuarios
                   SET username = ?, xp = ?, nivel = ?,
                       mensajes_totales = mensajes_totales + 1,
                       ultima_actividad = CURRENT_TIMESTAMP
                   WHERE user_id = ?""",
                (
                    nuevo_username,
                    xp_anterior + xp_ganado,
                    calcular_nivel(xp_anterior + xp_ganado, xp_por_nivel),
                    user_id,
                ),
            )
        actualizado = conn.execute(
            "SELECT * FROM usuarios WHERE user_id = ?", (user_id,)
        ).fetchone()

    usuario = dict(actualizado)
    nivel_nuevo = int(usuario["nivel"])
    return {
        "user_id": user_id,
        "username": usuario["username"],
        "xp": int(usuario["xp"]),
        "nivel": nivel_nuevo,
        "nivel_anterior": nivel_anterior,
        "xp_anterior": xp_anterior,
        "xp_ganado": xp_ganado,
        "subio_nivel": nivel_nuevo > nivel_anterior,
        "mensajes_totales": int(usuario["mensajes_totales"]),
        "rol_creador": usuario["rol_creador"],
        "onboarding_paso": int(usuario["onboarding_paso"]),
        "ultima_actividad": usuario["ultima_actividad"],
        "usuario": usuario,
    }


def registrar_interaccion(
    user_id: int,
    intent_detectado: str,
    confianza: float,
    db_path: str | Path | None = None,
) -> int:
    """Guarda una fila en interacciones_log y devuelve su id."""
    with conexion(db_path) as conn:
        cur = conn.execute(
            """INSERT INTO interacciones_log (user_id, intent_detectado, confianza, timestamp)
               VALUES (?, ?, ?, CURRENT_TIMESTAMP)""",
            (int(user_id), str(intent_detectado), float(round(confianza, 4))),
        )
        return int(cur.lastrowid)


def obtener_interacciones(
    user_id: int | None = None,
    limite: int = 20,
    db_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    with conexion(db_path) as conn:
        if user_id is None:
            filas = conn.execute(
                "SELECT * FROM interacciones_log ORDER BY id DESC LIMIT ?",
                (int(limite),),
            ).fetchall()
        else:
            filas = conn.execute(
                "SELECT * FROM interacciones_log WHERE user_id = ? ORDER BY id DESC LIMIT ?",
                (int(user_id), int(limite)),
            ).fetchall()
    return [dict(f) for f in filas]


def iniciar_onboarding(
    user_id: int,
    username: str = "",
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    """Marca el inicio del onboarding (paso 1 = esperando rol creativo)."""
    usuario = asegurar_usuario(user_id, username, db_path)
    if int(usuario["onboarding_paso"]) == 0:
        with conexion(db_path) as conn:
            conn.execute(
                "UPDATE usuarios SET onboarding_paso = 1, username = ? WHERE user_id = ?",
                ((username or usuario["username"] or "").strip()[:100], int(user_id)),
            )
        usuario = obtener_usuario(user_id, db_path) or usuario
    return usuario


def completar_onboarding(
    user_id: int,
    username: str,
    rol_creador: str,
    xp_bonus: int = 50,
    db_path: str | Path | None = None,
    xp_por_nivel: int = XP_POR_NIVEL,
) -> dict[str, Any]:
    """Guarda el rol creativo, completa el onboarding y suma XP bonus."""
    user_id = int(user_id)
    username = (username or "").strip()[:100]
    rol = (rol_creador or "").strip()[:120] or "creador/a"
    xp_ganado = max(0, int(xp_bonus))

    with conexion(db_path) as conn:
        fila = conn.execute(
            "SELECT * FROM usuarios WHERE user_id = ?", (user_id,)
        ).fetchone()
        if fila is None:
            nivel_anterior = 1
            xp_anterior = 0
            conn.execute(
                """INSERT INTO usuarios
                   (user_id, username, xp, nivel, rol_creador, onboarding_paso,
                    mensajes_totales, ultima_actividad)
                   VALUES (?, ?, ?, ?, ?, 2, 1, CURRENT_TIMESTAMP)""",
                (user_id, username, xp_ganado, calcular_nivel(xp_ganado, xp_por_nivel), rol),
            )
        else:
            nivel_anterior = int(fila["nivel"])
            xp_anterior = int(fila["xp"])
            conn.execute(
                """UPDATE usuarios
                   SET username = ?, rol_creador = ?, onboarding_paso = 2,
                       xp = ?, nivel = ?,
                       mensajes_totales = mensajes_totales + 1,
                       ultima_actividad = CURRENT_TIMESTAMP
                   WHERE user_id = ?""",
                (
                    username or fila["username"],
                    rol,
                    xp_anterior + xp_ganado,
                    calcular_nivel(xp_anterior + xp_ganado, xp_por_nivel),
                    user_id,
                ),
            )
        actualizado = conn.execute(
            "SELECT * FROM usuarios WHERE user_id = ?", (user_id,)
        ).fetchone()

    usuario = dict(actualizado)
    nivel_nuevo = int(usuario["nivel"])
    return {
        "user_id": user_id,
        "username": usuario["username"],
        "xp": int(usuario["xp"]),
        "nivel": nivel_nuevo,
        "nivel_anterior": nivel_anterior,
        "xp_anterior": xp_anterior,
        "xp_ganado": xp_ganado,
        "subio_nivel": nivel_nuevo > nivel_anterior,
        "mensajes_totales": int(usuario["mensajes_totales"]),
        "rol_creador": usuario["rol_creador"],
        "onboarding_paso": int(usuario["onboarding_paso"]),
        "ultima_actividad": usuario["ultima_actividad"],
        "usuario": usuario,
    }


def obtener_ranking(
    limite: int = 5,
    db_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    with conexion(db_path) as conn:
        filas = conn.execute(
            """SELECT user_id, username, xp, nivel, rol_creador
               FROM usuarios
               ORDER BY xp DESC, mensajes_totales DESC, user_id ASC
               LIMIT ?""",
            (int(limite),),
        ).fetchall()
    return [dict(f) for f in filas]


def crear_dinamica(
    titulo: str,
    descripcion: str,
    tipo: str = "reto",
    activa: int = 1,
    db_path: str | Path | None = None,
) -> int:
    tipo = (tipo or "").strip().lower()
    if tipo not in TIPOS_DINAMICA:
        raise ValueError(f"tipo inválido '{tipo}'; usa uno de {TIPOS_DINAMICA}")
    with conexion(db_path) as conn:
        cur = conn.execute(
            """INSERT INTO dinamicas (titulo, descripcion, tipo, activa, creada_en)
               VALUES (?, ?, ?, ?, CURRENT_TIMESTAMP)""",
            (str(titulo).strip(), str(descripcion).strip(), tipo, 1 if activa else 0),
        )
        return int(cur.lastrowid)


def obtener_dinamicas_activas(
    tipo: str | None = None,
    db_path: str | Path | None = None,
) -> list[dict[str, Any]]:
    with conexion(db_path) as conn:
        if tipo:
            filas = conn.execute(
                """SELECT * FROM dinamicas
                   WHERE activa = 1 AND tipo = ?
                   ORDER BY creada_en DESC, id DESC""",
                ((tipo or "").strip().lower(),),
            ).fetchall()
        else:
            filas = conn.execute(
                """SELECT * FROM dinamicas
                   WHERE activa = 1
                   ORDER BY creada_en DESC, id DESC"""
            ).fetchall()
    return [dict(f) for f in filas]


def total_interacciones(
    user_id: int | None = None,
    db_path: str | Path | None = None,
) -> int:
    with conexion(db_path) as conn:
        if user_id is None:
            return int(conn.execute("SELECT COUNT(*) FROM interacciones_log").fetchone()[0])
        return int(
            conn.execute(
                "SELECT COUNT(*) FROM interacciones_log WHERE user_id = ?", (int(user_id),)
            ).fetchone()[0]
        )
