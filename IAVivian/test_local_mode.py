"""Prueba automatizada del modo local interactivo de Vivian v2.0.

Simula una sesión de chat real con:
  - python mainbot.py --local
  - python chat_local.py
  - procesar_mensaje_local() sin discord.py en sys.modules

Verifica respuestas, línea de metadata, salida con `salir`/`exit` y
persistencia de XP/nivel/mensajes/intenciones en una db.sqlite3 temporal.

Uso: python test_local_mode.py
"""

from __future__ import annotations

import os
import re
import sqlite3
import subprocess
import sys
import tempfile
from pathlib import Path

for _flujo in (sys.stdout, sys.stderr):
    if hasattr(_flujo, "reconfigure"):
        try:
            _flujo.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

BASE_DIR = Path(__file__).resolve().parent
METADATA_RE = re.compile(
    r"\[Intent: ([^|\]]+) \| Confianza: (\d+)% \| XP Total: (\d+) \| Nivel: (\d+)\]"
)

CHECKS: list[tuple[str, bool, str]] = []


def check(nombre: str, condicion: bool, detalle: str = "") -> None:
    CHECKS.append((nombre, bool(condicion), detalle))
    print(f"{'✅' if condicion else '❌'} {nombre}" + (f" — {detalle}" if detalle else ""))
    if not condicion:
        raise AssertionError(f"Falló: {nombre} ({detalle})")


def entorno_con_db(db_path: Path) -> dict[str, str]:
    env = os.environ.copy()
    env["VIVIAN_DB_PATH"] = str(db_path)
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    env.pop("DISCORD_TOKEN", None)
    return env


def ejecutar(comando: list[str], entrada: str, env: dict[str, str]) -> subprocess.CompletedProcess:
    return subprocess.run(
        comando,
        input=entrada,
        cwd=str(BASE_DIR),
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=60,
    )


def probar_mainbot_local(tmp: Path) -> None:
    db_path = tmp / "local_mainbot.sqlite3"
    lineas = ["!v menu", "!v perfil", "!v reto", "!v ranking", "!v lument", "hola", "salir"]
    proceso = ejecutar(
        [sys.executable, str(BASE_DIR / "mainbot.py"), "--local"],
        "\n".join(lineas) + "\n",
        entorno_con_db(db_path),
    )
    salida = proceso.stdout + proceso.stderr
    check("mainbot.py --local termina con código 0", proceso.returncode == 0, f"rc={proceso.returncode}")
    check("banner de modo local presente", "Modo local interactivo" in salida)
    check("respuesta de !v menu", "Esto es lo que puedo hacer" in salida)
    check("respuesta de !v perfil", "Perfil de Usuario Local" in salida)
    check("respuesta de !v reto con dinámica seed", "Reto semanal: presenta tu proyecto" in salida)
    check("respuesta de !v ranking", "Ranking de la comunidad" in salida)
    check("respuesta de !v lument", "Lument es una marca" in salida)
    check("respuesta de saludo libre", "¡Hola" in salida or "Hola," in salida)

    metadatos = METADATA_RE.findall(salida)
    check("6 mensajes procesados con metadata técnica", len(metadatos) == 6, f"encontrados={len(metadatos)}")
    check("metadata muestra salida con 'salir' sin registrar mensaje extra",
          "XP Total: 60" in salida and "XP Total: 70" not in salida)
    ultimo = METADATA_RE.findall(salida)[-1]
    check("formato de metadata correcto",
          ultimo == ("saludo", "100", "60", "1") or (ultimo[0] == "saludo" and ultimo[2] == "60" and ultimo[3] == "1"),
          f"metadata={ultimo}")

    check("db.sqlite3 temporal creada", db_path.exists())
    conn = sqlite3.connect(db_path)
    try:
        fila = conn.execute(
            "SELECT username, xp, nivel, mensajes_totales FROM usuarios WHERE user_id = 1"
        ).fetchone()
        check("usuario local guardado con XP=60, nivel=1, mensajes=6",
              fila is not None and fila[0] == "Usuario Local" and fila[1] == 60 and fila[2] == 1 and fila[3] == 6,
              f"fila={fila}")
        intents = [r[0] for r in conn.execute(
            "SELECT intent_detectado FROM interacciones_log WHERE user_id = 1 ORDER BY id"
        )]
        esperados = [
            "menu_ayuda", "perfil", "retos_semanales",
            "ranking_comunidad", "lument_info", "saludo",
        ]
        check("interacciones_log guarda las 6 intenciones", intents == esperados, f"intents={intents}")
        confianzas = [r[0] for r in conn.execute(
            "SELECT confianza FROM interacciones_log WHERE user_id = 1 ORDER BY id"
        )]
        check("confianzas registradas entre 0 y 1", all(0.0 <= c <= 1.0 for c in confianzas), str(confianzas))
    finally:
        conn.close()


def probar_chat_local(tmp: Path) -> None:
    db_path = tmp / "local_chat.sqlite3"
    proceso = ejecutar(
        [sys.executable, str(BASE_DIR / "chat_local.py")],
        "!v lument\nexit\n",
        entorno_con_db(db_path),
    )
    salida = proceso.stdout + proceso.stderr
    check("chat_local.py termina con código 0", proceso.returncode == 0, f"rc={proceso.returncode}")
    check("chat_local.py responde !v lument", "Lument es una marca" in salida)
    check("chat_local.py imprime metadata",
          bool(re.search(r"\[Intent: lument_info \| Confianza: \d+% \| XP Total: 10 \| Nivel: 1\]", salida)))
    conn = sqlite3.connect(db_path)
    try:
        fila = conn.execute("SELECT xp, mensajes_totales FROM usuarios WHERE user_id = 1").fetchone()
        check("chat_local.py persiste XP=10 y 1 mensaje", fila == (10, 1), f"fila={fila}")
    finally:
        conn.close()


def probar_nucleo_sin_discord(tmp: Path) -> None:
    db_path = tmp / "local_nucleo.sqlite3"
    codigo = (
        "import sys\n"
        "import mainbot\n"
        "resultado = mainbot.procesar_mensaje_local(7, 'Nucleo', '!v lument')\n"
        "assert resultado['intent'] == 'lument_info', resultado\n"
        "assert resultado['xp'] == 10 and resultado['nivel'] == 1, resultado\n"
        "assert 'discord' not in sys.modules, 'discord.py se importó en modo local'\n"
        "meta = mainbot.formatear_metadata(resultado)\n"
        "assert meta.startswith('[Intent: lument_info | Confianza: '), meta\n"
        "print('nucleo-ok')\n"
    )
    proceso = ejecutar([sys.executable, "-c", codigo], "", entorno_con_db(db_path))
    salida = proceso.stdout + proceso.stderr
    check("procesar_mensaje_local funciona sin importar discord.py",
          proceso.returncode == 0 and "nucleo-ok" in salida, salida.strip()[-200:])


def main() -> int:
    print("=" * 64)
    print("PRUEBA DE MODO LOCAL INTERACTIVO — VIVIAN v2.0")
    print("=" * 64)
    with tempfile.TemporaryDirectory(prefix="vivian_local_test_") as tmp:
        tmp_path = Path(tmp)
        probar_mainbot_local(tmp_path)
        probar_chat_local(tmp_path)
        probar_nucleo_sin_discord(tmp_path)

    total = len(CHECKS)
    fallidas = sum(1 for _, ok, _ in CHECKS if not ok)
    print("=" * 64)
    print(f"RESULTADO: {total - fallidas}/{total} checks aprobados")
    print("=" * 64)
    return 0 if fallidas == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
