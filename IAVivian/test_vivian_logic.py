"""Pruebas rápidas de la lógica de Vivian v2.0 (sin conectar a Discord).

Valida:
  - content.json (config, tags requeridos, sin vacíos ni duplicados)
  - disparadores (!v / mención / DM), extracción de texto y cooldown
  - router híbrido (crisis, comandos, modelo, fallback, onboarding)
  - clasificación de 5 frases distintas
  - esquema SQLite, XP/niveles, ranking, dinámicas e interacciones_log

Uso: python test_vivian_logic.py
"""

from __future__ import annotations

import json
import sqlite3
import tempfile
import time
from pathlib import Path

import database
import mainbot

CHECKS: list[tuple[str, bool, str]] = []


def check(nombre: str, condicion: bool, detalle: str = "") -> None:
    CHECKS.append((nombre, bool(condicion), detalle))
    estado = "✅" if condicion else "❌"
    print(f"{estado} {nombre}" + (f" — {detalle}" if detalle else ""))
    if not condicion:
        raise AssertionError(f"Falló: {nombre} ({detalle})")


def probar_contenido(datos: dict) -> None:
    cfg = datos["config"]
    check("config tiene prefijo !v", cfg.get("prefijo") == "!v", str(cfg.get("prefijo")))
    check("config umbral_confianza = 0.65", float(cfg.get("umbral_confianza")) == 0.65)
    check("config cooldown_seg = 3", float(cfg.get("cooldown_seg")) == 3)
    check(
        "fallback amigable con sugerencia de comandos",
        any("!v menu" in r for r in datos["fallback"]["respuestas"]),
    )

    tags = set()
    patrones_vistos: dict[str, str] = {}
    duplicados: list[str] = []
    vacios: list[str] = []
    for item in datos["contenido"]:
        tag = item["tag"]
        tags.add(tag)
        patrones = [p for p in item.get("patrones", []) if p.strip()]
        respuestas = [r for r in item.get("respuestas", []) if r.strip()]
        if not patrones or not respuestas:
            vacios.append(tag)
        for patron in patrones:
            norm = mainbot.normalizar_texto(patron)
            if norm in patrones_vistos:
                duplicados.append(f"{patron!r} ({patrones_vistos[norm]} / {tag})")
            patrones_vistos[norm] = tag

    requeridos = {
        "bienvenida",
        "onboarding_inicio",
        "reglas",
        "menu_ayuda",
        "retos_semanales",
        "ranking_comunidad",
        "afiliados_info",
        "lument_info",
        "soporte_crisis",
        "despedida",
    }
    check("intenciones requeridas presentes", requeridos.issubset(tags), f"faltan: {sorted(requeridos - tags)}")
    check("sin tags vacíos", not vacios, f"vacíos: {vacios}")
    check("sin patrones duplicados", not duplicados, "; ".join(duplicados))
    check("despedida con respuestas válidas", len(datos["contenido"]) > 0 and any(
        i["tag"] == "despedida" and i.get("respuestas") for i in datos["contenido"]
    ))


def probar_disparadores_y_cooldown() -> None:
    check("prefijo !v dispara", mainbot.es_disparador("!v menu"))
    check("texto suelto NO dispara", not mainbot.es_disparador("hola a todos"))
    check("DM dispara", mainbot.es_disparador("hola", es_dm=True))
    check("mención dispara", mainbot.es_disparador("hola", es_mencion=True))
    check("extrae comando tras prefijo", mainbot.extraer_texto("!v perfil") == "perfil")
    check("extrae texto tras mención", mainbot.extraer_texto("<@123456> hola Vivian", bot_id=123456) == "hola Vivian")
    check("extrae prefijo y mención juntos", mainbot.extraer_texto("<@!999> !v reto", bot_id=999) == "reto")

    cd = mainbot.Cooldown(3)
    check("cooldown permite primer mensaje", cd.permitido(1, ahora=100.0))
    check("cooldown bloquea a los 1.5s", not cd.permitido(1, ahora=101.5))
    check("cooldown permite a los 3s", cd.permitido(1, ahora=103.0))
    check("cooldown es por usuario", cd.permitido(2, ahora=100.0))


def probar_clasificacion(red, palabras, tags, indice) -> None:
    casos = [
        ("hola buenas tardes", "saludo"),
        ("cuales son las reglas de la comunidad", "reglas"),
        ("muestrame el ranking", "ranking_comunidad"),
        ("quiero ver los retos semanales", "retos_semanales"),
        ("que es lument", "lument_info"),
    ]
    for frase, esperado in casos:
        tag, confianza = mainbot.predecir_tag(frase, red, palabras, tags, indice)
        check(
            f"clasificación: '{frase}' -> {esperado}",
            tag == esperado and confianza >= 0.65,
            f"obtenido={tag} confianza={confianza:.3f}",
        )


def probar_bd_y_router(router, db_path: Path, datos: dict) -> None:
    # --- Esquema SQLite ---
    conn = sqlite3.connect(db_path)
    try:
        tablas = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
        columnas = {
            tabla: {r[1] for r in conn.execute(f"PRAGMA table_info({tabla})")}
            for tabla in ("usuarios", "dinamicas", "interacciones_log")
        }
    finally:
        conn.close()
    check("tablas usuarios/dinamicas/interacciones_log creadas",
          {"usuarios", "dinamicas", "interacciones_log"}.issubset(tablas))
    check("columnas de usuarios correctas", {
        "user_id", "username", "xp", "nivel", "rol_creador",
        "onboarding_paso", "mensajes_totales", "ultima_actividad",
    }.issubset(columnas["usuarios"]))
    check("columnas de dinamicas correctas", {
        "id", "titulo", "descripcion", "tipo", "activa", "creada_en",
    }.issubset(columnas["dinamicas"]))
    check("columnas de interacciones_log correctas", {
        "id", "user_id", "intent_detectado", "confianza", "timestamp",
    }.issubset(columnas["interacciones_log"]))

    # --- Router híbrido ---
    crisis = router.procesar("me quiero morir", 1001, "Tester")
    check("crisis tiene prioridad", crisis["intent"] == "soporte_crisis" and crisis["fuente"] == "crisis",
          f"intent={crisis['intent']} fuente={crisis['fuente']}")
    check("crisis responde con recursos de ayuda", "911" in crisis["respuesta"] or "Línea" in crisis["respuesta"])

    menu = router.procesar("menu", 1002, "Tester")
    check("comando menu_ayuda determinista",
          menu["intent"] == "menu_ayuda" and menu["fuente"] == "comando" and menu["confianza"] == 1.0,
          f"intent={menu['intent']} fuente={menu['fuente']}")
    check("menú sugiere comandos", "!v perfil" in menu["respuesta"] and "!v reto" in menu["respuesta"])

    caida = router.procesar("xyz qwerty asdf", 1003, "Tester")
    check("texto desconocido -> fallback",
          caida["intent"] == "fallback" and caida["fuente"] == "fallback",
          f"intent={caida['intent']} confianza={caida['confianza']}")
    check("fallback sugiere !v menu", "!v menu" in caida["respuesta"])

    lument = router.procesar("que es lument", 1004, "Tester")
    check("clasificación por modelo (lument_info)",
          lument["intent"] == "lument_info" and lument["fuente"] == "modelo" and lument["confianza"] >= 0.65,
          f"intent={lument['intent']} confianza={lument['confianza']}")

    # --- Dinámicas ---
    reto_id = database.crear_dinamica("Reto de prueba", "Comparte una idea creativa", "reto", db_path=db_path)
    check("crear_dinamica devuelve id", reto_id > 0)
    retos = router.procesar("reto", 1005, "Tester")
    check("comando reto lista dinámicas activas",
          retos["intent"] == "retos_semanales" and "Reto de prueba" in retos["respuesta"])

    # --- Onboarding ---
    inicio = router.procesar("empezar", 2002, "Creadora")
    check("onboarding_inicio activa paso 1",
          inicio["intent"] == "onboarding_inicio" and inicio["usuario"]["onboarding_paso"] == 1)
    fin = router.procesar("creadora de contenido", 2002, "Creadora")
    check("respuesta de onboarding completa el flujo",
          fin["intent"] == "onboarding_completado" and fin["fuente"] == "onboarding",
          f"intent={fin['intent']} fuente={fin['fuente']}")
    usuario_onb = database.obtener_usuario(2002, db_path)
    check("onboarding guarda rol y paso 2",
          usuario_onb["rol_creador"] == "creadora de contenido" and usuario_onb["onboarding_paso"] == 2,
          f"rol={usuario_onb['rol_creador']} paso={usuario_onb['onboarding_paso']}")
    check("onboarding suma XP bonus (10 + 50)", usuario_onb["xp"] == 70, f"xp={usuario_onb['xp']}")
    perfil = router.procesar("perfil", 2002, "Creadora")
    check("perfil dinámico muestra rol y XP",
          perfil["intent"] == "perfil"
          and "creadora de contenido" in perfil["respuesta"]
          and "70 XP" in perfil["respuesta"])

    # --- XP y niveles automáticos ---
    for i in range(10):
        res = router.procesar("hola buenas tardes", 3003, "FanCreativo")
        if i < 9:
            if res["nivel"] != 1 or res["subio_nivel"]:
                raise AssertionError(f"nivel inesperado en iteración {i + 1}: {res}")
        else:
            check("sube a nivel 2 al llegar a 100 XP",
                  res["nivel"] == 2 and res["subio_nivel"] is True and res["xp"] == 100,
                  f"xp={res['xp']} nivel={res['nivel']}")
            check("mensaje de subida de nivel", "¡Subiste al nivel 2!" in res["respuesta"])
    usuario_xp = database.obtener_usuario(3003, db_path)
    check("XP y mensajes totales en db.sqlite3",
          usuario_xp["xp"] == 100 and usuario_xp["nivel"] == 2 and usuario_xp["mensajes_totales"] == 10,
          f"xp={usuario_xp['xp']} nivel={usuario_xp['nivel']} mensajes={usuario_xp['mensajes_totales']}")
    check("interacciones_log registra cada uso",
          database.total_interacciones(3003, db_path) == 10,
          f"total={database.total_interacciones(3003, db_path)}")
    ultima = database.obtener_interacciones(3003, limite=1, db_path=db_path)[0]
    check("interacciones_log guarda intent y confianza",
          ultima["intent_detectado"] == "saludo" and 0.65 <= ultima["confianza"] <= 1.0,
          f"intent={ultima['intent_detectado']} confianza={ultima['confianza']}")

    # --- Ranking ---
    ranking_res = router.procesar("ranking", 3004, "Curioso")
    check("comando ranking muestra líder y XP",
          ranking_res["intent"] == "ranking_comunidad"
          and "FanCreativo" in ranking_res["respuesta"]
          and "100 XP" in ranking_res["respuesta"])
    top = database.obtener_ranking(limite=5, db_path=db_path)
    check("ranking ordenado por XP descendente",
          top[0]["username"] == "FanCreativo" and top[0]["xp"] == 100)

    # --- Validación de que el canal/contenido no usa exitvivian ---
    check("no queda 'exitvivian' en content.json",
          "exitvivian" not in json.dumps(datos, ensure_ascii=False))


def main() -> int:
    print("=" * 64)
    print("PRUEBAS DE LÓGICA VIVIAN v2.0 (sin conexión a Discord)")
    print("=" * 64)

    datos = mainbot.cargar_contenido()
    probar_contenido(datos)
    probar_disparadores_y_cooldown()

    t0 = time.perf_counter()
    try:
        red, palabras, tags = mainbot.cargar_modelo()
        origen_modelo = "artefactos guardados"
    except Exception:
        red, palabras, tags = mainbot.entrenar_modelo(datos, verbose=False)
        origen_modelo = "entrenamiento en memoria"
    carga = time.perf_counter() - t0
    check("modelo local disponible", red is not None and len(tags) >= 9, f"{origen_modelo}; {carga:.3f}s")
    indice = {w: i for i, w in enumerate(palabras)}

    probar_clasificacion(red, palabras, tags, indice)

    with tempfile.TemporaryDirectory(prefix="vivian_test_") as tmp:
        tmp_db = Path(tmp) / "test_vivian.sqlite3"
        database.configurar_db(tmp_db)
        database.inicializar_db(tmp_db)
        router = mainbot.RouterVivian(datos, red, palabras, tags, db_path=tmp_db)
        probar_bd_y_router(router, tmp_db, datos)

    total = len(CHECKS)
    fallidas = sum(1 for _, ok, _ in CHECKS if not ok)
    print("=" * 64)
    print(f"RESULTADO: {total - fallidas}/{total} checks aprobados")
    print("=" * 64)
    return 0 if fallidas == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
