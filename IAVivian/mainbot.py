"""Vivian v2.0 — Bot comunitario local (sin LLMs externos).

Router híbrido:
  1) palabras clave de crisis -> soporte_crisis (prioridad máxima)
  2) comandos deterministas con prefijo `!v` (menu, perfil, reto, ranking...)
  3) máquina de estados de onboarding persistida en SQLite
  4) clasificador local de intenciones (MLP NumPy 100-100-softmax)
  5) fallback amigable si la confianza < umbral

Uso:
  python mainbot.py            # producción Discord (requiere DISCORD_TOKEN en .env)
  python mainbot.py --local    # consola interactiva local, sin Discord ni internet
  python mainbot.py --train    # reentrena desde content.json y guarda artefactos
  python chat_local.py         # atajo equivalente a --local
"""

from __future__ import annotations

import argparse
import json
import os
import pickle
import random
import re
import sys
import time
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np

import database

# Consola Windows (cp1252): evita UnicodeEncodeError al imprimir emojis
for _flujo in (sys.stdout, sys.stderr):
    if hasattr(_flujo, "reconfigure"):
        try:
            _flujo.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

BASE_DIR = Path(__file__).resolve().parent
CONTENT_PATH = BASE_DIR / "content.json"
PICKLE_PATH = BASE_DIR / "variables.pickle"
MODEL_PATH = BASE_DIR / "modelo.tflearn"
FORMATO_MODELO = "vivian-numpy-mlp-v1"


# ---------------------------------------------------------------------------
# Utilidades de texto
# ---------------------------------------------------------------------------

def normalizar_texto(texto: str) -> str:
    """Minúsculas, sin acentos y sin puntuación (espacios simples)."""
    texto = unicodedata.normalize("NFKD", (texto or "").lower())
    texto = "".join(c for c in texto if not unicodedata.combining(c))
    texto = re.sub(r"[^a-z0-9]+", " ", texto)
    return re.sub(r"\s+", " ", texto).strip()


def tokenizar(texto: str) -> list[str]:
    normalizado = normalizar_texto(texto)
    return normalizado.split() if normalizado else []


# ---------------------------------------------------------------------------
# Contenido / configuración
# ---------------------------------------------------------------------------

def cargar_contenido(ruta: str | Path = CONTENT_PATH) -> dict[str, Any]:
    with open(ruta, encoding="utf-8") as archivo:
        return json.load(archivo)


def obtener_config(datos: dict[str, Any]) -> dict[str, Any]:
    cfg = datos.get("config", {}) or {}
    return {
        "prefijo": str(cfg.get("prefijo", "!v")),
        "umbral_confianza": float(cfg.get("umbral_confianza", 0.65)),
        "cooldown_seg": float(cfg.get("cooldown_seg", 3)),
        "xp_por_mensaje": int(cfg.get("xp_por_mensaje", 10)),
        "xp_onboarding": int(cfg.get("xp_onboarding", 50)),
        "xp_por_nivel": int(cfg.get("xp_por_nivel", 100)),
    }


# ---------------------------------------------------------------------------
# Red neuronal local (NumPy puro)
# ---------------------------------------------------------------------------

class RedNeuronal:
    """MLP con activación ReLU y salida softmax, entrenado con Adam.

    Sustituye a tflearn/TensorFlow (incompatibles con Python 3.12 y lentos
    de importar) manteniendo la misma arquitectura 100-100-softmax y el
    mismo formato de entrenamiento bag-of-words.
    """

    def __init__(self, dimensiones: list[int], seed: int = 42) -> None:
        self.dimensiones = [int(d) for d in dimensiones]
        rng = np.random.default_rng(seed)
        self.pesos: list[np.ndarray] = []
        self.sesgos: list[np.ndarray] = []
        for i in range(len(self.dimensiones) - 1):
            entrada, salida = self.dimensiones[i], self.dimensiones[i + 1]
            if i < len(self.dimensiones) - 2:
                escala = np.sqrt(2.0 / max(1, entrada))
            else:
                escala = np.sqrt(1.0 / max(1, entrada))
            self.pesos.append(rng.normal(0.0, escala, (entrada, salida)).astype(np.float64))
            self.sesgos.append(np.zeros(salida, dtype=np.float64))

    @staticmethod
    def _softmax(z: np.ndarray) -> np.ndarray:
        z = z - np.max(z, axis=1, keepdims=True)
        exp = np.exp(z)
        return exp / np.sum(exp, axis=1, keepdims=True)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        activacion = np.asarray(X, dtype=np.float64)
        if activacion.ndim == 1:
            activacion = activacion.reshape(1, -1)
        for i, (W, b) in enumerate(zip(self.pesos, self.sesgos)):
            z = activacion @ W + b
            if i < len(self.pesos) - 1:
                activacion = np.maximum(z, 0.0)
            else:
                activacion = self._softmax(z)
        return activacion

    def entrenar(
        self,
        X: np.ndarray,
        Y: np.ndarray,
        epocas: int = 1200,
        lr: float = 0.03,
        l2: float = 1e-4,
        verbose: bool = False,
    ) -> dict[str, Any]:
        X = np.asarray(X, dtype=np.float64)
        Y = np.asarray(Y, dtype=np.float64)
        n = X.shape[0]

        mW = [np.zeros_like(W) for W in self.pesos]
        vW = [np.zeros_like(W) for W in self.pesos]
        mb = [np.zeros_like(b) for b in self.sesgos]
        vb = [np.zeros_like(b) for b in self.sesgos]
        beta1, beta2, eps = 0.9, 0.999, 1e-8

        perdida = 0.0
        exactitud = 0.0
        estables = 0

        for epoca in range(1, epocas + 1):
            zs: list[np.ndarray] = []
            activaciones: list[np.ndarray] = [X]
            actual = X
            for i, (W, b) in enumerate(zip(self.pesos, self.sesgos)):
                z = actual @ W + b
                zs.append(z)
                if i < len(self.pesos) - 1:
                    actual = np.maximum(z, 0.0)
                else:
                    actual = self._softmax(z)
                activaciones.append(actual)

            probs = activaciones[-1]
            perdida = float(-np.mean(np.sum(Y * np.log(probs + 1e-9), axis=1)))
            perdida += 0.5 * l2 * sum(float(np.sum(W * W)) for W in self.pesos)
            exactitud = float(np.mean(np.argmax(probs, axis=1) == np.argmax(Y, axis=1)))

            # Backprop
            deltas: list[np.ndarray] = []
            delta = (probs - Y) / n
            deltas.append(delta)
            for i in range(len(self.pesos) - 1, 0, -1):
                delta = (delta @ self.pesos[i].T) * (zs[i - 1] > 0)
                deltas.append(delta)
            deltas.reverse()

            gradW = []
            gradB = []
            for i in range(len(self.pesos)):
                a_prev = activaciones[i]
                d = deltas[i]
                gradW.append(a_prev.T @ d + l2 * self.pesos[i])
                gradB.append(np.sum(d, axis=0))

            # Adam
            t = epoca
            for i in range(len(self.pesos)):
                mW[i] = beta1 * mW[i] + (1 - beta1) * gradW[i]
                vW[i] = beta2 * vW[i] + (1 - beta2) * (gradW[i] ** 2)
                mW_hat = mW[i] / (1 - beta1 ** t)
                vW_hat = vW[i] / (1 - beta2 ** t)
                self.pesos[i] -= lr * mW_hat / (np.sqrt(vW_hat) + eps)

                mb[i] = beta1 * mb[i] + (1 - beta1) * gradB[i]
                vb[i] = beta2 * vb[i] + (1 - beta2) * (gradB[i] ** 2)
                mb_hat = mb[i] / (1 - beta1 ** t)
                vb_hat = vb[i] / (1 - beta2 ** t)
                self.sesgos[i] -= lr * mb_hat / (np.sqrt(vb_hat) + eps)

            if exactitud >= 1.0 and perdida < 0.01:
                estables += 1
                if estables >= 15:
                    break
            else:
                estables = 0

        if verbose:
            print(f"   épocas ejecutadas: {epoca} | pérdida: {perdida:.4f} | exactitud train: {exactitud * 100:.1f}%")
        return {"epocas": epoca, "perdida": perdida, "exactitud": exactitud}


# ---------------------------------------------------------------------------
# Preparación de datos, entrenamiento y carga
# ---------------------------------------------------------------------------

def preparar_datos(datos: dict[str, Any]) -> tuple[list[str], list[str], np.ndarray, np.ndarray]:
    """Construye (palabras, tags, entrenamiento, salida) estilo bag-of-words."""
    aux_x: list[list[str]] = []
    aux_y: list[str] = []
    palabras: set[str] = set()
    tags: list[str] = []

    for item in datos.get("contenido", []):
        tag = str(item.get("tag", "")).strip()
        if not tag:
            continue
        patrones = [p for p in item.get("patrones", []) if isinstance(p, str) and p.strip()]
        if not patrones:
            continue
        if tag not in tags:
            tags.append(tag)
        for patron in patrones:
            tokens = tokenizar(patron)
            if not tokens:
                continue
            palabras.update(tokens)
            aux_x.append(tokens)
            aux_y.append(tag)

    palabras_ordenadas = sorted(palabras)
    tags_ordenados = sorted(set(tags))
    indice = {palabra: i for i, palabra in enumerate(palabras_ordenadas)}

    entrenamiento = np.zeros((len(aux_x), len(palabras_ordenadas)), dtype=np.float64)
    for fila, documento in enumerate(aux_x):
        for token in documento:
            entrenamiento[fila, indice[token]] = 1.0

    salida = np.zeros((len(aux_x), len(tags_ordenados)), dtype=np.float64)
    for fila, tag in enumerate(aux_y):
        salida[fila, tags_ordenados.index(tag)] = 1.0

    return palabras_ordenadas, tags_ordenados, entrenamiento, salida


def guardar_artefactos(
    red: RedNeuronal,
    palabras: list[str],
    tags: list[str],
    entrenamiento: np.ndarray,
    salida: np.ndarray,
) -> None:
    # Mismo formato que la v1: (palabras, tags, entrenamiento, salida)
    with open(PICKLE_PATH, "wb") as archivo:
        pickle.dump((palabras, tags, entrenamiento, salida), archivo)

    paquete = {
        "formato": FORMATO_MODELO,
        "dimensiones": red.dimensiones,
        "pesos": [w.tolist() for w in red.pesos],
        "sesgos": [b.tolist() for b in red.sesgos],
        "palabras": palabras,
        "tags": tags,
    }
    with open(MODEL_PATH, "wb") as archivo:
        pickle.dump(paquete, archivo)


def entrenar_modelo(
    datos: dict[str, Any] | None = None,
    verbose: bool = True,
) -> tuple[RedNeuronal, list[str], list[str]]:
    datos = datos if datos is not None else cargar_contenido()
    palabras, tags, entrenamiento, salida = preparar_datos(datos)

    red = RedNeuronal([len(palabras), 100, 100, len(tags)])
    if verbose:
        print(f"🧠 Entrenando red local: {len(palabras)} palabras, {len(tags)} intenciones, {entrenamiento.shape[0]} patrones...")
    red.entrenar(entrenamiento, salida, verbose=verbose)
    guardar_artefactos(red, palabras, tags, entrenamiento, salida)
    return red, palabras, tags


def cargar_modelo() -> tuple[RedNeuronal, list[str], list[str]]:
    with open(PICKLE_PATH, "rb") as archivo:
        palabras, tags, _entrenamiento, _salida = pickle.load(archivo)

    with open(MODEL_PATH, "rb") as archivo:
        paquete = pickle.load(archivo)

    if not isinstance(paquete, dict) or paquete.get("formato") != FORMATO_MODELO:
        raise ValueError(
            "modelo.tflearn incompatible con Vivian v2.0. "
            "Ejecuta: python mainbot.py --train"
        )

    red = RedNeuronal.__new__(RedNeuronal)
    red.dimensiones = [int(d) for d in paquete["dimensiones"]]
    red.pesos = [np.asarray(w, dtype=np.float64) for w in paquete["pesos"]]
    red.sesgos = [np.asarray(b, dtype=np.float64) for b in paquete["sesgos"]]

    if len(palabras) != red.dimensiones[0] or len(tags) != red.dimensiones[-1]:
        raise ValueError(
            "Los artefactos variables.pickle y modelo.tflearn no coinciden. "
            "Ejecuta: python mainbot.py --train"
        )
    return red, palabras, tags


def predecir_tag(
    texto: str,
    red: RedNeuronal,
    palabras: list[str],
    tags: list[str],
    indice: dict[str, int] | None = None,
) -> tuple[str | None, float]:
    tokens = tokenizar(texto)
    if not tokens:
        return None, 0.0
    indice = indice if indice is not None else {w: i for i, w in enumerate(palabras)}
    cubeta = np.zeros((1, len(palabras)), dtype=np.float64)
    conocidos = 0
    for token in tokens:
        pos = indice.get(token)
        if pos is not None:
            cubeta[0, pos] = 1.0
            conocidos += 1
    if conocidos == 0:
        return None, 0.0

    probabilidades = red.predict_proba(cubeta)[0]
    mejor = int(np.argmax(probabilidades))
    return tags[mejor], float(probabilidades[mejor])


# ---------------------------------------------------------------------------
# Disparadores, extracción de texto y cooldown
# ---------------------------------------------------------------------------

def _patron_prefijo(prefijo: str) -> re.Pattern[str]:
    return re.compile(rf"^{re.escape(prefijo)}(?=\s|$)", re.IGNORECASE)


def es_disparador(texto: str, es_dm: bool = False, es_mencion: bool = False, prefijo: str = "!v") -> bool:
    """True si el mensaje va dirigido a Vivian (DM, mención o prefijo)."""
    if es_dm or es_mencion:
        return True
    return bool(_patron_prefijo(prefijo).match((texto or "").strip()))


def extraer_texto(texto: str, prefijo: str = "!v", bot_id: str | int | None = None) -> str:
    """Quita menciones y el prefijo `!v` del mensaje."""
    limpio = (texto or "").strip()
    if bot_id is not None:
        limpio = re.sub(rf"<@!?{re.escape(str(bot_id))}>", " ", limpio)
    limpio = re.sub(r"<@!?\d+>", " ", limpio).strip()
    patron = _patron_prefijo(prefijo)
    coincidencia = patron.match(limpio)
    if coincidencia:
        limpio = limpio[coincidencia.end():]
    return re.sub(r"\s+", " ", limpio).strip()


class Cooldown:
    """Cooldown anti-spam por usuario basado en tiempo monotónico."""

    def __init__(self, segundos: float) -> None:
        self.segundos = float(segundos)
        self._ultimos: dict[int, float] = {}

    def permitido(self, user_id: int, ahora: float | None = None) -> bool:
        momento = time.monotonic() if ahora is None else float(ahora)
        user_id = int(user_id)
        ultimo = self._ultimos.get(user_id)
        if ultimo is not None and (momento - ultimo) < self.segundos:
            return False
        self._ultimos[user_id] = momento
        return True

    def reset(self) -> None:
        self._ultimos.clear()


# ---------------------------------------------------------------------------
# Router híbrido
# ---------------------------------------------------------------------------

class RouterVivian:
    def __init__(
        self,
        datos: dict[str, Any],
        red: RedNeuronal,
        palabras: list[str],
        tags: list[str],
        db_path: str | Path | None = None,
    ) -> None:
        self.datos = datos
        self.config = obtener_config(datos)
        self.prefijo = self.config["prefijo"]
        self.umbral = self.config["umbral_confianza"]
        self.red = red
        self.palabras = palabras
        self.tags = tags
        self.indice = {w: i for i, w in enumerate(palabras)}
        self.por_tag: dict[str, dict[str, Any]] = {
            str(item["tag"]): item for item in datos.get("contenido", []) if item.get("tag")
        }
        self.comandos: dict[str, str] = {
            normalizar_texto(k): str(v)
            for k, v in (datos.get("comandos", {}) or {}).items()
            if normalizar_texto(k)
        }
        self.crisis: list[str] = [
            normalizar_texto(p)
            for p in (datos.get("palabras_crisis", []) or [])
            if isinstance(p, str) and normalizar_texto(p)
        ]
        fallback = datos.get("fallback", {}) or {}
        self.respuestas_fallback: list[str] = [
            r for r in fallback.get("respuestas", []) if isinstance(r, str) and r.strip()
        ] or ["No te entendí 🤔 Escribe `!v menu` para ver mis comandos."]
        self.db_path = db_path
        database.inicializar_db(db_path)

    # -- helpers internos --------------------------------------------------

    def _respuesta_tag(self, tag: str) -> str | None:
        item = self.por_tag.get(tag)
        if not item:
            return None
        respuestas = [
            r for r in item.get("respuestas", []) if isinstance(r, str) and r.strip()
        ]
        return random.choice(respuestas) if respuestas else None

    def _es_crisis(self, texto: str) -> bool:
        normalizado = normalizar_texto(texto)
        if not normalizado:
            return False
        for frase in self.crisis:
            if re.search(rf"(?<!\w){re.escape(frase)}(?!\w)", normalizado):
                return True
        return False

    def _respuesta_dinamica(self, tag: str, user_id: int, username: str, db) -> str:
        if tag == "perfil":
            usuario = database.obtener_usuario(user_id, db) or database.asegurar_usuario(
                user_id, username, db
            )
            paso = int(usuario.get("onboarding_paso", 0))
            estado = "completado ✅" if paso >= 2 else ("en curso ⏳" if paso == 1 else "sin iniciar")
            nombre = usuario.get("username") or username or f"Usuario {user_id}"
            rol = usuario.get("rol_creador") or "por descubrir"
            return (
                f"📊 **Perfil de {nombre}**\n"
                f"• Nivel: {usuario.get('nivel', 1)} ({usuario.get('xp', 0)} XP)\n"
                f"• Rol creativo: {rol}\n"
                f"• Mensajes: {usuario.get('mensajes_totales', 0)}\n"
                f"• Onboarding: {estado}"
            )

        if tag == "retos_semanales":
            dinamicas = database.obtener_dinamicas_activas(db_path=db)
            if not dinamicas:
                return "No hay dinámicas activas en este momento. ¡Atento/a a las novedades de la comunidad! ✨"
            iconos = {"reto": "🎯", "encuesta": "📊", "trivia": "🧠"}
            lineas = [self._respuesta_tag(tag) or "Estas son las dinámicas activas:", ""]
            for d in dinamicas[:8]:
                icono = iconos.get(str(d.get("tipo")), "•")
                lineas.append(
                    f"{icono} **{d.get('titulo')}** ({d.get('tipo')}) — {d.get('descripcion')}"
                )
            return "\n".join(lineas)

        if tag == "ranking_comunidad":
            ranking = database.obtener_ranking(limite=5, db_path=db)
            if not ranking:
                return "Aún no hay actividad suficiente para el ranking. ¡Sé el primero en sumar XP con `!v reto`! 🏆"
            lineas = ["🏆 **Ranking de la comunidad**", ""]
            for pos, fila in enumerate(ranking, start=1):
                nombre = fila.get("username") or f"Usuario {fila.get('user_id')}"
                lineas.append(
                    f"{pos}. {nombre} — Nivel {fila.get('nivel', 1)} ({fila.get('xp', 0)} XP)"
                )
            return "\n".join(lineas)

        return self._respuesta_tag(tag) or random.choice(self.respuestas_fallback)

    def _finalizar(
        self,
        user_id: int,
        username: str,
        tag: str,
        confianza: float,
        fuente: str,
        respuesta: str,
        db,
    ) -> dict[str, Any]:
        info = database.registrar_actividad(
            user_id,
            username,
            xp=self.config["xp_por_mensaje"],
            db_path=db,
            xp_por_nivel=self.config["xp_por_nivel"],
        )
        database.registrar_interaccion(user_id, tag, confianza, db_path=db)
        if info["subio_nivel"]:
            respuesta += f"\n\n🎉 ¡Subiste al nivel {info['nivel']}!"
        return {
            "respuesta": respuesta,
            "intent": tag,
            "confianza": round(float(confianza), 4),
            "fuente": fuente,
            "xp_ganado": info["xp_ganado"],
            "xp": info["xp"],
            "nivel": info["nivel"],
            "subio_nivel": info["subio_nivel"],
            "usuario": info["usuario"],
        }

    # -- API principal -----------------------------------------------------

    def procesar(
        self,
        texto: str,
        user_id: int,
        username: str = "",
        db_path: str | Path | None = None,
    ) -> dict[str, Any]:
        """Procesa una entrada ya filtrada (prefijo/mención/DM) y devuelve la respuesta."""
        texto = (texto or "").strip()
        user_id = int(user_id)
        username = (username or "").strip()[:100]
        db = db_path if db_path is not None else self.db_path

        usuario = database.obtener_usuario(user_id, db)
        limpio = normalizar_texto(texto)
        comando_tag = self.comandos.get(limpio) if limpio else None

        # 1) Crisis: máxima prioridad, incluso durante onboarding
        if self._es_crisis(texto):
            respuesta = self._respuesta_tag("soporte_crisis") or (
                "Siento mucho que estés pasando por esto 💜 No estás solo/a. "
                "Si estás en peligro, llama a emergencias (911) o a una línea de ayuda de tu país."
            )
            return self._finalizar(user_id, username, "soporte_crisis", 1.0, "crisis", respuesta, db)

        # 2) Onboarding en curso: capturar rol creativo (salvo comandos explícitos)
        if usuario is not None and int(usuario.get("onboarding_paso", 0)) == 1 and comando_tag is None:
            info = database.completar_onboarding(
                user_id,
                username,
                texto,
                xp_bonus=self.config["xp_por_mensaje"] + self.config["xp_onboarding"],
                db_path=db,
                xp_por_nivel=self.config["xp_por_nivel"],
            )
            database.registrar_interaccion(user_id, "onboarding_completado", 1.0, db_path=db)
            nombre = info.get("username") or username or "creador/a"
            respuesta = (
                f"¡Excelente, {nombre}! Registré tu rol creativo: **{info.get('rol_creador')}** 🎨\n"
                "Tu onboarding está completo ✅ Escribe `!v perfil` para ver tu perfil, "
                "`!v reglas` para las normas y `!v reto` para las dinámicas activas."
            )
            if info["subio_nivel"]:
                respuesta += f"\n\n🎉 ¡Subiste al nivel {info['nivel']}!"
            return {
                "respuesta": respuesta,
                "intent": "onboarding_completado",
                "confianza": 1.0,
                "fuente": "onboarding",
                "xp_ganado": info["xp_ganado"],
                "xp": info["xp"],
                "nivel": info["nivel"],
                "subio_nivel": info["subio_nivel"],
                "usuario": info["usuario"],
            }

        # 3) Comando determinista o clasificación local
        if comando_tag:
            tag, confianza, fuente = comando_tag, 1.0, "comando"
        else:
            tag_pred, probabilidad = predecir_tag(
                texto, self.red, self.palabras, self.tags, self.indice
            )
            if tag_pred is not None and probabilidad >= self.umbral:
                tag, confianza, fuente = tag_pred, probabilidad, "modelo"
            else:
                tag, confianza, fuente = "fallback", probabilidad, "fallback"

        # 4) Efectos por intención y respuesta
        if tag == "onboarding_inicio":
            if usuario is not None and int(usuario.get("onboarding_paso", 0)) >= 2:
                respuesta = (
                    "Ya completaste tu onboarding ✅ Escribe `!v perfil` para ver tus datos "
                    "o `!v menu` para explorar más comandos."
                )
            else:
                database.iniciar_onboarding(user_id, username, db)
                respuesta = self._respuesta_tag(tag) or (
                    "¡Genial! Cuéntame: ¿cuál es tu rol creativo?"
                )
        elif tag == "fallback":
            respuesta = random.choice(self.respuestas_fallback)
        elif tag in ("perfil", "retos_semanales", "ranking_comunidad"):
            respuesta = self._respuesta_dinamica(tag, user_id, username, db)
        else:
            respuesta = self._respuesta_tag(tag) or random.choice(self.respuestas_fallback)

        return self._finalizar(user_id, username, tag, confianza, fuente, respuesta, db)


# ---------------------------------------------------------------------------
# Núcleo desacoplado y modo local interactivo (sin discord.py)
# ---------------------------------------------------------------------------

LOCAL_USER_ID = 1
LOCAL_USERNAME = "Usuario Local"
_ROUTER_LOCAL: RouterVivian | None = None


def _obtener_router_local() -> RouterVivian:
    """Carga perezosa y cacheada del router para el núcleo local."""
    global _ROUTER_LOCAL
    if _ROUTER_LOCAL is None:
        datos = cargar_contenido()
        try:
            red, palabras, tags = cargar_modelo()
        except FileNotFoundError:
            raise FileNotFoundError(
                "No se encontraron variables.pickle / modelo.tflearn. "
                "Ejecuta primero: python mainbot.py --train"
            )
        _ROUTER_LOCAL = RouterVivian(datos, red, palabras, tags)
    return _ROUTER_LOCAL


def reiniciar_nucleo_local() -> None:
    """Limpia el router cacheado (útil para pruebas o cambio de BD)."""
    global _ROUTER_LOCAL
    _ROUTER_LOCAL = None


def procesar_mensaje_local(user_id: int, username: str, texto: str) -> dict[str, Any]:
    """Núcleo de decisión desacoplado de Discord (y de cualquier plataforma).

    Acepta comandos con prefijo `!v` (se limpian antes de rutear) o texto libre,
    ya que en modo local/DM todo mensaje se considera dirigido a Vivian.
    Devuelve el dict del router: respuesta, intent, confianza, fuente,
    xp_ganado, xp, nivel, subio_nivel y usuario.
    """
    router = _obtener_router_local()
    limpio = extraer_texto(texto or "", prefijo=router.prefijo)
    if not limpio:
        limpio = "menu"
    return router.procesar(limpio, int(user_id), username=username)


def formatear_metadata(resultado: dict[str, Any]) -> str:
    """Línea técnica discreta para la consola local."""
    confianza = float(resultado.get("confianza", 0.0))
    porcentaje = int(round(max(0.0, min(1.0, confianza)) * 100))
    return (
        f"[Intent: {resultado.get('intent', 'desconocido')} | "
        f"Confianza: {porcentaje}% | "
        f"XP Total: {resultado.get('xp', 0)} | "
        f"Nivel: {resultado.get('nivel', 1)}]"
    )


def iniciar_modo_local(
    user_id: int = LOCAL_USER_ID,
    username: str = LOCAL_USERNAME,
) -> int:
    """Consola interactiva limpia para probar Vivian sin Discord ni internet."""
    print("=" * 64)
    print("💜 Vivian v2.0 — Modo local interactivo (sin Discord)")
    print("Escribe `!v menu` o conversación libre. Para salir: `salir` o `exit`.")
    print("=" * 64)

    try:
        router = _obtener_router_local()
    except FileNotFoundError as error:
        print(f"❌ {error}")
        return 1
    except ValueError as error:
        print(f"❌ {error}")
        return 1

    print(
        f"Modelo listo: {len(router.palabras)} palabras, "
        f"{len(router.tags)} intenciones | BD: {database.DB_PATH}\n"
    )

    while True:
        try:
            texto = input("Tú> ")
        except (EOFError, KeyboardInterrupt):
            print("\nVivian> ¡Hasta pronto! Cuídate mucho 💜")
            break

        texto = (texto or "").strip()
        if not texto:
            continue
        if texto.lower() in ("salir", "exit", "quit"):
            print("Vivian> ¡Hasta pronto! Cuídate mucho 💜")
            break

        try:
            resultado = procesar_mensaje_local(user_id, username, texto)
        except Exception as error:  # no romper la sesión local por un error
            print(f"⚠️ Error: {error}")
            continue

        print(f"Vivian> {resultado['respuesta']}")
        print(formatear_metadata(resultado))
        print()

    return 0


# ---------------------------------------------------------------------------
# Integración con Discord
# ---------------------------------------------------------------------------

def crear_cliente(router: RouterVivian, token: str, message_content: bool = True):
    import discord

    intents = discord.Intents.default()
    # Privileged intent: requiere activarlo en el Developer Portal.
    # Si está desactivado, solo se reciben DM y mensajes que mencionan al bot.
    intents.message_content = bool(message_content)
    cliente = discord.Client(intents=intents)
    cooldown = Cooldown(router.config["cooldown_seg"])
    prefijo = router.prefijo

    @cliente.event
    async def on_ready() -> None:
        print(f"✅ Vivian v2.0 conectada como {cliente.user}")

    @cliente.event
    async def on_message(mensaje) -> None:
        if cliente.user is None:
            return
        if mensaje.author.bot or mensaje.author.id == cliente.user.id:
            return

        es_dm = isinstance(mensaje.channel, discord.DMChannel)
        es_mencion = cliente.user in mensaje.mentions
        if not es_disparador(mensaje.content, es_dm=es_dm, es_mencion=es_mencion, prefijo=prefijo):
            return

        if not cooldown.permitido(mensaje.author.id):
            return

        texto = extraer_texto(mensaje.content, prefijo=prefijo, bot_id=cliente.user.id)
        if not texto:
            texto = "menu"

        username = getattr(mensaje.author, "display_name", None) or mensaje.author.name
        try:
            resultado = router.procesar(texto, mensaje.author.id, username=username)
            await mensaje.channel.send(resultado["respuesta"])
        except Exception as error:  # no tumbar el bot por un mensaje
            print(f"⚠️ Error procesando mensaje de {mensaje.author}: {error}")

    return cliente


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Vivian v2.0 — bot comunitario local")
    grupo = parser.add_mutually_exclusive_group()
    grupo.add_argument(
        "--train",
        action="store_true",
        help="Reentrenar el modelo local desde content.json y guardar artefactos",
    )
    grupo.add_argument(
        "--local",
        action="store_true",
        help="Iniciar consola interactiva local (sin Discord ni internet)",
    )
    args = parser.parse_args(argv)

    if args.train:
        datos = cargar_contenido()
        inicio = time.perf_counter()
        red, palabras, tags = entrenar_modelo(datos, verbose=True)
        duracion = time.perf_counter() - inicio
        print(
            f"✅ Modelo entrenado y guardado en {duracion:.2f}s "
            f"({len(palabras)} palabras, {len(tags)} intenciones, "
            f"arquitectura {red.dimensiones})"
        )
        print(f"   Artefactos: {PICKLE_PATH.name}, {MODEL_PATH.name}")
        return 0

    if args.local:
        return iniciar_modo_local()

    # --- Modo producción Discord ---
    try:
        from dotenv import load_dotenv
    except ImportError:
        print("❌ Falta python-dotenv. Ejecuta: pip install -r requirements.txt")
        return 1
    load_dotenv(BASE_DIR / ".env")
    datos = cargar_contenido()

    inicio = time.perf_counter()
    try:
        red, palabras, tags = cargar_modelo()
    except FileNotFoundError:
        print("❌ No se encontraron variables.pickle / modelo.tflearn.")
        print("   Ejecuta primero: python mainbot.py --train")
        return 1
    except ValueError as error:
        print(f"❌ {error}")
        return 1
    duracion_carga = time.perf_counter() - inicio
    print(f"✅ Modelo cargado en {duracion_carga:.3f}s ({len(palabras)} palabras, {len(tags)} intenciones)")

    etiquetas_actuales = {str(item.get("tag")) for item in datos.get("contenido", []) if item.get("tag")}
    faltantes = etiquetas_actuales - set(tags)
    if faltantes:
        print(
            "⚠️ content.json tiene intenciones sin entrenar: "
            f"{sorted(faltantes)}. Ejecuta: python mainbot.py --train"
        )

    database.inicializar_db()
    router = RouterVivian(datos, red, palabras, tags)

    token = (os.getenv("DISCORD_TOKEN") or "").strip()
    if not token:
        print("❌ Falta DISCORD_TOKEN en el archivo .env (guíate de .env.example).")
        return 1

    usar_message_content = (os.getenv("DISCORD_MESSAGE_CONTENT_INTENT", "true").strip().lower()
                            not in ("0", "false", "no", "off"))
    if not usar_message_content:
        print(
            "⚠️ Message Content Intent desactivado por configuración: Vivian solo leerá DM y "
            "menciones; el prefijo `!v` en servidores no funcionará."
        )

    cliente = crear_cliente(router, token, message_content=usar_message_content)
    try:
        cliente.run(token)
    except Exception as error:
        nombre_error = error.__class__.__name__
        if nombre_error == "LoginFailure":
            print("❌ Token de Discord inválido. Revisa DISCORD_TOKEN en .env.")
            return 1
        if nombre_error == "PrivilegedIntentsRequired":
            print("❌ Discord rechazó la conexión: falta habilitar el intent privilegiado Message Content Intent.")
            print("   1) Entra a https://discord.com/developers/applications → tu aplicación → Bot.")
            print("   2) En 'Privileged Gateway Intents' activa 'Message Content Intent' y guarda los cambios.")
            print("   3) Reinicia el bot con: python mainbot.py")
            print("   Alternativa sin intent: añade DISCORD_MESSAGE_CONTENT_INTENT=false a tu .env")
            print("   (solo funcionarán DM y menciones; el prefijo `!v` en servidores no leerá el texto).")
            return 1
        raise
    return 0


if __name__ == "__main__":
    sys.exit(main())
