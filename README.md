# 💜 Vivian v2.0 — Bot comunitario local

**Vivian** es un bot conversacional y de comunidad **100 % local** (sin LLMs externos ni API keys de IA) diseñado para comunidades creativas, creadores de contenido y marcas. Funciona en **Discord** y también en una **consola local interactiva** para probar toda su lógica sin internet.

Combina un **router híbrido determinista**, una **red neuronal MLP en NumPy puro**, **SQLite nativo** y **discord.py** para ofrecer respuestas rápidas, onboarding de creadores, dinámicas comunitarias, ranking con XP y métricas de uso.

## ✨ Características principales

- ⚡ **Arranque rápido (~0.18 s):** carga directa del modelo local guardado, sin TensorFlow.
- 🧠 **Router híbrido:** crisis → comandos → onboarding → modelo MLP local (umbral 0.65) → fallback amigable.
- 🛡️ **Soporte de crisis con prioridad:** respuestas empáticas con recursos de ayuda ante palabras clave sensibles.
- 💾 **Memoria en SQLite:** usuarios, XP/niveles, rol creativo, dinámicas activas, ranking e historial de interacciones.
- 🎓 **Onboarding de creadores:** presenta tu rol creativo, recibe XP bonus y desbloquea tu perfil comunitario.
- 🎯 **Dinámicas y gamificación:** retos, encuestas y trivias; +10 XP por interacción, +50 XP al completar onboarding.
- 🖥️ **Modo local sin Discord ni internet:** ideal para probar comandos y conversación libre desde la terminal.
- 🔌 **Núcleo desacoplado:** `procesar_mensaje_local()` permite reutilizar a Vivian en Telegram, WhatsApp Cloud API, Messenger u otras plataformas.

## 🏗️ Arquitectura

```
Mensaje → Filtro (prefijo !v / mención / DM · anti-bots · cooldown 3 s)
        → 1. Crisis (palabras clave)
        → 2. Comando determinista (!v menu, perfil, reto, ranking...)
        → 3. Onboarding en SQLite
        → 4. Red neuronal MLP local (bag-of-words 100-100-softmax)
        → 5. Fallback con sugerencias
        → Respuesta + XP/nivel + registro en interacciones_log
```

Componentes: `mainbot.py` (núcleo, router, MLP NumPy y adaptador Discord), `database.py` (SQLite), `content.json` (intenciones, comandos y configuración), `chat_local.py` (consola local), `db.sqlite3` (datos locales, no versionado).

## 🚀 Inicio rápido

Requisitos: Python 3.12+ (compatible con 3.10/3.11).

```bash
cd IAVivian
pip install -r requirements.txt
```

### 1. Probar en modo local (sin Discord ni internet)

```bash
python mainbot.py --local
# o bien
python chat_local.py
```

Prueba `!v menu`, `!v perfil`, `!v reto`, `!v ranking`, `!v lument` o conversación libre. Cada respuesta muestra su metadata: `[Intent: ... | Confianza: XX% | XP Total: XX | Nivel: X]`. Sale con `salir` o `exit`.

### 2. Reentrenar el modelo local

```bash
python mainbot.py --train
```

Regenera `variables.pickle` y `modelo.tflearn` a partir de `content.json` (~3 s).

### 3. Ejecutar en Discord (producción)

Crea `IAVivian/.env` a partir de `IAVivian/.env.example`:

```env
DISCORD_TOKEN=tu_token_de_discord_aqui
```

Activa **Message Content Intent** en el Discord Developer Portal y ejecuta:

```bash
python mainbot.py
```

Vivian responde a mensajes con prefijo `!v`, menciones a `@Vivian` y mensajes directos (DM), con cooldown anti-spam de 3 s por usuario.

## 🧭 Comandos disponibles

| Comando | Acción |
| :--- | :--- |
| `!v menu` / `!v ayuda` | Muestra el menú de comandos. |
| `!v empezar` | Inicia el onboarding de creador. |
| `!v perfil` | Nivel, XP, rol creativo y mensajes totales. |
| `!v reto` | Lista los retos y dinámicas activas. |
| `!v ranking` | Top de la comunidad por XP. |
| `!v reglas` | Normas de convivencia. |
| `!v afiliados` | Información del programa de afiliados. |
| `!v lument` | Información de Lument. |

## 📁 Estructura del repositorio

```
Vivian/
├── README.md              # Esta descripción general
└── IAVivian/
    ├── mainbot.py         # Núcleo, router híbrido, MLP y Discord
    ├── chat_local.py      # Atajo para modo local
    ├── database.py        # SQLite nativo (XP, nivel, dinámicas, log)
    ├── content.json       # Intenciones, comandos y configuración
    ├── test_vivian_logic.py
    ├── test_local_mode.py
    ├── requirements.txt
    ├── .env.example
    └── README.md          # Documentación técnica completa
```

## 🧪 Pruebas

```bash
cd IAVivian
python test_vivian_logic.py   # 51/51 checks
python test_local_mode.py     # 20/20 checks
```

## 🔐 Seguridad

- `.env` contiene el token de Discord y **nunca se versiona** (está en `.gitignore`).
- `db.sqlite3` es local y tampoco se sube al repositorio.

## 📚 Documentación técnica

Para arquitectura detallada, esquema de base de datos, guía de integración con Telegram, WhatsApp Cloud API / Messenger webhooks y expansión futura con Ollama local, consulta [`IAVivian/README.md`](IAVivian/README.md).
