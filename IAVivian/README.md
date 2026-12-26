# 💜 Vivian v2.0 — Bot comunitario local

Vivian es un bot conversacional y de comunidad **100 % local** (sin LLMs externos ni API keys de IA) pensado para comunidades creativas y marcas. Combina un **router híbrido determinista**, una **red neuronal MLP en NumPy puro**, **SQLite nativo** y **discord.py** para ofrecer respuestas rápidas, onboarding de creadores, dinámicas activas, ranking con XP y métricas de uso.

- ⚡ Arranque en **~0.18 s** (carga directa de artefactos locales, sin TensorFlow).
- 🧠 Clasificación de intenciones con umbral de confianza (`0.65`) y `fallback` amigable.
- 🛡️ Prioridad de seguridad: detección de crisis con recursos de ayuda.
- 💾 Memoria persistente en `db.sqlite3` (usuarios, XP/niveles, dinámicas, interacciones).
- 🖥️ Modo local interactivo sin Discord ni internet para probar todo en consola.

---

## 🏗️ Arquitectura del sistema

### Flujo de decisión (Router Híbrido)

```
Mensaje entrante
   │
   ├─ Discord: filtro → ignora bots · solo prefijo `!v`, mención o DM · cooldown 3 s
   ▼
1. Crisis (palabras clave sensibles en content.json) ──► soporte_crisis (prioridad máxima)
2. Comando determinista (`!v menu`, `perfil`, `reto`, `ranking`, `reglas`, `afiliados`, `lument`, `empezar`)
3. Onboarding en curso (estado en SQLite) ──► guarda rol creativo · +50 XP bonus · completa paso 2
4. Clasificador local MLP NumPy (bag-of-words 100-100-softmax) ──► si confianza ≥ 0.65
5. Fallback amigable con sugerencias de comandos
   │
   ▼
Respuesta + XP/nivel automático + registro en `interacciones_log`
```

### Componentes

| Componente | Archivo | Descripción |
| :--- | :--- | :--- |
| Bot y router | `mainbot.py` | Núcleo de decisión, MLP NumPy, router híbrido, integración Discord y modo local. |
| Núcleo desacoplado | `procesar_mensaje_local(user_id, username, texto)` | Función limpia para usar Vivian desde cualquier plataforma (CLI, Telegram, webhooks, etc.). |
| Base de datos | `database.py` | `sqlite3` nativo: inicialización automática, XP/niveles, onboarding, ranking, dinámicas, log. |
| Diccionario | `content.json` | `config`, `fallback`, `comandos`, `palabras_crisis` y 16 intenciones con patrones y respuestas. |
| Modelo entrenado | `variables.pickle` + `modelo.tflearn` | Vocabulario/bolsa de palabras y pesos del MLP entrenado localmente. |
| Consola local | `chat_local.py` | Atajo equivalente a `python mainbot.py --local`. |
| Pruebas | `test_vivian_logic.py`, `test_local_mode.py` | Verificación sin conexión a Discord. |

### Red neuronal local (NumPy puro)

- **Entrada:** vector bag-of-words binario sobre el vocabulario normalizado de `content.json` (minúsculas, sin acentos).
- **Arquitectura:** `entrada → 100 ReLU → 100 ReLU → softmax` (equivalente al diseño original de tflearn).
- **Entrenamiento:** Adam full-batch desde cero con `python mainbot.py --train` (~3.2 s, 100 % de exactitud en entrenamiento).
- **Inferencia:** `modelo.predict_proba`, se toma `argmax`; si la probabilidad < `umbral_confianza` (0.65) o no hay tokens conocidos → `fallback`.
- **Por qué NumPy y no tflearn/TensorFlow:** tflearn/TF1 no es compatible con Python 3.12 y su importación supera los 2 s. NumPy permite arranque en **0.18 s** y mantiene el formato de `variables.pickle` `(palabras, tags, entrenamiento, salida)`. Los pesos se guardan en el archivo `modelo.tflearn` (formato `vivian-numpy-mlp-v1`). Los antiguos `modelo.tflearn.index/.meta/.data-*` son legado obsoleto y no se usan.

### Base de datos SQLite

Tablas creadas automáticamente por `database.py` en `db.sqlite3` (ruta configurable con `VIVIAN_DB_PATH`):

| Tabla | Columnas principales | Uso |
| :--- | :--- | :--- |
| `usuarios` | `user_id` PK, `username`, `xp`, `nivel`, `rol_creador`, `onboarding_paso`, `mensajes_totales`, `ultima_actividad` | Perfil, onboarding, XP y ranking. |
| `dinamicas` | `id`, `titulo`, `descripcion`, `tipo` (`reto`/`encuesta`/`trivia`), `activa`, `creada_en` | Retos y dinámicas activas (3 semillas iniciales). |
| `interacciones_log` | `id`, `user_id`, `intent_detectado`, `confianza`, `timestamp` | Métricas de uso y auditoría de decisiones. |

**XP y niveles automáticos:** +10 XP por interacción válida, +50 XP bonus al completar onboarding, `nivel = 1 + xp // 100`. Cada mensaje procesado actualiza `xp`, `nivel`, `mensajes_totales`, `ultima_actividad` y registra su intención/confianza en `interacciones_log`.

### Estructura del proyecto

```
IAVivian/
├── mainbot.py              # Núcleo + router híbrido + Discord + modo local
├── chat_local.py           # Atajo para `python mainbot.py --local`
├── database.py             # Módulo SQLite nativo (tablas y helpers)
├── content.json            # Configuración, comandos, crisis e intenciones
├── variables.pickle        # Vocabulario + matrices generadas en --train
├── modelo.tflearn          # Pesos del MLP NumPy generados en --train
├── db.sqlite3              # Base de datos local (ignorada por git)
├── test_vivian_logic.py    # Pruebas de lógica (51 checks)
├── test_local_mode.py      # Pruebas de consola local (20 checks)
├── .env                    # DISCORD_TOKEN real (NO versionar)
├── .env.example            # Plantilla de variables de entorno
├── .gitignore
├── requirements.txt
└── README.md
```

---

## 🚀 Instalación

Requisitos: **Python 3.12+** (funciona con 3.10/3.11). El modo local no requiere internet.

```bash
cd IAVivian
pip install -r requirements.txt
```

`requirements.txt` incluye `discord.py`, `python-dotenv` y `numpy`. El modo local no importa `discord.py` ni `python-dotenv`.

Para el modo Discord, crea tu `.env` a partir de la plantilla:

```bash
cp .env.example .env
```

```env
DISCORD_TOKEN=tu_token_de_discord_aqui
```

---

## ▶️ Modos de ejecución

### 1) Modo prueba local sin internet

```bash
python mainbot.py --local
# o bien
python chat_local.py
```

Consola interactiva limpia: escribe comandos con `!v` (`!v menu`, `!v perfil`, `!v reto`, `!v ranking`, `!v lument`) o conversación libre. Cada respuesta muestra su metadata técnica discreta:

```
Tú> !v menu
Vivian> Esto es lo que puedo hacer por ti 💜
`!v menu` · ver este menú
...
[Intent: menu_ayuda | Confianza: 100% | XP Total: 10 | Nivel: 1]
```

- **Salir:** escribe `salir`, `exit` o `quit` (también `Ctrl+C`).
- **Sin internet, sin token y sin `discord.py`:** usa el usuario local `user_id=1` / `Usuario Local` y guarda XP en `db.sqlite3`.
- **No hay cooldown** en modo local (es una sesión de pruebas; el cooldown de 3 s aplica al adaptador Discord).
- Para aislar las pruebas sin tocar tu BD real: define `VIVIAN_DB_PATH` (por ejemplo `VIVIAN_DB_PATH=test.sqlite3`).

### 2) Modo reentrenamiento

```bash
python mainbot.py --train
```

Reconstruye `variables.pickle` y `modelo.tflearn` desde `content.json`. Ejecútalo **solo cuando edites `content.json`** (nuevas intenciones, patrones o respuestas). Salida esperada:

```
🧠 Entrenando red local: 196 palabras, 16 intenciones, 169 patrones...
✅ Modelo entrenado y guardado en ~3.2s (arquitectura [196, 100, 100, 16])
   Artefactos: variables.pickle, modelo.tflearn
```

Si arrancas sin `--train` y `content.json` tiene etiquetas nuevas sin entrenar, Vivian te avisará.

### 3) Modo producción Discord

1. Asegúrate de tener `DISCORD_TOKEN` en `.env`.
2. En el **Discord Developer Portal** → tu aplicación → *Bot* → activa **Message Content Intent**.
3. Invita el bot con scopes `bot` (permisos: *Send Messages*, *Read Message History*).
4. Ejecuta:

```bash
python mainbot.py
```

Comportamiento en Discord:

- **Ignora** mensajes de otros bots y los propios.
- **Responde únicamente** si: a) el mensaje empieza con el prefijo `!v` (`!v menu`, `!v perfil`, `!v reto`…), b) mencionan a `@Vivian`, o c) escriben por **DM**.
- Aplica **cooldown anti-spam de 3 segundos por usuario**.
- Muestra en consola el tiempo de carga del modelo y registra errores de mensajes sin tumbar el bot.

> ⚠️ **Seguridad:** `.env` está en `.gitignore` y el token ya no vive en el código. Si el token estuvo expuesto antes, **rótalo** en el Developer Portal y actualiza `.env`.

---

## 🧭 Comandos e intenciones

| Comando | Intención | Respuesta |
| :--- | :--- | :--- |
| `!v menu` / `!v ayuda` | `menu_ayuda` | Menú de comandos disponibles. |
| `!v empezar` / `!v onboarding` | `onboarding_inicio` | Inicia onboarding en 2 pasos (pide rol creativo). |
| `!v perfil` / `!v puntos` | `perfil` | Perfil dinámico: nivel, XP, rol creativo, mensajes y estado de onboarding. |
| `!v reto` / `!v retos` | `retos_semanales` | Lista dinámicas activas desde `dinamicas` (retos, encuestas, trivia). |
| `!v ranking` / `!v top` | `ranking_comunidad` | Top 5 de la comunidad por XP. |
| `!v reglas` | `reglas` | Normas de convivencia. |
| `!v afiliados` | `afiliados_info` | Información del programa de afiliados. |
| `!v lument` | `lument_info` | Información de la marca Lument. |
| `!v bienvenida` | `bienvenida` | Mensaje de bienvenida a la comunidad. |

Intenciones adicionales por conversación libre (modelo local): `saludo`, `soporte_crisis`, `apoyo_emocional`, `agradecimiento`, `afirmativo`, `negativo`, `despedida` y `fallback`.

Las palabras clave de crisis (`palabras_crisis` en `content.json`) tienen **prioridad absoluta** sobre comandos y modelo, y responden con un mensaje empático y recursos de ayuda.

---

## 🗂️ `content.json`: cómo extender Vivian

```json
{
  "config": {
    "prefijo": "!v",
    "umbral_confianza": 0.65,
    "cooldown_seg": 3,
    "xp_por_mensaje": 10,
    "xp_onboarding": 50,
    "xp_por_nivel": 100
  },
  "fallback": { "respuestas": ["..."] },
  "comandos": { "menu": "menu_ayuda", "...": "..." },
  "palabras_crisis": ["..."],
  "contenido": [
    {
      "tag": "saludo",
      "categoria": "conversacion",
      "patrones": ["hola", "buenas tardes"],
      "respuestas": ["¡Hola! Soy Vivian 💜"]
    }
  ]
}
```

Para añadir una intención nueva: agrega un objeto en `contenido` con `tag` único, varios `patrones` (sin duplicados entre tags) y al menos una `respuesta`; opcionalmente mapea un comando en `comandos`. Después ejecuta `python mainbot.py --train`. Las respuestas dinámicas (`perfil`, `retos_semanales`, `ranking_comunidad`) se generan desde SQLite.

---

## 🧪 Pruebas

```bash
python test_vivian_logic.py   # 51/51 checks: contenido, disparadores, cooldown, router, XP, DB
python test_local_mode.py     # 20/20 checks: consola --local, chat_local.py, núcleo sin discord.py
```

- `test_vivian_logic.py` usa una base temporal y valida el esquema SQLite, clasificación de 5 frases, crisis, comandos, fallback, onboarding, XP/nivel, ranking e `interacciones_log`.
- `test_local_mode.py` lanza procesos reales con `--local` y `chat_local.py`, verifica respuestas, metadata `[Intent | Confianza | XP Total | Nivel]`, persistencia de XP y que `discord` no se importe en modo local.

---

## 🔌 Guía de arquitectura para conectar el núcleo a otras plataformas

El núcleo está desacoplado de Discord en `mainbot.py`:

```python
import mainbot

resultado = mainbot.procesar_mensaje_local(
    user_id=12345,          # ID numérico/estable del usuario en tu plataforma
    username="CreadoraPro",
    texto="!v lument",      # acepta prefijo `!v` o texto libre
)
# resultado = {
#   "respuesta": "Lument es una marca ...",
#   "intent": "lument_info",
#   "confianza": 1.0,
#   "fuente": "comando",
#   "xp_ganado": 10,
#   "xp": 10,
#   "nivel": 1,
#   "subio_nivel": False,
#   "usuario": {...}
# }
print(resultado["respuesta"])
print(mainbot.formatear_metadata(resultado))
```

Reglas recomendadas para cualquier adaptador:

1. Ignorar mensajes de bots y mensajes propios.
2. Aplicar el filtro de disparo de tu plataforma (en Telegram basta con DM, mención o comando) antes de llamar al núcleo.
3. Reutilizar `mainbot.Cooldown(3)` por usuario para el anti-spam.
4. Usar un `user_id` estable por plataforma (Telegram `user.id`, WhatsApp `wa_id`, Messenger `sender.id`).
5. Si necesitas aislar datos por plataforma, configura `VIVIAN_DB_PATH` o añade una columna de plataforma a `usuarios`/`interacciones_log`.
6. El núcleo no importa `discord.py` en modo local; puedes instalar solo `numpy` para plataformas distintas de Discord.

### Ejemplo: Telegram (`python-telegram-bot`)

```bash
pip install python-telegram-bot
```

```python
import mainbot
from telegram import Update
from telegram.ext import Application, CommandHandler, MessageHandler, filters, ContextTypes

cooldown = mainbot.Cooldown(3)

async def responder(update: Update, context: ContextTypes.DEFAULT_TYPE) -> None:
    usuario = update.effective_user
    if not cooldown.permitido(usuario.id):
        return
    resultado = mainbot.procesar_mensaje_local(
        user_id=usuario.id,
        username=usuario.username or usuario.first_name,
        texto=update.message.text or "",
    )
    await update.message.reply_text(resultado["respuesta"])

app = Application.builder().token("TU_TELEGRAM_BOT_TOKEN").build()
app.add_handler(MessageHandler(filters.TEXT & ~filters.COMMAND, responder))
app.run_polling()
```

Para comandos nativos de Telegram (`/menu`, `/perfil`), tradúcelos a `!v menu`, `!v perfil` antes de llamar a `procesar_mensaje_local` o registra `CommandHandler`.

### Ejemplo: WhatsApp Cloud API / Messenger (Webhooks)

Ambas plataformas usan el mismo patrón: verificas el webhook, extraes remitente + texto, llamas al núcleo local, respondes por la Graph API y guardas el mensaje en `db.sqlite3` vía `procesar_mensaje_local`. Requiere exponer un endpoint HTTPS (por ejemplo con FastAPI + un túnel en desarrollo).

```bash
pip install fastapi uvicorn httpx
```

```python
# webhook_meta.py (esquema simplificado)
import os
import httpx
from fastapi import FastAPI, Request, Response, Query

import mainbot

app = FastAPI()
VERIFY_TOKEN = os.getenv("META_VERIFY_TOKEN", "cambia_esto")

@app.get("/webhook")
async def verificar(
    hub_mode: str = Query(alias="hub.mode"),
    hub_verify_token: str = Query(alias="hub.verify_token"),
    hub_challenge: str = Query(alias="hub.challenge"),
):
    if hub_mode == "subscribe" and hub_verify_token == VERIFY_TOKEN:
        return Response(content=hub_challenge, media_type="text/plain")
    return Response(status_code=403)

@app.post("/webhook")
async def recibir(request: Request):
    payload = await request.json()

    # WhatsApp Cloud API
    for entry in payload.get("entry", []):
        for change in entry.get("changes", []):
            value = change.get("value", {})
            for msg in value.get("messages", []):
                if msg.get("type") != "text":
                    continue
                remitente = msg["from"]                 # wa_id
                texto = msg["text"]["body"]
                resultado = mainbot.procesar_mensaje_local(int(remitente[-9:]), remitente, texto)
                async with httpx.AsyncClient() as client:
                    await client.post(
                        f"https://graph.facebook.com/v20.0/{value['metadata']['phone_number_id']}/messages",
                        headers={"Authorization": f"Bearer {os.environ['WHATSAPP_TOKEN']}"},
                        json={
                            "messaging_product": "whatsapp",
                            "to": remitente,
                            "type": "text",
                            "text": {"body": resultado["respuesta"]},
                        },
                    )

    # Messenger (mismo endpoint; eventos messaging)
    if payload.get("object") == "page":
        for entry in payload.get("entry", []):
            for event in entry.get("messaging", []):
                if "message" not in event or event["message"].get("is_echo"):
                    continue
                remitente = event["sender"]["id"]
                texto = event["message"].get("text", "")
                resultado = mainbot.procesar_mensaje_local(int(remitente), remitente, texto)
                async with httpx.AsyncClient() as client:
                    await client.post(
                        "https://graph.facebook.com/v20.0/me/messages",
                        params={"access_token": os.environ["META_PAGE_TOKEN"]},
                        json={"recipient": {"id": remitente}, "message": {"text": resultado["respuesta"]}},
                    )

    return {"status": "ok"}
```

Consideraciones para webhooks:

- Valida la firma `X-Hub-Signature-256` con el App Secret en producción.
- Responde `200 OK` rápido y procesa en segundo plano si la latencia importa.
- Usa un `user_id` numérico estable (los IDs de WhatsApp son cadenas largas; normaliza o agrega columna `plataforma` + `user_id` TEXT).
- Respeta las ventanas de mensajería (24 h en WhatsApp, políticas de Messenger) enviando respuestas oportunas.

### Futura expansión: modelos locales (Ollama)

El router híbrido puede usar Ollama **solo como último recurso** (cuando el MLP no alcance el umbral o para preguntas abiertas), sin depender de la nube:

```python
import json
import urllib.request

def consultar_ollama(texto: str, modelo: str = "llama3.2", timeout: int = 20) -> str | None:
    try:
        peticion = urllib.request.Request(
            "http://localhost:11434/api/generate",
            data=json.dumps({
                "model": modelo,
                "prompt": (
                    "Eres Vivian, asistente de una comunidad creativa. "
                    "Responde breve, en español y con empatía: " + texto
                ),
                "stream": False,
            }).encode("utf-8"),
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(peticion, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8")).get("response")
    except Exception:
        return None
```

Punto de integración sugerido en `RouterVivian.procesar`: antes de devolver `random.choice(self.respuestas_fallback)`, si una variable de entorno como `VIVIAN_OLLAMA=1` está activa, intenta `consultar_ollama(texto)`; si responde, úsalo y registra la interacción con `intent_detectado="ollama_local"` y `confianza` estimada. Mantén crisis, comandos y onboarding como capas deterministas **antes** del modelo para no comprometer seguridad ni consistencia.

---

## 🛠️ Solución de problemas

| Síntoma | Causa / solución |
| :--- | :--- |
| `No se encontraron variables.pickle / modelo.tflearn` | Ejecuta `python mainbot.py --train`. |
| `Falta DISCORD_TOKEN en el archivo .env` | Crea `.env` desde `.env.example` y coloca el token; solo aplica al modo Discord. |
| `discord.errors.PrivilegedIntentsRequired: Shard ID None is requesting privileged intents...` | Falta activar **Message Content Intent**: entra a https://discord.com/developers/applications → tu app → **Bot** → *Privileged Gateway Intents* → activa **Message Content Intent** → guarda y reinicia `python mainbot.py`. Alternativa temporal sin intent: `DISCORD_MESSAGE_CONTENT_INTENT=false` en `.env` (solo DM y menciones; `!v` en servidores no leerá el texto). |
| El bot no responde en Discord a `!v menu` | Activa **Message Content Intent** en Discord Developer Portal e invita el bot con permisos de leer/enviar mensajes. |
| Warning de intenciones sin entrenar | Editaste `content.json`; ejecuta `python mainbot.py --train`. |
| Consola Windows con caracteres raros | `mainbot.py` y las pruebas reconfiguran stdout a UTF-8; ejecuta con `PYTHONUTF8=1` si usas otra terminal. |
| Quieres no contaminar tu BD real en pruebas | Define `VIVIAN_DB_PATH=ruta\test.sqlite3` antes de ejecutar. |

---

## 🗺️ Próximos pasos sugeridos

1. Validar en un servidor Discord real los comandos, onboarding, menciones y DM (latencia < 1 s).
2. Administrar dinámicas y retos desde SQLite (`database.crear_dinamica`) o un panel/CLI dedicado.
3. Añadir adaptadores oficiales de Telegram y WhatsApp/Messenger sobre `procesar_mensaje_local`.
4. Evaluar Ollama local como complemento opcional de conversación abierta, manteniendo el router determinista para seguridad y comandos.
