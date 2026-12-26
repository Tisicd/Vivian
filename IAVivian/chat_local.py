"""Lanzador corto para el modo local interactivo de Vivian v2.0.

Uso:
    python chat_local.py

Equivale a `python mainbot.py --local`. No requiere Discord, token ni internet.
"""

from __future__ import annotations

import sys

import mainbot


def main() -> int:
    return mainbot.iniciar_modo_local()


if __name__ == "__main__":
    sys.exit(main())
