"""Fixed Sports Fan persona (full sports articles; 3 consecutive misses)."""

from __future__ import annotations

from src.agents.base_player import BasePlayer
from src.core.schemas import PersonaType


class SportsFanPlayer(BasePlayer):
    """Persona 1: Reads full sports articles, headlines elsewhere; gives up after 3 misses."""

    persona_type = PersonaType.SPORTS_FAN
