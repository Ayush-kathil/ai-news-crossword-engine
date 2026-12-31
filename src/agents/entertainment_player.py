"""Fixed Entertainment Fan persona (full entertainment articles; 4 consecutive misses)."""

from __future__ import annotations

from src.agents.base_player import BasePlayer
from src.core.schemas import PersonaType


class EntertainmentFanPlayer(BasePlayer):
    """Persona 2: Reads full entertainment articles, headlines elsewhere; gives up after 4 misses."""

    persona_type = PersonaType.ENTERTAINMENT_FAN
