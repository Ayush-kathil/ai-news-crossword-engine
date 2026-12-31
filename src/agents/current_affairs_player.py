"""Fixed Current Affairs Fan persona (politics/business/tech; 6 consecutive misses)."""

from __future__ import annotations

from src.agents.base_player import BasePlayer
from src.core.schemas import PersonaType


class CurrentAffairsFanPlayer(BasePlayer):
    """Persona 3: Reads full politics/business/tech articles, headlines elsewhere; 6 misses."""

    persona_type = PersonaType.CURRENT_AFFAIRS_FAN
