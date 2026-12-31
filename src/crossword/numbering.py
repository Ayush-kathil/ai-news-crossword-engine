"""Standard top-to-bottom, left-to-right crossword numbering."""

from __future__ import annotations

from src.core.schemas import CreatorClueEntry, Direction
from src.crossword.intersection_manager import PlacedWord


def compute_expected_numbers(
    placements: list[PlacedWord],
) -> dict[tuple[int, int, Direction], int]:
    """Assign standard crossword numbers by scanning top-to-bottom, left-to-right."""
    start_positions = sorted({(p.row, p.col) for p in placements})
    pos_to_num = {pos: idx for idx, pos in enumerate(start_positions, start=1)}
    return {
        (p.row, p.col, p.direction): pos_to_num[(p.row, p.col)]
        for p in placements
    }


def assign_crossword_numbers(placements: list[PlacedWord]) -> list[CreatorClueEntry]:
    """Convert placed words into numbered CreatorClueEntry objects sorted by number & direction."""
    num_map = compute_expected_numbers(placements)
    entries: list[CreatorClueEntry] = []

    for p in placements:
        num = num_map[(p.row, p.col, p.direction)]
        dir_suffix = "A" if p.direction == Direction.ACROSS else "D"
        entries.append(
            CreatorClueEntry(
                clue_id=f"{num}{dir_suffix}",
                number=num,
                direction=p.direction,
                row=p.row,
                col=p.col,
                answer=p.answer,
                clue=p.candidate.proposed_clue,
                topic=p.candidate.topic,
                article_id=p.candidate.article_id,
                source_url=p.candidate.source_url,
                published_at=p.candidate.published_at,
                evidence_passage=p.candidate.evidence_passage,
                estimated_difficulty=p.candidate.estimated_difficulty,
                familiarity_score=p.candidate.familiarity_score,
            )
        )

    entries.sort(key=lambda e: (e.number, 0 if e.direction == Direction.ACROSS else 1))
    return entries
