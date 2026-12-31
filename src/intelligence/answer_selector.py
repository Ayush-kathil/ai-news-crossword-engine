"""Candidate scoring, deduplication, and topic-diverse selection."""

from __future__ import annotations

from collections import defaultdict

from src.core.schemas import CandidateAnswer, CreatorStrategy, NewsCategory


def score_candidate(candidate: CandidateAnswer, strategy: CreatorStrategy) -> float:
    """Score a candidate answer according to the active CreatorStrategy."""
    familiarity_alignment = 1.0 - abs(candidate.familiarity_score - strategy.target_familiarity)
    length_bonus = max(0.0, 1.0 - (len(candidate.answer) / 12.0)) * strategy.prefer_shorter_answers
    return (
        0.45 * candidate.confidence
        + 0.35 * familiarity_alignment
        + 0.20 * length_bonus
    )


def select_candidates(
    candidates: list[CandidateAnswer],
    strategy: CreatorStrategy,
) -> list[CandidateAnswer]:
    """Deduplicate, filter by confidence, and rank candidates with topic diversity.

    Does NOT impose an arbitrary 9-character upper cap; placement constraints are
    evaluated by the deterministic crossword grid solver.
    """
    best_by_answer: dict[str, CandidateAnswer] = {}
    for cand in candidates:
        if cand.confidence < strategy.min_confidence:
            continue
        existing = best_by_answer.get(cand.answer)
        if existing is None or score_candidate(cand, strategy) > score_candidate(existing, strategy):
            best_by_answer[cand.answer] = cand

    by_topic: dict[NewsCategory, list[CandidateAnswer]] = defaultdict(list)
    for cand in best_by_answer.values():
        by_topic[cand.topic].append(cand)

    for topic_list in by_topic.values():
        topic_list.sort(key=lambda c: score_candidate(c, strategy), reverse=True)

    # Interleave across topics (round-robin) so topic diversity is preserved while respecting score.
    ordered: list[CandidateAnswer] = []
    topics = sorted(by_topic.keys(), key=lambda t: t.value)
    idx = 0
    while True:
        added = False
        for topic in topics:
            if idx < len(by_topic[topic]):
                ordered.append(by_topic[topic][idx])
                added = True
        if not added:
            break
        idx += 1

    return ordered
