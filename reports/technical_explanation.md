# Technical Overview: AI News Crossword Engine

## What the System Does
The AI News Crossword Engine is an autonomous, self-improving agentic pipeline that generates daily 9×9 news-grounded crossword puzzles, evaluates them using three fixed player personas with distinct news-access policies, and adapts its puzzle-creation strategy across five training rounds to target a 5–6 solved-word difficulty band.

## How the Creator Generates Puzzles
1. **News Ingestion:** `NewsCollector` fetches RSS feeds, normalizes timestamps to UTC, extracts accessible article text (respecting `robots.txt` and paywalls), validates publication dates, deduplicates, and caches articles by `YYYY-MM-DD`.
2. **Grounded Extraction:** `EntityExtractor` and `ClueGenerator` extract uppercase `A–Z` candidate answers (`len >= 3`) and clues, while `validate_candidate_evidence()` rejects any candidate lacking verbatim/token-supported article evidence or leaking the answer.
3. **Deterministic Grid Construction:** `ConstraintSolver` places exactly 8 connected words onto a 9×9 grid using MRV-guided backtracking, forward checking, and transposition caching. `validate_puzzle()` verifies all structural, intersection, connectivity, and standard numbering invariants.

## How the Three Players Behave Differently
All three personas are stateless across puzzles and receive only `PlayerPuzzleView` (no answers, evidence, or strategy) plus a filtered `PlayerNewsContext`:
- **Sports Fan:** Reads full `sports` articles and headlines elsewhere; gives up after **3** consecutive misses.
- **Entertainment Fan:** Reads full `entertainment` articles and headlines elsewhere; gives up after **4** consecutive misses.
- **Current Affairs Fan:** Reads full `politics`, `business`, and `technology` articles and headlines elsewhere; gives up after **6** consecutive misses.

Python deterministically checks each guess via a single-shot `AnswerVerifier` and resets consecutive misses on a correct guess.

## How Learning Occurs Between Rounds
After each training round, `PerformanceTracker` and `DifficultyAnalyzer` compute per-persona solve counts, clue miss rates, disparity, and give-up events without accessing the answer key. `AdaptiveOptimizer` compares average solve count against the `[5.0, 6.0]` target band and applies bounded (`<= 0.10`) adjustments to `target_familiarity`, `clue_specificity`, `clue_complexity`, `topic_balance_weight`, `prefer_shorter_answers`, and `min_confidence`. Every round's before/after strategy and rationale are logged in `outputs/training/improvement_log.json`. During the 3-day final evaluation, the learned strategy is frozen and no optimizer updates occur.

## Verification Evidence & Honest Limitations
- **Verified:** All 39 automated unit, security, and integration tests pass using deterministic mock LLM responses and synthetic/cached news (`CliRunner` for CLI commands, `httpx.MockTransport` for HTTP retries/redaction). Live RSS ingestion fetched `317` real items across all 6 categories and cached `101` validated articles for `2026-12-30`.
- **Unverified / Blocked:** Live LLM API calls were not executed because no API credentials were configured in `.env`. External submission JSON export (`outputs/final/final-{1,2,3}.json`) and `check_puzzle.py` validation remain blocked until `sample_puzzle.json` and `check_puzzle.py` are provided.
- **Key Trade-offs:** Deterministic CSP grid construction was chosen over LLM grid generation to guarantee mathematical validity; a bounded heuristic optimizer was chosen over free-form prompt rewriting for auditability across 5 rounds.
