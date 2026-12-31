# Engineering Design Decisions

## 1. Deterministic CSP/Backtracking for Grid Construction
- **Decision:** Construct every 9×9, 8-word connected crossword using a deterministic backtracking Constraint Satisfaction Problem (CSP) solver (`src/crossword/constraint_solver.py`) with MRV ordering, forward checking, $O(\text{occupied\_cells})$ intersecting move generation, and state transposition caching (`visited_states`).
- **Why:** LLMs frequently hallucinate grid coordinates, violate 9×9 bounds, produce conflicting crossing letters, or create disconnected islands. A deterministic solver guarantees mathematical validity, enforces perpendicular non-adjacency rules, and produces identical grids for identical `(candidates, seed)` inputs.
- **Rejected Alternative:** Prompting an LLM to output an ASCII/JSON 9×9 grid and repairing errors post-hoc. Rejected because repair loops are non-deterministic, slow, and frequently fail connectivity invariants.

## 2. LLM Role Scoped to Language Understanding & Reasoning
- **Decision:** Use `LLMClient` (`src/core/llm_client.py`) strictly for candidate entity extraction, clue refinement, and persona clue guessing—never for grid layout or rule enforcement.
- **Why:** Language tasks benefit from semantic synthesis, while `evidence_validator.py` deterministically verifies that every extracted answer and evidence passage appears in the source article and that clues do not leak the answer.

## 3. No Arbitrary Answer-Length Cap at Extraction Time
- **Decision:** `CandidateAnswer` accepts any uppercase `A–Z` word of length `>= 3` during news extraction (`src/intelligence/`). Physical `<= 9` grid-fit filtering happens only in `ConstraintSolver.solve()` (`src/crossword/`).
- **Why:** Decouples news understanding from grid geometry so extraction remains reusable and candidates are rejected only when they cannot satisfy actual placement constraints.

## 4. Creator vs. Player DTO Separation & Single-Shot Verification
- **Decision:** `CreatorPuzzleRecord` holds answers, evidence passages, source URLs, and `CreatorStrategy`. `to_player_view()` projects to `PlayerPuzzleView`, which physically omits all sensitive fields. `AnswerVerifier.verify_once()` allows at most one check per clue per session.
- **Why:** Prevents prompt injection or accidental serialization leaks from exposing answers or strategy parameters, and prevents an LLM from probing the verifier repeatedly as an oracle.
- **Rejected Alternative:** Passing `CreatorPuzzleRecord` to players with instructions to "ignore the answer field." Rejected because prompt-level instructions are not security boundaries.

## 5. Persona-Specific News Access
- **Decision:** `InformationAccessFilter` partitions `NewsArticle` objects into `full_articles` (allowed categories) and `headlines_only` (`HeadlineItem` without body text) per `PERSONA_POLICIES`, while `BasePlayer` enforces consecutive-miss thresholds (`3`, `4`, `6`) in Python.
- **Why:** Ensures persona behaviour is fixed and auditable across all five training rounds and three evaluation days.

## 6. Bounded, Explainable Adaptive Optimizer
- **Decision:** `AdaptiveOptimizer` (`src/learning/adaptive_optimizer.py`) adjusts `CreatorStrategy` parameters using bounded proportional steps (`MAX_STEP = 0.10`, clamped to `STRATEGY_BOUNDS`) from `RoundPerformanceReport` and `DifficultyReport` only, with an `insufficient_evidence` guard.
- **Why:** With only 5 training rounds, high-variance RL or unregularized updates overfit to noise. A bounded heuristic controller provides transparent, auditable parameter deltas in `improvement_log.json` without accessing answer keys.
- **Rejected Alternative:** Prompting an LLM to rewrite its own system prompt freely between rounds. Rejected because free-form prompt drift is non-reproducible and hard to bound or audit.

## 7. Date-Partitioned News Cache & Reproducibility
- **Decision:** Store normalized articles at `data/news_cache/YYYY-MM-DD/articles.json` and enforce `ensure_disjoint_dates(train_dates, eval_dates)`.
- **Why:** Guarantees that repeated runs on the same dates are reproducible, prevents silent substitution of stale articles, and prevents training data leakage into unseen evaluation days.
