# AI News Crossword Engine

A self-improving agentic system that generates 9×9 news-grounded crossword puzzles, evaluates them iteratively against three fixed player personas under strict information isolation, and adapts its creator policy across five training rounds toward a 5–6 solved-word target.

---

## 1. Problem Statement

Conventional crossword generators either rely on static wordlists or ask a language model to draw a grid directly—frequently producing out-of-bounds words, conflicting crossings, or disconnected islands. Conversely, unconstrained LLM clue generation can hallucinate facts or tune difficulty blindly without feedback.

This project addresses both challenges by separating **news-grounded language reasoning** (handled by an LLM) from **mathematical grid construction and rule enforcement** (handled by deterministic Python algorithms), and by closing an automated feedback loop between a Creator and three fixed Player personas.

---

## 2. Key Engineering Decisions

- **Hybrid LLM + Deterministic CSP:** The LLM extracts candidate answers and clues from real news articles; a deterministic MRV backtracking CSP solver constructs the 9×9 connected 8-word grid.
- **No Arbitrary Extraction Length Cap:** News extraction accepts uppercase `A–Z` words of length `>= 3`; physical `<= 9` grid-fit filtering occurs only at placement time in `ConstraintSolver`.
- **Strict Creator/Player Isolation:** `CreatorPuzzleRecord` projects to `PlayerPuzzleView`, physically stripping answers, evidence passages, source URLs, and `CreatorStrategy`. A single-shot `AnswerVerifier` prevents unlimited oracle probing.
- **Iterative Crossing-Letter Solving:** Solved entries reveal only their confirmed letters on a 9×9 `PlayerBoardState` (`A L _ U _`), propagating crossing hints to intersecting clues without exposing hidden answers.
- **Persona-Aware Ordering:** Each persona deterministically prioritizes clues matching its full-article categories before attempting out-of-category clues.
- **Bounded Policy Learning:** `AdaptiveOptimizer` updates `CreatorStrategy` using bounded proportional steps (`<= 0.10`), persisting `outputs/training/creator_policy.json` and `outputs/training/improvement_log.json`.

---

## 3. One-Command Execution

Run the complete five-round training and three-day frozen evaluation pipeline with a single command:

```powershell
python -m src.cli run --training-rounds 5 --evaluation-days 3
```

This command executes five sequential training rounds on distinct dates, persists `creator_policy.json` and `improvement_log.json`, freezes the learned strategy, evaluates it on three unseen disjoint dates, and writes `outputs/reports/experiment_summary.json`. It stops with a non-zero exit code if required news is unavailable and never substitutes fabricated articles.

---

## 4. System Architecture

```mermaid
flowchart TD
    A["News Sources (config/sources.yaml)"] --> B["News Ingestion (RSS & Article Extractor)"]
    B --> C["Candidate Extraction (EntityExtractor)"]
    C --> D["Evidence Validation (EvidenceValidator)"]
    D --> E["Clue Generation (ClueGenerator)"]
    E --> F["CSP Crossword Solver (9x9, 8 Connected Words)"]
    F --> G["Persona Simulation (Iterative Crossing-Letter Play)"]
    G --> H["Performance Analysis (PerformanceTracker & DifficultyAnalyzer)"]
    H --> I["Creator Policy Update (AdaptiveOptimizer -> creator_policy.json)"]
    I -->|"Feeds Next Training Round"| C
```

### Training vs. Evaluation Separation

```mermaid
sequenceDiagram
    participant CLI as "CLI (src.cli run)"
    participant Train as "TrainingRunner (5 Rounds)"
    participant Opt as "AdaptiveOptimizer"
    participant Eval as "EvaluationRunner (3 Unseen Days)"

    CLI->>Train: "Run 5 distinct training dates"
    loop "Rounds 1..5"
        Train->>Train: "Generate 9x9 Puzzle -> Play 3 Personas"
        Train->>Opt: "Analyze Metrics & Difficulty"
        Opt-->>Train: "Update CreatorStrategy"
        Train->>Train: "Persist round_N/, creator_policy.json, improvement_log.json"
    end
    CLI->>Eval: "Freeze creator_policy.json & run 3 disjoint dates"
    Note over Eval: "Zero optimizer updates during evaluation"
    Eval->>Eval: "Persist eval_1..3_internal.json & experiment_summary.json"
```

---

## 5. Creator and Player Responsibilities

| Dimension | Creator (`src/intelligence/`, `src/crossword/`, `src/learning/`) | Player (`src/agents/`) |
| :--- | :--- | :--- |
| **Responsibility** | Collect news, extract grounded answers/clues, solve 9×9 grid, adapt policy | Attempt clues iteratively using permitted news and crossing patterns |
| **Answer Access** | Full (`CreatorPuzzleRecord`) | None (`PlayerPuzzleView` omits answers; `AnswerVerifier` is Python-owned) |
| **News Access** | Full articles across all categories | Full articles for allowed categories; `HeadlineItem` only elsewhere |
| **Policy Access** | Reads/updates `CreatorStrategy` (`creator_policy.json`) | None (never passed to player DTOs or prompts) |
| **Memory** | Persists `LearningHistory` across training rounds | Stateless across puzzles (board and miss counters reset per puzzle) |

---

## 6. Persona Policy Matrix

| Persona | Full-Article Access | Other Categories | Consecutive Miss Limit | Clue Prioritization |
| :--- | :--- | :--- | :---: | :--- |
| **Sports Fan** (`sports_fan`) | `sports` | Headlines only | **3** | `sports` clues first |
| **Entertainment Fan** (`entertainment_fan`) | `entertainment` | Headlines only | **4** | `entertainment` clues first |
| **Current Affairs Fan** (`current_affairs_fan`) | `politics`, `business`, `technology` | Headlines only | **6** | `politics`, `business`, `technology` first |

When a persona solves a clue, `consecutive_misses` resets to `0` and `PlayerBoardState` reveals the confirmed letters onto intersecting clues (e.g., `A L _ U _`). On a miss, no letters are revealed and `consecutive_misses` increments until the persona's threshold is reached.

---

## 7. Crossword Construction Algorithm

`ConstraintSolver` ([constraint_solver.py](file:///c:/Users/shiva/OneDrive/Documents/GitHub/AI%20News%20Crossword%20Engine/src/crossword/constraint_solver.py)) constructs puzzles deterministically:

1. **Physical Grid Filtering:** Deduplicates candidates and retains `3 <= len(answer) <= 9`.
2. **Anchor Placement (Depth 0):** Ranks candidates by letter-overlap potential (with deterministic `seed` tie-breaking) and places an anchor near the grid center (top-12 positions).
3. **Intersecting Move Generation (Depths 1–7):** Generates perpendicular placements in $O(\text{occupied\_cells})$ by aligning candidate letters with existing single-direction grid cells, enforcing `#`/edge word boundaries and perpendicular non-adjacency.
4. **Forward Checking & MRV Ordering:** Prunes immediately if fewer than `8 - depth` unused candidates have valid moves. Sorts candidate moves by intersection count, across/down balance, and MRV domain size (capped at `20` moves per depth, with a fast path at depth `7`).
5. **Transposition Cache & Search Bound:** Caches `(grid_signature, frozenset(used_indices))` states in `visited_states` and bounds search at `max_nodes = 25000`, raising `GridConstructionError` on unsolvable inputs.
6. **Structural Validation (`validate_puzzle`):** Verifies `9×9` dimensions, `8` unique `A–Z` entries, exact coordinates, crossing consistency, single-component BFS connectedness, and standard top-to-bottom, left-to-right numbering.

---

## 8. Adaptive Learning and Creator Policy

- **Tracked Signals (`PerformanceTracker` & `DifficultyAnalyzer`):** Per-persona solve counts, incorrect guesses, consecutive misses, give-up events, clue-level miss rates (`MIN_CLUE_OBSERVATIONS = 2`), persona disparity, and in-category vs. out-of-category misses.
- **Policy Parameters (`CreatorStrategy` in `outputs/training/creator_policy.json`):**
  - `target_familiarity` (`[0.10, 0.95]`)
  - `clue_specificity` (`[0.10, 0.95]`)
  - `clue_complexity` (`[0.10, 0.95]`)
  - `topic_balance_weight` (`[0.00, 1.00]`)
  - `prefer_shorter_answers` (`[0.00, 1.00]`)
  - `min_confidence` (`[0.30, 0.95]`)
- **Bounded Updates (`AdaptiveOptimizer`):** Guards against sparse observations (`insufficient_evidence`), keeps parameters stable when `5.0 <= avg <= 6.0` with `disparity <= 1`, and otherwise applies bounded steps (`0.03 <= step <= 0.10`) toward the `5.5` target midpoint. Every round's before/after strategy, deltas, and rationale are written to `outputs/training/improvement_log.json`. Parameter updates alone are never treated as proof of improved gameplay.

---

## 9. Five-Round Training Progression

Live LLM credentials are not configured in this workspace, so a real-news + live-LLM five-round experiment has not yet been executed. Automated integration tests verify the pipeline deterministically with mock LLM responses.

| Round | Sports | Entertainment | Current Affairs | Average |
| :---: | :---: | :---: | :---: | :---: |
| 1 | *Pending live run* | *Pending live run* | *Pending live run* | *Pending* |
| 2 | *Pending live run* | *Pending live run* | *Pending live run* | *Pending* |
| 3 | *Pending live run* | *Pending live run* | *Pending live run* | *Pending* |
| 4 | *Pending live run* | *Pending live run* | *Pending live run* | *Pending* |
| 5 | *Pending live run* | *Pending live run* | *Pending live run* | *Pending* |

*To populate this table from a live experiment, configure `.env` with `LLM_PROVIDER` and API credentials, run `python -m src.cli run --training-rounds 5 --evaluation-days 3`, and inspect `outputs/training/improvement_log.json` and `outputs/reports/experiment_summary.json`.*

---

## 10. Model and Technology Stack

- **LLM Configuration:** The current implementation uses a single configurable model (`LLM_PROVIDER` + `LLM_MODEL` in `.env`, supporting `mock`, `openai`, and `gemini` via `httpx`). Multi-model routing (e.g., a fast extraction model paired with a separate reasoning model for clue refinement) is not currently implemented and is noted as a future enhancement.
- **Dependencies (`pyproject.toml`):** `pydantic`, `python-dotenv`, `PyYAML`, `httpx`, `beautifulsoup4`, `defusedxml`, `python-dateutil`, `typer`, `rich`, `pytest`, `pytest-cov`.

---

## 11. Repository Structure

```text
AI News Crossword Engine/
├── .env.example
├── .gitignore
├── pyproject.toml
├── README.md
├── config/sources.yaml
├── reports/
│   ├── design_decisions.md
│   └── technical_explanation.md
├── src/
│   ├── agents/        # Personas, InformationAccessFilter, AnswerVerifier, PlayerBoardState
│   ├── cli/           # Typer CLI (run, train, evaluate, report, validate)
│   ├── core/          # Config, secret-redacting logging, exceptions, DTO schemas, LLMClient
│   ├── crossword/     # CSP solver, intersection manager, numbering, puzzle validator
│   ├── evaluation/    # PerformanceTracker, DifficultyAnalyzer, ExperimentSummary analytics
│   ├── intelligence/  # EntityExtractor, ClueGenerator, EvidenceValidator, answer_selector
│   ├── learning/      # CreatorStrategy bounds, AdaptiveOptimizer, LearningHistory
│   ├── news/          # RSSNewsProvider, ArticleExtractor, normalizer, validator, NewsCache
│   ├── pipeline/      # TrainingRunner, EvaluationRunner, experiment helpers
│   └── storage/       # ArtifactManager (overwrite protection & blocked external export)
└── tests/
    ├── unit/
    ├── security/
    └── integration/
```

---

## 12. Installation (Windows PowerShell)

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip setuptools wheel
python -m pip install -e ".[dev]"
Copy-Item .env.example .env
```

---

## 13. Environment Configuration

Edit `.env` (excluded from Git via `.gitignore`):

- `LLM_PROVIDER`: `mock` (offline default), `openai`, or `gemini`
- `LLM_MODEL`: e.g., `gpt-4o-mini` or `gemini-2.0-flash`
- `OPENAI_API_KEY` / `GEMINI_API_KEY`: loaded as `SecretStr` and redacted from logs
- `RANDOM_SEED`: `42`
- `REQUEST_TIMEOUT_SECONDS`: `20`
- `MAX_RETRIES`: `3`

---

## 14. Execution Commands

```powershell
# Combined 5-round training + 3-day frozen evaluation
python -m src.cli run --training-rounds 5 --evaluation-days 3

# Individual stages
python -m src.cli train --rounds 5
python -m src.cli evaluate --days 3
python -m src.cli report
python -m src.cli validate
```

---

## 15. Output Artifacts

| Path | Description |
| :--- | :--- |
| `data/news_cache/YYYY-MM-DD/articles.json` | Date-partitioned normalized news cache |
| `outputs/training/round_<n>/` | Per-round puzzle, persona results, performance, difficulty, and optimizer decision |
| `outputs/training/creator_policy.json` | Persisted learned `CreatorStrategy` |
| `outputs/training/improvement_log.json` | One structured learning entry per training round |
| `outputs/final/eval_<n>_internal.json` | Internal evaluation puzzles and 3-persona results |
| `outputs/reports/experiment_summary.json` | Aggregate metrics and before/after comparison |

---

## 16. Verification and Tests

```powershell
python -m compileall -q src tests
python -m pytest -v --cov=src --cov-report=term-missing
```

- **Automated Suite:** `41 passed, 0 failed, 0 skipped` (`95%` statement coverage across `src/`) using deterministic mock LLM responses and isolated temporary directories (`CliRunner` for CLI commands, `httpx.MockTransport` for HTTP retries and scraping edge cases).
- **Live RSS Ingestion:** Verified against [config/sources.yaml](file:///c:/Users/shiva/OneDrive/Documents/GitHub/AI%20News%20Crossword%20Engine/config/sources.yaml) (`317` raw items fetched; `101` validated articles cached for `2026-12-30`).
- **External Validation (`python check_puzzle.py`):** The official `check_puzzle.py` and `sample_puzzle.json` starter files are not present in this repository. External submission JSON export (`outputs/final/final-{1,2,3}.json`) and `check_puzzle.py` validation are **pending** those files.

---

## 17. Design Trade-offs

- **CSP/Backtracking vs. LLM Grid Generation:** Guarantees 9×9 bounds, exact crossings, and connectivity at the cost of requiring a sufficient candidate pool (`>= 8` fitting words).
- **Bounded Heuristic Optimizer vs. Free-Form Prompt Rewriting:** Prevents noisy drift across only 5 rounds and keeps parameter changes auditable.
- **Single-Model Abstraction:** Simplifies configuration and testing today; multi-model routing (cheap extraction + stronger reasoning) is left as a clean extension behind `LLMClient`.

---

## 18. Known Limitations

1. **Missing Starter Files:** `sample_puzzle.json` and `check_puzzle.py` are absent; external submission JSON formatting is blocked until provided.
2. **Live LLM Unverified:** No live LLM API credentials are configured in this workspace.
3. **Solver Search Bound:** `ConstraintSolver` caps search at `max_nodes = 25000`; sparse-overlap candidate sets may fail within the budget.
4. **Simulated Personas:** Fixed personas do not model human lateral thinking beyond permitted news, clues, and revealed crossing patterns.
