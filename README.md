# AI News Crossword Engine

**A Self-Improving Agentic Crossword Generation System Grounded in Daily News**

Built for the **AI Engineer Intern – Content Engine** technical assignment, this system autonomously ingests daily news, extracts evidence-grounded answers and clues, constructs mathematically valid 9×9 connected crosswords using a deterministic CSP backtracking solver, evaluates puzzles against three fixed player personas under strict information isolation, and adapts its creator strategy across five training rounds.

- **Python:** `>= 3.11` (verified on Python `3.12.10`)
- **Core Stack:** Pydantic v2, httpx, BeautifulSoup4, defusedxml, python-dateutil, PyYAML, Typer, Rich, pytest
- **Testing Status:** Automated unit, security, and integration test suites pass offline using deterministic mock LLM clients and synthetic/cached news; live RSS ingestion verified; live LLM API calls unverified (credentials not configured); external submission validation blocked pending `sample_puzzle.json` and `check_puzzle.py`.

---

## 1. Overview

Conventional crossword generators rely on static wordlists and manual clue authoring, or ask an LLM to draw a grid directly—which frequently produces out-of-bounds words, conflicting crossings, or disconnected islands. The **AI News Crossword Engine** separates language understanding from mathematical grid construction and closes an automated feedback loop between two interacting agent roles:

1. **Creator Agent** (`src/intelligence/`, `src/crossword/`, `src/learning/`): Collects real news for a target date, extracts uppercase `A–Z` answers supported by verbatim article evidence, refines clues, solves a 9×9 connected 8-word grid deterministically, and tunes `CreatorStrategy` parameters after each training round.
2. **Three Fixed Player Personas** (`src/agents/`): Attempt the generated puzzle independently using only permitted news context (full articles for their allowed categories, headlines only elsewhere) and deterministic consecutive-miss give-up thresholds.

By observing how the fixed personas actually perform (solve counts, consecutive misses, give-up events, and clue miss rates) without ever exposing the answer key, the creator adapts its strategy parameters across five training rounds toward a **5–6 solved words per persona** target band.

---

## 2. Key Features

| Feature | Implementation | Purpose |
| :--- | :--- | :--- |
| News ingestion | RSS/Atom XML (`defusedxml` + `httpx`) and `robots.txt`-aware article extraction | Obtain real, date-verified news articles |
| Intelligence engine | Structured LLM entity extraction and clue refinement with deterministic evidence checks | Generate grounded answers and leak-free clues |
| Crossword engine | Deterministic backtracking CSP solver with MRV, forward checking, and BFS validation | Construct valid 9×9, 8-word connected grids |
| Player personas | Three independent stateless agents (`SportsFan`, `EntertainmentFan`, `CurrentAffairsFan`) | Simulate asymmetric news-access audiences |
| Information isolation | `CreatorPuzzleRecord` vs. `PlayerPuzzleView` DTOs and single-shot `AnswerVerifier` | Prevent answer-key, evidence, and strategy leakage |
| Performance tracking | `PerformanceTracker` and `DifficultyAnalyzer` | Measure persona-level and clue-level gameplay |
| Adaptive learning | Bounded proportional `AdaptiveOptimizer` and `LearningHistory` | Improve subsequent puzzles without manual tuning |
| Experiment pipeline | `TrainingRunner` executing five sequential distinct-date rounds | Automate end-to-end self-improvement |
| Evaluation | `EvaluationRunner` on three unseen disjoint news dates with frozen strategy | Measure generalization without data leakage |
| CLI | Typer + Rich (`train`, `evaluate`, `report`, `validate`) | Provide a reproducible command-line interface |

---

## 3. System Architecture

```mermaid
flowchart TD
    NS["News Sources (config/sources.yaml)"] --> NC["NewsCollector"]
    NC --> NV["NewsNormalizer & Validator"]
    NV --> Cache["Date-Partitioned News Cache (YYYY-MM-DD)"]

    subgraph CreatorSide["Creator-Only Boundary (Answers, Evidence, Strategy)"]
        Cache --> IE["Intelligence Engine (EntityExtractor)"]
        IE --> Cand["Candidate Answers & Evidence"]
        Cand --> CG["ClueGenerator & EvidenceValidator"]
        CG --> CSP["Crossword CSP Solver & PuzzleValidator"]
        CSP --> CPR["CreatorPuzzleRecord"]
    end

    CPR -->|"Strip Answers, Evidence & Strategy"| PV["PlayerPuzzleView (DTO)"]
    Cache -->|"Category Filter"| PNC["PlayerNewsContext (Full vs Headlines)"]

    subgraph PlayerSide["Player-Visible Boundary (No Answer Key)"]
        PV --> P1["SportsFanPlayer (limit 3)"]
        PV --> P2["EntertainmentFanPlayer (limit 4)"]
        PV --> P3["CurrentAffairsFanPlayer (limit 6)"]
        PNC --> P1 & P2 & P3
    end

    P1 & P2 & P3 --> PT["PerformanceTracker"]
    PT --> DA["DifficultyAnalyzer"]
    DA --> AO["AdaptiveOptimizer"]
    AO --> Strat["Updated CreatorStrategy"]
    Strat -->|"Feeds Next Training Round"| IE
```

### Major Module Responsibilities

- **`src/core/`**: Pydantic configuration ([config.py](file:///c:/Users/shiva/OneDrive/Documents/GitHub/AI%20News%20Crossword%20Engine/src/core/config.py)), secret-redacting logger ([logging.py](file:///c:/Users/shiva/OneDrive/Documents/GitHub/AI%20News%20Crossword%20Engine/src/core/logging.py)), exception hierarchy ([exceptions.py](file:///c:/Users/shiva/OneDrive/Documents/GitHub/AI%20News%20Crossword%20Engine/src/core/exceptions.py)), Creator/Player DTOs ([schemas.py](file:///c:/Users/shiva/OneDrive/Documents/GitHub/AI%20News%20Crossword%20Engine/src/core/schemas.py)), and `LLMClient` abstraction ([llm_client.py](file:///c:/Users/shiva/OneDrive/Documents/GitHub/AI%20News%20Crossword%20Engine/src/core/llm_client.py)).
- **`src/news/`**: RSS/Atom XML fetching, UTC timestamp normalization, URL canonicalization, `robots.txt`-respecting paragraph extraction, date validation, deduplication, and date-partitioned caching (`data/news_cache/YYYY-MM-DD/articles.json`).
- **`src/intelligence/`**: LLM-assisted extraction of uppercase `A–Z` answers (`len >= 3`, no arbitrary 9-char extraction cap), evidence grounding (`validate_candidate_evidence`), strategy-aligned clue refinement, and topic-diverse candidate selection.
- **`src/crossword/`**: Deterministic 9×9, 8-word CSP solver, intersection/boundary manager, top-to-bottom left-to-right numbering, and structural puzzle validator.
- **`src/agents/`**: `InformationAccessFilter`, single-shot `AnswerVerifier`, stateless `BasePlayer`, and the three fixed persona classes.
- **`src/evaluation/` & `src/learning/`**: `PerformanceTracker`, `DifficultyAnalyzer`, `compute_experiment_summary`, bounded `CreatorStrategy`, `AdaptiveOptimizer`, and `LearningHistory`.
- **`src/pipeline/`, `src/storage/`, `src/cli/`**: `TrainingRunner`, `EvaluationRunner`, `ArtifactManager`, and Typer CLI commands.

---

## 4. Two-Agent Architecture

The system enforces a strict architectural boundary between the **Creator** (which owns ground-truth answers, evidence, and strategy) and the **Players** (which only see clues, lengths, coordinates, and category-filtered news).

| Dimension | Creator | Player |
| :--- | :--- | :--- |
| **Main responsibility** | Collect news, extract grounded answers/clues, solve 9×9 grid, and tune strategy | Propose clue guesses from permitted news and stop at miss threshold |
| **Access to answers** | Full access (`CreatorPuzzleRecord` and `CreatorClueEntry.answer`) | None (`PlayerPuzzleView` omits answers; `AnswerVerifier` is Python-owned) |
| **News access** | Full articles across all categories (`NewsCollector`) | Full articles for allowed categories; `HeadlineItem` only for others |
| **Strategy access** | Reads and updates `CreatorStrategy` between training rounds | None (strategy parameters are never passed to player prompts or DTOs) |
| **Memory** | Persists `LearningHistory` and `final_strategy.json` across training rounds | Stateless across puzzles (every `play()` call resets local counters) |
| **Output** | Validated `CreatorPuzzleRecord`, `improvement_log.json`, `ExperimentSummary` | `PersonaPlayResult` (`solved_count`, `attempts`, `gave_up`, `max_consecutive_misses`) |

---

## 5. Player Personas

All three personas inherit from `BasePlayer` ([base_player.py](file:///c:/Users/shiva/OneDrive/Documents/GitHub/AI%20News%20Crossword%20Engine/src/agents/base_player.py)) and remain fixed across all five training rounds and three evaluation days.

| Persona | Full Article Access | Other Categories | Consecutive Miss Limit |
| :--- | :--- | :--- | :--- |
| **Sports** (`sports_fan`) | `sports` | Headlines only (`entertainment`, `politics`, `business`, `technology`, `other`) | **3** |
| **Entertainment** (`entertainment_fan`) | `entertainment` | Headlines only (`sports`, `politics`, `business`, `technology`, `other`) | **4** |
| **Current Affairs** (`current_affairs_fan`) | `politics`, `business`, `technology` | Headlines only (`sports`, `entertainment`, `other`) | **6** |

### How Persona-Specific Information Filtering Works

1. `InformationAccessFilter.build_context(persona, articles)` ([information_access.py](file:///c:/Users/shiva/OneDrive/Documents/GitHub/AI%20News%20Crossword%20Engine/src/agents/information_access.py)) partitions `NewsArticle` objects using `PERSONA_POLICIES`: articles matching `allowed_full_categories` retain their full `text`, while all other articles are projected via `to_headline_item()` into `HeadlineItem` objects containing only title, URL, timestamp, category, and publisher.
2. `InformationAccessFilter.assert_valid_context()` validates at runtime that no disallowed full-text article entered `full_articles`.
3. In `BasePlayer.play()`, Python tracks `consecutive_misses` per play session, resetting to `0` on a correct guess and halting with `gave_up = True` as soon as `consecutive_misses >= give_up_threshold`.

---

## 6. Crossword Construction Algorithm

Grid construction is handled deterministically by `ConstraintSolver` ([constraint_solver.py](file:///c:/Users/shiva/OneDrive/Documents/GitHub/AI%20News%20Crossword%20Engine/src/crossword/constraint_solver.py)) and verified by `validate_puzzle()` ([puzzle_validator.py](file:///c:/Users/shiva/OneDrive/Documents/GitHub/AI%20News%20Crossword%20Engine/src/crossword/puzzle_validator.py)).

```mermaid
flowchart TD
    In["Deduplicated Candidates"] --> Filter["Filter Physical Grid Bounds (3 <= len <= 9)"]
    Filter --> CheckCount{"Count >= 8?"}
    CheckCount -->|No| Fail1["Raise GridConstructionError"]
    CheckCount -->|Yes| Anchor["Depth 0: Place Anchor Near Center (Top-12 Moves)"]
    Anchor --> GenMoves["Depth 1..7: Generate O(occupied_cells) Intersecting Moves"]
    GenMoves --> FC{"Forward Check: Feasible Candidates >= 8 - depth?"}
    FC -->|No| Backtrack["Backtrack & Revert Placement"]
    FC -->|Yes| Order["Order Moves: Intersections, Dir Balance, MRV Domain Size"]
    Order --> Recurse{"Depth == 8?"}
    Recurse -->|No| GenMoves
    Recurse -->|Yes| Number["Assign Top-to-Bottom, Left-to-Right Numbers"]
    Number --> Validate["validate_puzzle (9x9, 8 Words, Crossings, BFS Connected)"]
```

- **9×9 Grid & 8 Connected Answers:** Enforced via `GRID_SIZE = 9` and `REQUIRED_WORDS = 8`. Words exceeding 9 letters are rejected only at this physical placement stage, not during news extraction.
- **Intersection & Boundary Rules (`intersection_manager.py`):** Every word must be bounded by `#` or grid edges before its start and after its end, cannot overlap in the same direction, must match existing crossing letters, and cannot touch parallel adjacent letters without forming a valid crossing.
- **MRV, Move Ordering & Forward Checking:** At each depth `1..6`, feasible intersecting moves are generated in $O(\text{occupied\_cells})$ by aligning candidate letters with existing single-direction grid cells. If fewer than `8 - depth` unused candidates have valid moves, the branch is pruned immediately. Remaining moves are sorted deterministically by `(-hits, direction_balance, mrv_domain_size, row, col, answer)` and capped at the top `20` moves per node. Depth `7` uses a fast path selecting the highest-intersection valid move.
- **Transposition Table & Search Bounds:** `(grid_signature, frozenset(used_indices))` states are cached in `visited_states` to avoid symmetric permutation blowup. Search is bounded by `max_nodes = 25000`; unsolvable sets raise `GridConstructionError` with `nodes_explored` and `max_depth` diagnostics.
- **Connectivity & Numbering:** `validate_puzzle()` builds a word-intersection adjacency graph, runs BFS from entry `0` requiring all `8` words to be reachable, and verifies sequential top-to-bottom, left-to-right numbering (`1A`, `2D`, ...).

---

## 7. Adaptive Learning Engine

```mermaid
flowchart LR
    Play["3 PersonaPlayResult Objects"] --> PT["PerformanceTracker"]
    PT --> Report["RoundPerformanceReport"]
    Report --> DA["DifficultyAnalyzer"]
    DA --> Diff["DifficultyReport"]
    Report & Diff --> AO["AdaptiveOptimizer (No Answer-Key Access)"]
    StratBefore["CreatorStrategy (Before)"] --> AO
    AO -->|"Bounded Step <= 0.10 & Clamped"| StratAfter["CreatorStrategy (After)"]
    AO --> LH["LearningHistory -> improvement_log.json"]
    StratAfter -->|"Next Round"| Selection["Candidate Selection & Clue Prompts"]
```

- **`PerformanceTracker` ([performance_tracker.py](file:///c:/Users/shiva/OneDrive/Documents/GitHub/AI%20News%20Crossword%20Engine/src/evaluation/performance_tracker.py)):** Computes per-persona solve counts, incorrect guesses, total attempts, max consecutive misses, give-up flags, clue-level miss rates, `average_solved`, and `target_attainment_rate` for the `[5, 6]` target band.
- **`DifficultyAnalyzer` ([difficulty_analyzer.py](file:///c:/Users/shiva/OneDrive/Documents/GitHub/AI%20News%20Crossword%20Engine/src/evaluation/difficulty_analyzer.py)):** Requires `MIN_CLUE_OBSERVATIONS = 2` before flagging difficult or easy clues, separates in-category misses from out-of-category news-restriction misses, computes `persona_disparity`, and sets `insufficient_evidence = True` when `< 2` personas or `< 6` total attempts are observed.
- **`CreatorStrategy` & Bounds ([strategy.py](file:///c:/Users/shiva/OneDrive/Documents/GitHub/AI%20News%20Crossword%20Engine/src/learning/strategy.py)):**
  - `target_familiarity`: `[0.10, 0.95]`
  - `clue_specificity`: `[0.10, 0.95]`
  - `clue_complexity`: `[0.10, 0.95]`
  - `topic_balance_weight`: `[0.00, 1.00]`
  - `prefer_shorter_answers`: `[0.00, 1.00]`
  - `min_confidence`: `[0.30, 0.95]`
- **`AdaptiveOptimizer` ([adaptive_optimizer.py](file:///c:/Users/shiva/OneDrive/Documents/GitHub/AI%20News%20Crossword%20Engine/src/learning/adaptive_optimizer.py)):**
  - **Insufficient-Evidence Guard:** Makes zero parameter changes if `difficulty.insufficient_evidence` is `True`.
  - **Target Stability:** Maintains current parameters if `within_target_band` is `True` and `persona_disparity <= 1`.
  - **Bounded Updates:** Computes `step = min(0.10, max(0.03, 0.04 * abs(5.5 - avg)))`. When `avg < 5.0`, increases familiarity/specificity and decreases complexity (plus `prefer_shorter_answers` and `min_confidence` if personas gave up); when `avg > 6.0`, reverses those adjustments; when `persona_disparity >= 2`, increases `topic_balance_weight` by `0.05`.
- **Honest Improvement Measurement ([analytics.py](file:///c:/Users/shiva/OneDrive/Documents/GitHub/AI%20News%20Crossword%20Engine/src/evaluation/analytics.py)):** Parameter changes alone are not treated as proof of learning. `compute_experiment_summary()` compares Round 1 vs. final round distance from the `5.5` target midpoint, tracks `performance_declined`, checks `consistent_across_all_personas`, and reports honestly if performance did not improve.

---

## 8. Training and Evaluation Workflow

```mermaid
sequenceDiagram
    participant CLI as CLI (python -m src.cli)
    participant Train as TrainingRunner
    participant Eval as EvaluationRunner
    participant Opt as AdaptiveOptimizer

    CLI->>Train: train --rounds 5
    loop Rounds 1..5 (5 Distinct Dates)
        Train->>Train: Collect/Cache News -> Extract & Ground Clues -> Build 9x9 Puzzle
        Train->>Train: Play 3 Fixed Personas (Isolated PlayerPuzzleView)
        Train->>Opt: PerformanceTracker + DifficultyAnalyzer -> Optimize Strategy
        Opt-->>Train: Updated CreatorStrategy
        Train->>Train: Save round_N/ + improvement_log.json + final_strategy.json
    end
    CLI->>Eval: evaluate --days 3
    Note over Eval: Strategy frozen; ensure_disjoint_dates(train, eval); zero optimizer calls
    loop Days 1..3 (3 Unseen Dates)
        Eval->>Eval: Collect/Cache News -> Build 9x9 Puzzle -> Play 3 Personas
        Eval->>Eval: Save outputs/final/eval_N_internal.json
    end
```

- **Training:** Uses 5 distinct news dates, generates 8-word 9×9 puzzles, runs all 3 personas, logs gameplay telemetry and difficulty analysis, updates `CreatorStrategy`, and appends 1 entry per round to `outputs/training/improvement_log.json`.
- **Evaluation:** Uses 3 unseen dates strictly disjoint from training dates (`ensure_disjoint_dates`), loads and freezes `final_strategy.json`, runs all 3 personas without any optimizer updates, and saves separate artifacts under `outputs/final/`.
- **Synthetic vs. Real-World Distinction:** Automated integration tests verify the complete 5-round training and 3-day evaluation flows deterministically using mock LLM responses and seeded news caches. Live end-to-end LLM evaluation has not been executed because API credentials are not configured.

---

## 9. Technology Stack

| Package | Version Constraint | Responsibility in Repository |
| :--- | :--- | :--- |
| `pydantic` | `>= 2.7.0` | Schema validation, Creator/Player DTOs, `SecretStr` credential wrapping |
| `python-dotenv` | `>= 1.0.0` | `.env` environment variable loading |
| `PyYAML` | `>= 6.0.0` | Parsing [config/sources.yaml](file:///c:/Users/shiva/OneDrive/Documents/GitHub/AI%20News%20Crossword%20Engine/config/sources.yaml) |
| `httpx` | `>= 0.27.0` | RSS/article HTTP requests and OpenAI/Gemini REST clients |
| `beautifulsoup4` | `>= 4.12.0` | HTML stripping and `<article>`/`<p>` text extraction |
| `defusedxml` | `>= 0.7.1` | XXE-safe RSS 2.0 and Atom XML parsing |
| `python-dateutil` | `>= 2.9.0` | Flexible feed timestamp parsing and UTC normalization |
| `typer` | `>= 0.12.0` | CLI command definitions (`train`, `evaluate`, `report`, `validate`) |
| `rich` | `>= 13.7.0` | Console status output and experiment summary tables |
| `pytest` / `pytest-cov` | `>= 8.0.0` / `>= 5.0.0` | Automated unit, security, and integration testing with coverage |

---

## 10. Project Structure

```text
AI News Crossword Engine/
├── .env.example                 # Environment variable template (no real secrets)
├── .gitignore                   # Excludes .env, caches, coverage, logs, build artifacts
├── pyproject.toml               # Build config, dependencies, pytest & setuptools settings
├── README.md                    # Project engineering documentation
├── config/
│   └── sources.yaml             # Configurable RSS news feeds by category
├── reports/
│   ├── design_decisions.md      # Architectural rationale and rejected alternatives
│   └── technical_explanation.md # Concise one-page technical summary
├── src/
│   ├── core/                    # Config, logging (secret redaction), schemas, LLM client
│   ├── news/                    # RSS provider, extractor, normalizer, validator, date cache
│   ├── intelligence/            # Entity extractor, clue generator, evidence validator, selector
│   ├── crossword/               # CSP solver, intersection manager, numbering, validator
│   ├── agents/                  # InformationAccessFilter, AnswerVerifier, BasePlayer, 3 personas
│   ├── evaluation/              # PerformanceTracker, DifficultyAnalyzer, experiment analytics
│   ├── learning/                # Strategy bounds, AdaptiveOptimizer, LearningHistory
│   ├── pipeline/                # TrainingRunner, EvaluationRunner, ExperimentManager
│   ├── storage/                 # ArtifactManager (overwrite protection & blocked export stub)
│   └── cli/                     # Typer CLI entry point (__main__.py, commands.py)
└── tests/
    ├── unit/                    # Unit tests for core, news, intelligence, solver, personas, learning
    ├── security/                # Prompt/DTO isolation, oracle prevention, context enforcement
    └── integration/             # 5-round training, 3-day evaluation, CLI & LLM resilience tests
```

---

## 11. Installation (Windows PowerShell)

```powershell
# 1. Verify Python 3.12
py -3.12 --version

# 2. Create and activate a virtual environment
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1

# 3. Upgrade packaging/build tools
python -m pip install --upgrade pip setuptools wheel

# 4. Install project and dev dependencies in editable mode
python -m pip install -e ".[dev]"

# 5. Create local environment file
Copy-Item .env.example .env
```

---

## 12. Environment Configuration

Configure `.env` (never commit `.env` to Git):

```ini
LLM_PROVIDER=mock          # Options: mock | openai | gemini
LLM_MODEL=gpt-4o-mini      # Target model for openai or gemini
OPENAI_API_KEY=            # Required when LLM_PROVIDER=openai
GEMINI_API_KEY=            # Required when LLM_PROVIDER=gemini
NEWS_API_KEY=              # Optional if adding an API-based NewsProvider
RANDOM_SEED=42
REQUEST_TIMEOUT_SECONDS=20
MAX_RETRIES=3
LOG_LEVEL=INFO
NEWS_CACHE_DIR=data/news_cache
OUTPUTS_DIR=outputs
LOGS_DIR=logs
```

API keys are loaded as Pydantic `SecretStr` values and scrubbed from logs and exception traces by `SecretRedactingFilter` ([logging.py](file:///c:/Users/shiva/OneDrive/Documents/GitHub/AI%20News%20Crossword%20Engine/src/core/logging.py)). Live LLM API calls have not been tested because no real API credentials are configured in this workspace.

---

## 13. CLI Usage

```powershell
# Show CLI help and available commands
python -m src.cli --help

# Run 5-round automated training (optional: --dates YYYY-MM-DD,... and --overwrite)
python -m src.cli train --rounds 5

# Evaluate frozen learned strategy on 3 unseen dates (optional: --dates YYYY-MM-DD,... and --overwrite)
python -m src.cli evaluate --days 3

# Display Rich summary table from outputs/reports/experiment_summary.json
python -m src.cli report

# Validate all generated internal puzzles and check improvement_log.json
python -m src.cli validate
```

---

## 14. Output Artifacts

| Artifact Path | Producer | Description |
| :--- | :--- | :--- |
| `data/news_cache/YYYY-MM-DD/articles.json` | `NewsCache` | Normalized, date-verified articles for reproducible runs |
| `outputs/training/round_<n>/puzzle_creator.json` | `TrainingRunner` | Validated `CreatorPuzzleRecord` for round `n` |
| `outputs/training/round_<n>/persona_results.json` | `TrainingRunner` | All 3 `PersonaPlayResult` objects for round `n` |
| `outputs/training/round_<n>/performance_report.json` | `TrainingRunner` | `RoundPerformanceReport` for round `n` |
| `outputs/training/round_<n>/difficulty_report.json` | `TrainingRunner` | `DifficultyReport` for round `n` |
| `outputs/training/round_<n>/optimization_decision.json` | `TrainingRunner` | `OptimizationDecision` with strategy before/after and deltas |
| `outputs/training/improvement_log.json` | `LearningHistory` | One structured entry per training round |
| `outputs/training/final_strategy.json` | `ArtifactManager` | Final learned `CreatorStrategy` |
| `outputs/training/training_manifest.json` | `ArtifactManager` | Exact dates used during training |
| `outputs/final/eval_<n>_internal.json` | `EvaluationRunner` | Internal unseen-day puzzle, persona results, and metrics |
| `outputs/final/evaluation_summary.json` | `EvaluationRunner` | Frozen strategy and evaluation round summaries |
| `outputs/reports/experiment_summary.json` | `ArtifactManager` | Aggregate before/after analytics (`ExperimentSummary`) |

*Note: External submission files (`outputs/final/final-{1,2,3}.json`) are intentionally blocked until the assignment's `sample_puzzle.json` and `check_puzzle.py` are provided.*

---

## 15. Testing

```powershell
# Bytecode syntax check
python -m compileall -q src tests

# Verbose test execution (offline, deterministic mocks, zero paid API calls)
python -m pytest -v

# Full test suite with statement coverage
python -m pytest -v --cov=src --cov-report=term-missing
```

- **Unit tests (`tests/unit/`):** Config, secret redaction, news normalization/caching/disjointness, evidence validation, 9×9 CSP solver & validator, persona miss thresholds/resets, performance tracker, difficulty analyzer, and bounded optimizer.
- **Security tests (`tests/security/`):** Verifies player prompts contain zero answers/evidence/strategy, `AnswerVerifier` blocks repeated oracle probing, and `InformationAccessFilter` rejects disallowed full articles.
- **Integration tests (`tests/integration/`):** Verifies 5-round training, 3-day frozen evaluation, CLI runtime commands via `typer.testing.CliRunner`, and `OpenAICompatibleLLMClient`/`GeminiLLMClient` retry/429/500/redaction behavior via `httpx.MockTransport`.

---

## 16. Security and Reliability

- **DTO & Prompt Isolation:** `CreatorPuzzleRecord.to_player_view()` physically strips answers, evidence, URLs, and strategy before reaching players.
- **Single-Shot Answer Verification:** `AnswerVerifier.verify_once()` allows at most one check per clue per play session, raising `InformationAccessViolationError` on repeated probing.
- **Secret Redaction:** `SecretRedactingFilter` masks configured secrets, `Bearer` tokens, and `sk-...` patterns in logs; `AppConfig` uses `SecretStr`.
- **Safe XML & Scraping:** `RSSNewsProvider` uses `defusedxml` against XXE attacks; `ArticleExtractor` respects `robots.txt` and HTTP `401/402/403/429` without bypassing paywalls.
- **Date Disjointness & Overwrite Guards:** `ensure_disjoint_dates()` blocks training/evaluation date overlap; `ArtifactManager.write_json()` prevents accidental overwrites unless `overwrite=True`.

---

## 17. Engineering Trade-offs

- **CSP/Backtracking vs. LLM Grid Generation:** Chosen to guarantee 9×9 bounds, exact crossings, and single-component connectivity deterministically.
- **CLI-First vs. Frontend:** Keeps focus on AI orchestration, isolation, and reproducible evaluation without UI maintenance overhead.
- **Bounded Heuristic Optimizer vs. Model Fine-Tuning:** With 5 training rounds, a bounded proportional controller avoids overfitting and produces transparent, auditable parameter deltas.
- **Date-Partitioned Caching:** Ensures identical news inputs across repeated experiments and prevents silent fallback to stale articles.
- **Deterministic Mock Tests:** Enables fast, repeatable CI verification without incurring paid LLM API costs.

---

## 18. Current Limitations

1. **Missing Assignment Starter Files:** `sample_puzzle.json` and `check_puzzle.py` are not present in the repository; external `outputs/final/final-{1,2,3}.json` serialization and external validation remain **blocked**.
2. **Live LLM Integration Unverified:** No `.env` or LLM API keys are configured in this environment, so live end-to-end LLM puzzle generation and persona gameplay have not been run.
3. **Solver Search Bounds:** `ConstraintSolver` bounds search to `max_nodes = 25000` and `20` moves per depth; pathological candidate pools with sparse letter overlap may fail to construct an 8-word layout within the node budget.
4. **Simulated vs. Human Players:** Fixed personas do not model human lateral-thinking or cross-clue letter inference from partially filled grids.

---

## 19. Future Improvements

- Integrate the external submission JSON adapter once `sample_puzzle.json` and `check_puzzle.py` are supplied.
- Run live 5-round training and 3-day evaluation experiments with configured OpenAI or Gemini credentials.
- Pass partially solved grid crossing letters into `PlayerPuzzleView` so players can leverage intersecting letters like human solvers.
- Add `ruff` configuration and automated CI workflow checks.

---

## 20. Project Information

Developed as the technical assignment for the **AI Engineer Intern – Content Engine** role (**AI News Crossword Engine — A Self-Improving Agentic Crossword Generation System**).
