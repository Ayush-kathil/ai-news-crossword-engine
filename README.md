<div align="center">

# AI News Crossword Engine

### An Adaptive News Driven Crossword Generation System

A Python based system that transforms daily news into structured crossword puzzles, evaluates them through three distinct player personas, and improves its creation strategy through automated feedback.

**Python 3.12 · LLM Integration · Constraint Satisfaction · Adaptive Learning**

</div>

## Overview

The AI News Crossword Engine generates crossword puzzles using information extracted from real news articles. It combines language model capabilities with deterministic algorithms to produce valid crossword layouts and evaluate their difficulty across different player profiles.

The system follows a two agent architecture:

- **Creator:** Collects news, extracts candidate answers, generates evidence based clues, constructs crossword grids and updates its strategy using player performance.
- **Players:** Three independent personas attempt the generated puzzles using different news access policies, clue preferences and consecutive miss limits.

The creator observes player performance after every training round and adjusts its strategy to move the average number of solved words toward the target range of five to six out of eight.

The implementation separates language understanding from grid construction. Language models handle news interpretation and clue generation, while Python algorithms enforce crossword structure, answer verification and gameplay rules.

## Problem Statement

Traditional crossword generation approaches often depend on predefined word lists or manually written clues. Directly asking a language model to construct a crossword grid can also produce invalid intersections, incorrect word lengths and disconnected layouts.

A second challenge is difficulty calibration. A puzzle that is easy for a sports reader may be difficult for someone primarily interested in entertainment or current affairs.

This project addresses these problems through three engineering decisions:

1. Use news articles as the source of candidate answers and supporting evidence.
2. Use a deterministic Constraint Satisfaction Problem solver to construct valid crossword layouts.
3. Evaluate puzzles against different player personas and use their performance to update the creator's strategy.

## Key Engineering Decisions

| Component | Engineering approach | Reason |
|---|---|---|
| News ingestion | RSS and Atom feeds with article extraction | Obtain dated news content from configured sources |
| Candidate extraction | LLM assisted entity and answer extraction | Identify relevant answers and supporting evidence |
| Evidence validation | Deterministic Python validation | Reject unsupported answers and misleading clues |
| Grid construction | Backtracking CSP solver | Guarantee structural crossword constraints |
| Player simulation | Three independent personas | Evaluate different information access patterns |
| Gameplay | Iterative crossing letter propagation | Allow solved entries to help with intersecting clues |
| Performance analysis | Structured gameplay metrics | Identify difficulty and persona disparities |
| Strategy learning | Bounded adaptive optimization | Adjust subsequent puzzle generation |
| Experiment execution | Automated training and evaluation pipeline | Make experiments reproducible |

## One Command Execution

The complete experiment can be started with one command:

```powershell
python -m src.cli run --training-rounds 5 --evaluation-days 3
```

The command runs the following workflow:

1. Collects news for five distinct training dates.
2. Extracts candidate answers and validates their supporting evidence.
3. Generates clues and constructs a valid 9 × 9 crossword containing eight connected entries.
4. Runs all three player personas against each puzzle.
5. Records solve counts, attempts, consecutive misses and difficulty measurements.
6. Updates the creator strategy using the observed performance.
7. Saves the updated policy and improvement history.
8. Freezes the learned strategy after the fifth training round.
9. Evaluates the frozen strategy on three unseen dates.
10. Generates the final experiment summary.

The pipeline stops with an error when required news inputs are unavailable. It does not silently replace missing news with fabricated articles.

## System Architecture

```mermaid
flowchart TD
    A["Configured News Sources"] --> B["News Ingestion"]
    B --> C["Article Extraction and Normalization"]
    C --> D["Candidate Answer Extraction"]
    D --> E["Evidence Validation"]
    E --> F["Clue Generation"]
    F --> G["Deterministic Crossword Solver"]
    G --> H["9 x 9 Grid with 8 Connected Entries"]
    H --> I["Three Player Personas"]
    I --> J["Performance Tracking"]
    J --> K["Difficulty Analysis"]
    K --> L["Creator Strategy Update"]
    L --> M["Persisted Creator Policy"]
    M -->|"Next Training Round"| D
```

### Training and Evaluation

```mermaid
flowchart TD
    A["Start Experiment"] --> B["Five Training Rounds"]
    B --> C["Generate Puzzle"]
    C --> D["Run Three Personas"]
    D --> E["Measure Performance"]
    E --> F["Update Creator Policy"]
    F --> G{"More Training Rounds?"}
    G -->|"Yes"| C
    G -->|"No"| H["Freeze Learned Strategy"]
    H --> I["Three Unseen Evaluation Dates"]
    I --> J["Generate Evaluation Puzzles"]
    J --> K["Run Three Personas"]
    K --> L["Save Evaluation Results"]
    L --> N["Experiment Summary"]
```

## Creator and Player Architecture

The Creator and Players have separate responsibilities and different access to information.

| Responsibility | Creator | Player |
|---|---|---|
| News access | Full article collection | Restricted by persona |
| Answer access | Complete answer records | No direct answer access |
| Evidence access | Full supporting evidence | No hidden evidence access |
| Strategy access | Reads and updates creator policy | No access |
| Grid access | Complete crossword structure | Public puzzle information and revealed letters |
| Performance data | Receives aggregated results | Maintains local gameplay state |

The separation is enforced through dedicated data transfer objects and an answer verification component.

The player receives clues, coordinates, word lengths and permitted news context. Hidden answers, supporting evidence and creator strategy are not included in its prompt context.

## Player Personas

Each persona has a different information access policy and stopping condition.

| Persona | Full Article Access | Other Categories | Consecutive Miss Limit |
|---|---|---|---:|
| Sports Fan | Sports | Headlines only | 3 |
| Entertainment Fan | Entertainment | Headlines only | 4 |
| Current Affairs Fan | Politics, business and technology | Headlines only | 6 |

### Persona Gameplay

The players prioritize clues from their preferred categories.

When a player solves an entry:

1. The answer verifier checks the submitted guess.
2. Correct letters are revealed on the player's board.
3. Intersecting entries receive the newly available letters.
4. The player can use the updated pattern for subsequent guesses.

For example, an intersecting answer may become:

```text
A L _ U _
```

The player receives the visible letter pattern rather than the hidden answer.

Incorrect guesses reveal no additional letters. They increment the consecutive miss counter, which resets after a correct guess.

## Crossword Construction

The crossword engine uses a deterministic Constraint Satisfaction Problem solver.

The language model does not generate the final grid. It provides candidate answers and clues, while the solver determines their placement.

### Grid Requirements

| Constraint | Requirement |
|---|---|
| Grid dimensions | 9 × 9 |
| Number of entries | Exactly 8 |
| Answer characters | A to Z |
| Minimum answer length | 3 |
| Maximum physical placement length | 9 |
| Connectivity | All entries must belong to one connected component |
| Intersections | Shared letters must match |
| Numbering | Standard crossword numbering |
| Search bound | 25,000 nodes |

### Construction Process

**1. Candidate preparation**

Candidates are deduplicated and checked for valid answer characters and supporting evidence.

**2. Initial placement**

The solver selects a suitable starting entry and evaluates possible positions near the centre of the grid.

**3. Intersection generation**

Additional entries are placed by matching letters with existing entries in the perpendicular direction.

**4. Forward checking**

The solver checks whether enough valid placements remain to complete the required eight entries. Branches that cannot produce a complete grid are rejected.

**5. Search ordering**

Candidate moves are ordered using intersection potential, directional balance and remaining placement possibilities.

**6. Structural validation**

The completed puzzle is checked for dimensions, entry count, word placement, matching intersections, numbering and connectivity.

A bounded search prevents the solver from spending unlimited time on unsuitable candidate sets.

## Adaptive Learning

The creator uses observed gameplay performance to update its strategy between training rounds.

The learning process is implemented through:

- `PerformanceTracker`
- `DifficultyAnalyzer`
- `CreatorStrategy`
- `AdaptiveOptimizer`
- `LearningHistory`

### Signals Used for Learning

| Signal | Purpose |
|---|---|
| Solved entries | Measures puzzle accessibility |
| Incorrect guesses | Identifies difficult clues |
| Consecutive misses | Measures player frustration |
| Give up events | Identifies unsuccessful gameplay sessions |
| Clue miss rates | Highlights problematic entries |
| Persona disparity | Identifies differences between player groups |
| Average solved words | Measures distance from the target |

### Creator Policy Parameters

The strategy uses bounded parameters to control subsequent puzzle generation.

| Parameter | Purpose |
|---|---|
| `target_familiarity` | Controls preference for familiar candidate answers |
| `clue_specificity` | Adjusts clue specificity |
| `clue_complexity` | Controls clue difficulty |
| `topic_balance_weight` | Influences topic distribution |
| `prefer_shorter_answers` | Adjusts preference for shorter answers |
| `min_confidence` | Sets the minimum candidate confidence |

The optimizer uses bounded updates to prevent large and unstable strategy changes.

It also avoids modifying the strategy when the available performance observations are insufficient.

Changes to strategy parameters are recorded separately from measured gameplay improvement. A parameter changing does not, by itself, demonstrate that the puzzle has become better.

## Five Round Training Progression

The experiment is designed to move the average solved words per persona toward the target range of five to six.

The live five round experiment has not yet been completed with real LLM credentials in the reported workspace. Therefore, actual performance measurements are not available.

| Round | Sports | Entertainment | Current Affairs | Average |
|:---:|:---:|:---:|:---:|:---:|
| 1 | Pending | Pending | Pending | Pending |
| 2 | Pending | Pending | Pending | Pending |
| 3 | Pending | Pending | Pending | Pending |
| 4 | Pending | Pending | Pending | Pending |
| 5 | Pending | Pending | Pending | Pending |

These values should be populated from actual experiment artifacts rather than synthetic test fixtures.

## Technology Stack

| Technology | Application |
|---|---|
| Python 3.12 | Main application language |
| Pydantic | Data validation and structured models |
| HTTPX | HTTP requests and LLM communication |
| BeautifulSoup | HTML article extraction |
| defusedxml | Safe RSS and Atom XML parsing |
| PyYAML | News source configuration |
| python-dateutil | Date parsing and normalization |
| python-dotenv | Environment configuration |
| Typer | Command line interface |
| Rich | Console output and reporting |
| pytest | Automated testing |
| pytest-cov | Test coverage measurement |

### Model Selection

The current implementation uses a configurable LLM provider and model through the `LLM_PROVIDER` and `LLM_MODEL` environment variables.

The language model handles candidate extraction and clue generation. Deterministic Python components handle evidence checks, grid construction, gameplay rules and strategy bounds.

Separate model routing for inexpensive extraction and more demanding reasoning tasks is not currently implemented.

## Repository Structure

```text
AI News Crossword Engine/
│
├── .env.example
├── .gitignore
├── pyproject.toml
├── README.md
│
├── config/
│   └── sources.yaml
│
├── reports/
│   ├── design_decisions.md
│   └── technical_explanation.md
│
├── src/
│   ├── __init__.py
│   │
│   ├── agents/
│   │   ├── base_player.py
│   │   ├── sports_player.py
│   │   ├── entertainment_player.py
│   │   ├── current_affairs_player.py
│   │   └── information_access.py
│   │
│   ├── cli/
│   │   ├── __init__.py
│   │   ├── __main__.py
│   │   └── commands.py
│   │
│   ├── core/
│   │   ├── config.py
│   │   ├── exceptions.py
│   │   ├── llm_client.py
│   │   ├── logging.py
│   │   └── schemas.py
│   │
│   ├── crossword/
│   │   ├── constraint_solver.py
│   │   ├── grid_builder.py
│   │   ├── intersection_manager.py
│   │   ├── numbering.py
│   │   └── puzzle_validator.py
│   │
│   ├── evaluation/
│   │   ├── analytics.py
│   │   ├── difficulty_analyzer.py
│   │   └── performance_tracker.py
│   │
│   ├── intelligence/
│   │   ├── answer_selector.py
│   │   ├── clue_generator.py
│   │   ├── entity_extractor.py
│   │   └── evidence_validator.py
│   │
│   ├── learning/
│   │   ├── adaptive_optimizer.py
│   │   ├── learning_history.py
│   │   └── strategy.py
│   │
│   ├── news/
│   │   ├── article_extractor.py
│   │   ├── cache.py
│   │   ├── collector.py
│   │   ├── news_validator.py
│   │   ├── normalizer.py
│   │   └── source_registry.py
│   │
│   ├── pipeline/
│   │   ├── evaluation_runner.py
│   │   ├── experiment_manager.py
│   │   └── training_runner.py
│   │
│   └── storage/
│       └── artifact_manager.py
│
└── tests/
    ├── unit/
    ├── security/
    └── integration/
```

## Installation

The following instructions use Windows PowerShell.

### Requirements

- Python 3.12 or later within the supported project version.
- Git.
- Internet access for live news ingestion.
- An API key when using a live LLM provider.

### Setup

```powershell
git clone https://github.com/Ayush-kathil/ai-news-crossword-engine.git

cd ai-news-crossword-engine

py -3.12 -m venv .venv

.venv\Scripts\Activate.ps1

python -m pip install --upgrade pip setuptools wheel

python -m pip install -e ".[dev]"

Copy-Item .env.example .env
```

## Environment Configuration

Configure the `.env` file according to the selected LLM provider.

Example:

```env
LLM_PROVIDER=mock
LLM_MODEL=gpt-4o-mini

OPENAI_API_KEY=
GEMINI_API_KEY=

RANDOM_SEED=42
REQUEST_TIMEOUT_SECONDS=20
MAX_RETRIES=3

LOG_LEVEL=INFO
NEWS_CACHE_DIR=data/news_cache
OUTPUTS_DIR=outputs
LOGS_DIR=logs
```

Supported provider settings:

| Setting | Description |
|---|---|
| `mock` | Offline deterministic testing |
| `openai` | OpenAI compatible LLM integration |
| `gemini` | Gemini LLM integration |

Keep real credentials in `.env`. Never commit this file to the repository.

## Execution Commands

### Complete experiment

```powershell
python -m src.cli run --training-rounds 5 --evaluation-days 3
```

### Run training independently

```powershell
python -m src.cli train --rounds 5
```

### Run evaluation independently

```powershell
python -m src.cli evaluate --days 3
```

### View experiment report

```powershell
python -m src.cli report
```

### Validate internal puzzle artifacts

```powershell
python -m src.cli validate
```

### Display CLI options

```powershell
python -m src.cli --help
```

## Output Artifacts

The pipeline stores its outputs in structured directories.

| Artifact | Description |
|---|---|
| `data/news_cache/` | Date partitioned normalized news articles |
| `outputs/training/round_<n>/` | Individual training round results |
| `outputs/training/creator_policy.json` | Persisted creator strategy |
| `outputs/training/improvement_log.json` | Training round optimization history |
| `outputs/training/final_strategy.json` | Final learned strategy |
| `outputs/final/eval_<n>_internal.json` | Evaluation puzzle and persona results |
| `outputs/reports/experiment_summary.json` | Aggregate experiment metrics |

Generated artifacts should be retained when preparing the final assignment submission.

## Verification and Testing

The project includes unit, security and integration tests.

### Compilation

```powershell
python -m compileall -q src tests
```

### Full test suite

```powershell
python -m pytest -v --cov=src --cov-report=term-missing
```

### Latest Reported Verification

| Verification | Result |
|---|---|
| Python compilation | Passed |
| Editable package installation | Passed |
| Automated tests | 44 passed |
| Failed tests | 0 |
| Skipped tests | 0 |
| Overall source coverage | 95% |

The automated tests use deterministic mock LLM responses and isolated test data. They cover crossword construction, information isolation, player behaviour, adaptive optimization, news processing and CLI execution.

The combined CLI workflow has also been tested using the in-process Typer test runner.

**Important:** These results describe automated testing. They should not be interpreted as evidence that a complete live LLM experiment has already been executed.

### External Assignment Validation

The assignment requires the official `sample_puzzle.json` and `check_puzzle.py` files.

These files were not available in the reported project workspace. Consequently, the final submission JSON format and external validation remain pending.

Once the official files are supplied, the generated puzzles must be serialized to the required schema and checked using:

```powershell
python check_puzzle.py
```

No external validation success is claimed until that command has actually been executed successfully.

## Design Trade Offs

**Deterministic grid construction instead of LLM generated layouts**

A constraint solver provides explicit control over grid dimensions, intersections and connectivity. The language model is used where language understanding is needed, rather than for spatial constraint enforcement.

**Bounded optimization instead of unrestricted prompt rewriting**

The creator updates a defined set of strategy parameters. This makes the learning process measurable and prevents uncontrolled changes between a small number of training rounds.

**CLI first instead of a frontend**

The assignment focuses on the generation engine, player simulation and adaptive learning process. A command line interface keeps the experiment straightforward to reproduce and evaluate.

**Structured information isolation**

Dedicated player data models and answer verification prevent the player from directly accessing creator only information.

## Known Limitations

1. Live LLM based five round training and three day evaluation have not been verified in the reported workspace.
2. Official external submission files are required before final JSON compatibility can be confirmed.
3. The crossword solver uses a bounded search budget and may reject candidate sets that cannot produce a valid layout within that budget.
4. The three personas are simulated agents. Their behaviour does not capture every aspect of human crossword solving.
5. The current LLM configuration uses one configurable model rather than separate extraction and reasoning models.

## Project Information

**Project:** AI News Crossword Engine

**Primary Language:** Python

**Architecture:** LLM assisted extraction, deterministic CSP construction and adaptive policy optimization

**Interface:** Command Line

**Repository:** `Ayush-kathil/ai-news-crossword-engine`

The project is designed around reproducible experiments, explicit information boundaries and measurable feedback between puzzle creation and player performance.
