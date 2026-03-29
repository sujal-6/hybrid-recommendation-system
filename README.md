# Hybrid Recommendation System

A hybrid recommendation engine that combines **collaborative filtering** and **content-based filtering** to recommend opportunities (jobs, internships, courses, grants, events and freelance gigs) to users. It also includes tools to evaluate the recommenders offline and to compare text vectorisation methods.

## Contents

- [What the project does](#what-the-project-does)
- [Quick start](#quick-start)
- [Configuration](#configuration)
- [Running the project](#running-the-project)
- [API reference](#api-reference)
- [Evaluation tools](#evaluation-tools)
- [Development](#development)
- [Project structure](#project-structure)
- [Sample data](#sample-data)
- [Limitations](#limitations)
- [Future improvements](#future-improvements)

---

## What the project does

### Problem

Recommendation systems that rely on a single method tend to struggle with:

- **Cold start**: new users or new items with no interaction history.
- **Limited personalisation**: one method misses preferences another would catch.
- **Explainability**: users are not told why something was recommended.

### Approach

1. **Content-based filtering.** TF-IDF vectors of each opportunity (title, description, skills, category, location and type) are compared with a query, a user's profile text, or the centroid of the items the user has interacted with, using cosine similarity.
2. **Collaborative filtering.** An item-item model built from implicit feedback (views, clicks, saves, applications). No explicit ratings are needed.
3. **Weighted hybrid.** Both score sets are min-max normalised and blended as `alpha * content + (1 - alpha) * collaborative`. `alpha = 1` uses content only, `alpha = 0` collaborative only.
4. **Cold-start fallback.** When neither model has anything to offer (for example an unknown user and no query), the most popular opportunities are returned.
5. **Explanations.** Each result carries a reason: `Content match (text similarity)`, `Collaborative match (users like you)`, `Hybrid` or `Popular among users`.

Items a user has already interacted with are never recommended back to them.

Besides the recommender itself, the project provides a vectorisation comparison (TF-IDF, TF-IDF + SVD and, optionally, SBERT embeddings) and an offline evaluation with Precision@K, Recall@K, F1@K, NDCG@K and MRR.

---

## Quick start

**Requirements:** Python 3.11 or newer.

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
.venv\Scripts\activate          # Windows (cmd / PowerShell: .venv\Scripts\Activate.ps1)
source .venv/bin/activate       # Linux / macOS

# 2. Install the package with the API and dashboard extras (plus dev tools for testing)
pip install -e ".[api,ui,dev]"

# 3. Start the API (it seeds an empty database from data/samples on first start)
uvicorn hybrid_recsys.api.main:app --reload --no-access-log

# 4. In a second terminal, start the dashboard
streamlit run src/hybrid_recsys/ui/dashboard/app.py
```

- API: <http://127.0.0.1:8000> (interactive documentation at `/docs`, alternative at `/redoc`)
- Dashboard: <http://localhost:8501>

Optional extra: `pip install -e ".[sbert]"` adds Sentence-BERT embeddings to the vectoriser comparison. It pulls in PyTorch, so it is not installed by default.

---

## Configuration

Settings are read from environment variables prefixed with `HYBRID_RECSYS_`, or from a `.env` file in the working directory. Copy [`.env.example`](.env.example) to `.env` to start from the documented defaults. Every setting is optional.

| Variable | Default | Meaning |
|---|---|---|
| `HYBRID_RECSYS_DATA_DIR` | `<repo>/data` | Folder holding the database and the sample CSVs |
| `HYBRID_RECSYS_DB_PATH` | `<data dir>/app.db` | SQLite database file |
| `HYBRID_RECSYS_OPPORTUNITIES_CSV` | `<data dir>/samples/opportunities.csv` | CSV used to seed an empty opportunities table |
| `HYBRID_RECSYS_INTERACTIONS_CSV` | `<data dir>/samples/interactions.csv` | CSV used to seed an empty interactions table |
| `HYBRID_RECSYS_SEED_ON_STARTUP` | `true` | Seed empty tables from the CSVs when the API starts |
| `HYBRID_RECSYS_LOG_LEVEL` | `INFO` | `DEBUG`, `INFO`, `WARNING`, `ERROR` or `CRITICAL` |
| `HYBRID_RECSYS_LOG_JSON` | `false` | One JSON object per log line |
| `HYBRID_RECSYS_API_BASE_URL` | `http://127.0.0.1:8000` | Where the dashboard finds the API |
| `HYBRID_RECSYS_API_TIMEOUT_SECONDS` | `10` | How long the dashboard waits for the API |
| `HYBRID_RECSYS_API_KEY` | not set | When set, write endpoints require this value in an `X-API-Key` header |

To use your own data, point `HYBRID_RECSYS_OPPORTUNITIES_CSV` and `HYBRID_RECSYS_INTERACTIONS_CSV` at your files, or add records through the API or the dashboard. Seeding only fills tables that are still empty.

### CSV format

`opportunities.csv` needs `opportunity_id`, `title` and `description`. Optional columns: `skills_required` (a comma-separated list or a JSON list), `category`, `location`, `opportunity_type`.

`interactions.csv` needs `user_id` and `opportunity_id`. The weight is read from `interaction` (or `weight`) and defaults to 1 when blank. Rows with a weight of zero or less, an unparseable weight, or an unknown opportunity are skipped and counted.

You can also seed from the command line:

```bash
hybrid-recsys-seed --opportunities-csv my_opportunities.csv --interactions-csv my_interactions.csv
```

---

## Running the project

### API

```bash
uvicorn hybrid_recsys.api.main:app --reload --host 127.0.0.1 --port 8000 --no-access-log
```

The application logs every request itself (with a request ID), so `--no-access-log` avoids duplicate lines.

On start-up the API seeds empty tables, then builds the models. If the database has no opportunities yet it still starts: `/readyz` answers 503 until you add opportunities and call `POST /v1/reload`.

### Dashboard

```bash
streamlit run src/hybrid_recsys/ui/dashboard/app.py
```

Pages: **Recommendations**, **Add Opportunity**, **Add User** and **Record Interaction**. The sidebar shows whether the models are built and whether data has changed since, and has a **Reload models** button.

### Docker

```bash
docker compose up --build
```

This starts the API on port 8000 and the dashboard on port 8501 from one image. The database is kept in a named volume (`recsys-data`); `docker compose down -v` removes it. Settings can be changed through a `.env` file. The image does not include the optional SBERT extra.

---

## API reference

Versioned routes live under `/v1`. The original unversioned paths (`/recommend`, `/users`, `/opportunities`, `/interactions`, `/reload`) still work but are not listed in the generated documentation.

| Method | Path | Needs API key | Purpose |
|---|---|---|---|
| GET | `/` | no | Health check (original endpoint) |
| GET | `/healthz` | no | Liveness probe |
| GET | `/readyz` | no | Readiness: 200 once the models are built, otherwise 503 |
| POST | `/v1/recommend` | no | Get recommendations |
| POST | `/v1/users` | yes* | Create or update a user |
| POST | `/v1/opportunities` | yes* | Create or update an opportunity |
| POST | `/v1/interactions` | yes* | Record an interaction |
| POST | `/v1/reload` | yes* | Rebuild the models from the database |

\* Only enforced when `HYBRID_RECSYS_API_KEY` is set. Send the key as `X-API-Key: <key>`.

New or changed data is stored immediately, but recommendations only reflect it after `POST /v1/reload`. `GET /readyz` reports `"stale": true` while there are changes the models have not seen.

### `POST /v1/recommend`

```json
{
  "query": "Python developer",
  "user_id": 1,
  "k": 5,
  "alpha": 0.6,
  "include_reasons": true
}
```

| Field | Type | Default | Notes |
|---|---|---|---|
| `query` | string, optional | none | Free text, up to 2000 characters |
| `user_id` | integer, optional | none | Unknown users are treated as new users |
| `k` | integer | 5 | 1 to 50 |
| `alpha` | number | 0.5 | 0 to 1 (0 = collaborative only, 1 = content only) |
| `include_reasons` | boolean | true | Include the explanation |

Response:

```json
{
  "results": [
    {
      "opportunity_id": 1,
      "title": "Machine Learning Engineer",
      "description": "...",
      "score": 0.59,
      "reason": "Hybrid"
    }
  ]
}
```

### `POST /v1/users`

```json
{
  "user_id": 1,
  "skills": ["Python", "ML"],
  "interests": ["AI", "Data Science"],
  "experience": "5 years in ML",
  "profile_text": "ML engineer looking for..."
}
```

### `POST /v1/opportunities`

```json
{
  "opportunity_id": 100,
  "title": "Senior ML Engineer",
  "description": "Build ML models for production",
  "skills_required": ["Python", "TensorFlow", "MLOps"],
  "category": "Technology",
  "location": "Remote",
  "opportunity_type": "job"
}
```

`title` must not be empty.

### `POST /v1/interactions`

```json
{
  "user_id": 1,
  "opportunity_id": 100,
  "event_type": "view",
  "weight": 1.0
}
```

`event_type` is one of `view`, `click`, `save`, `apply` or `implicit`. `weight` must be greater than 0. An unknown `opportunity_id` returns 404.

### Errors

Errors are returned as `{"detail": "..."}`:

| Status | Meaning |
|---|---|
| 401 | Missing or wrong API key (only when a key is configured) |
| 404 | Referenced opportunity does not exist |
| 422 | Invalid input (for example `k` out of range) |
| 503 | No opportunities yet, or the service is not initialised |
| 500 | Unexpected error; details are in the server log, identified by the `X-Request-ID` response header |

### Example

```bash
curl -X POST "http://127.0.0.1:8000/v1/recommend" \
  -H "Content-Type: application/json" \
  -d '{"query": "Python developer", "user_id": 1, "k": 5, "alpha": 0.6}'
```

On Windows PowerShell, use `curl.exe` instead of `curl`, put the JSON in a file and pass it with `-d "@body.json"`, or use the interactive documentation at `/docs`.

---

## Evaluation tools

Both tools read the database configured for the API, so seed it first (start the API once, or run `hybrid-recsys-seed`).

### Offline evaluation

```bash
hybrid-recsys-evaluate -k 5
hybrid-recsys-evaluate --split leave_one_out --json
```

Models are trained on a training split only and scored on held-out interactions. The table shows a popularity baseline, content-only, collaborative-only and the hybrid side by side. Options: `-k`, `--alpha`, `--split random|leave_one_out`, `--test-size`, `--seed`, `--json`, `--db`.

### Vectorisation comparison

```bash
hybrid-recsys-benchmark -k 5
```

Compares TF-IDF, TF-IDF + SVD and SBERT for content-based recommendation and writes an HTML report to `reports/vectorization_report.html` (change it with `--output`). SBERT is reported as "not evaluated" unless the `sbert` extra is installed.

---

## Development

```bash
pip install -e ".[api,ui,dev]"
pytest                       # tests, with a 70% coverage gate
ruff check .                 # lint
ruff format --check .        # formatting
mypy                         # type checking
pre-commit install           # run the checks on every commit
```

The `ruff` and `mypy` pre-commit hooks use the tools from your active virtual environment, so commit from a terminal where it is activated. GitHub Actions (`.github/workflows/ci.yml`) runs the same checks on Python 3.11, 3.12 and 3.13.

---

## Project structure

```
.
├── .github/                    # CI workflow and Dependabot configuration
├── data/
│   └── samples/                # Sample opportunities and interactions (synthetic)
├── src/hybrid_recsys/
│   ├── api/                    # FastAPI application
│   │   ├── main.py             # Application factory
│   │   ├── routers/            # health, recommend, ingest, admin
│   │   ├── schemas.py          # Request/response models and validation
│   │   ├── dependencies.py     # Service access and optional API-key check
│   │   └── errors.py           # Error mapping and request-ID middleware
│   ├── data/                   # SQLite schema, repositories, CSV seeding, matrix builder
│   ├── domain/                 # Plain data classes and the shared item-text builder
│   ├── evaluation/             # Metrics, splits, offline evaluation, vectoriser comparison
│   ├── features/               # TF-IDF, TF-IDF + SVD and SBERT vectorisers
│   ├── recommenders/           # Content, collaborative, popularity, fusion, hybrid pipeline
│   ├── services/               # Model snapshots and the recommendation service
│   ├── ui/dashboard/           # Streamlit dashboard and its API client
│   ├── config.py               # Settings
│   ├── exceptions.py           # Domain exceptions
│   └── logging_config.py       # Logging setup
├── tests/                      # Unit and integration tests
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml              # Packaging and tool configuration
└── .env.example
```

---

## Sample data

The files in `data/samples/` (20 opportunities and 53 interactions from 12 users) are **synthetic**. They were written to give the recommender some structure to work with (four loose themes: AI/ML, data analytics, web/software and non-technical roles) so that a fresh clone has something to run on. They do not come from a real source and say nothing about real-world performance.

---

## Limitations

**Data size**
- Results are limited with very small datasets (fewer than about 100 users or 50 opportunities).
- Collaborative filtering needs enough interactions per item to be useful.
- Very large catalogues (over 100,000 items) would need optimisation such as approximate nearest-neighbour search.

**Cold start**
- New users get content-based or popularity-based results until they have interaction history.
- New items do not appear in collaborative results until users interact with them.
- With no interactions at all in the database, a request without a query or known user returns an empty list, because nothing is popular yet.

**Evaluation**
- The default split is random; `leave_one_out` is available as a time-aware alternative.
- All interactions are treated as positive signals; there are no negative signals.
- Evaluation is offline only; there is no A/B testing.

**Operations**
- Models are rebuilt on demand (`POST /v1/reload`), not continuously.
- The database is SQLite, which is not suited to high write concurrency.
- The optional API key protects the write endpoints only; there is no per-user authentication or rate limiting.

---

## Future improvements

- **Online learning:** incremental model updates as interactions arrive, without a full rebuild.
- **Real-time personalisation:** streaming and session-based recommendations.
- **Advanced embeddings:** fine-tuned domain-specific embeddings and other feature types.
- **A/B testing:** a framework for comparing recommendation strategies and collecting feedback.
- **Larger-scale deployment:** PostgreSQL or MongoDB, Redis caching, horizontal scaling and Kubernetes configuration.
- **Explainability:** detailed feature-contribution analysis.
- **Monitoring and security:** model-drift detection and performance tracking; rate limiting and per-user authentication.