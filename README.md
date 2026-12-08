# FRAUD-SHIELD RT: Real-Time Transaction Fraud Detection

[![Python](https://img.shields.io/badge/Python-3.11+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.161-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![LightGBM](https://img.shields.io/badge/LightGBM-4.7.0-brightgreen?style=for-the-badge)](https://lightgbm.readthedocs.io/)
[![Docker](https://img.shields.io/badge/Docker-28.3-2496ED?style=for-the-badge&logo=docker&logoColor=white)](https://www.docker.com/)
[![Tests](https://img.shields.io/badge/Tests-86%20Passed-10b981?style=for-the-badge)](https://pytest.org)
[![CI](https://github.com/gunasekhar-7/Real-Time-Transaction-Fraud-Detection/actions/workflows/ci.yml/badge.svg)](https://github.com/gunasekhar-7/Real-Time-Transaction-Fraud-Detection/actions/workflows/ci.yml)

A production-shaped fraud scoring service trained on the **IEEE-CIS Fraud Detection**
dataset. It covers the path from raw transactions to a decision an operator can act
on: chronological 3-way validation, causal account-level velocity features, a LightGBM
champion with post-hoc isotonic calibration, cost-based decision thresholds, local
TreeSHAP explanations, an API with auth and rate limits, and a live operator dashboard.

This is a reference implementation and portfolio project, not a certified
financial-compliance system. The [limitations](#limitations) section is part of
the design, not fine print.

![FRAUD-SHIELD RT operator dashboard](docs/dashboard.png)

*Dashboard replaying held-out IEEE-CIS rows: live decisions, a SHAP inspector, the
PR curve and an offline cost simulator. The feed has no fraud label, so the KPIs
describe flagged share and flagged value, not confirmed fraud.*

---

## Results

Trained and evaluated on a strict **chronological 3-way split** by `TransactionDT`:
- **Train (65%)**: 383,851 rows
- **Validation (15%)**: 88,581 rows (used for champion selection, isotonic calibration, and cost-threshold optimization)
- **Test (20%)**: 118,108 untouched rows with a 3.441% fraud rate

| Model | PR-AUC | ROC-AUC | Recall @ top 1% volume | Precision @ top 1% volume |
| :--- | :---: | :---: | :---: | :---: |
| **LightGBM (champion)** | **0.4714** | **0.8682** | **0.2402** | **0.8257** |
| XGBoost (native categoricals) | 0.4188 | 0.8507 | 0.2274 | 0.7817 |
| Isolation Forest (baseline) | 0.0850 | 0.7108 | 0.0015 | 0.0051 |

- PR-AUC is the selection metric on the validation split (`0.5900` LightGBM vs. `0.5153`
  XGBoost). A 3.4% positive rate makes ROC-AUC and accuracy look flattering; the
  champion is chosen on validation PR-AUC and must beat the test base rate.
- Both LightGBM and XGBoost use native categorical splits (`enable_categorical=True`
  with shared integer vocabularies for XGBoost), eliminating ordinal bias in the benchmark.
- The champion's test margin over XGBoost is **+0.0526 PR-AUC**. LightGBM reaches
  **5.5× the PR-AUC of the unsupervised baseline**.
- At a 1%-of-volume review budget on the untouched test split, the champion catches
  **24.0% of fraud** while **82.6% of reviewed transactions are fraud**.
- The model uses **130 features selected by gain from 242 candidates**, including
  23 categorical fields encoded with a shared vocabulary between batch and single-row
  scoring.
- Account identity is the proxy `card1|addr1` (**39,974 groups**), because the
  dataset has no customer ID. `card1` alone is issuer-level and would merge many
  unrelated cardholders.

### Calibration

Raw gradient-boosted scores trained with `scale_pos_weight` are overconfident, so a
piecewise-linear **IsotonicCalibrator** is fit on the validation split and serialized
into `models/metadata.json` for online serving:

| Metric | Raw LightGBM | Shipped Calibrated |
| :--- | :---: | :---: |
| Brier score | 0.0243 | **0.0236** |
| Log loss | 0.1064 | **0.0999** |
| Expected calibration error | 0.0107 | **0.0026** (4.1× lower) |
| Scores exactly 0 or 1 | 0% | 0% |

Calibration aligns predicted probabilities with observed fraud rates across bands
(e.g., top decile `[0.9, 1.0]` moves from `0.9636` vs `0.8685` observed to `0.9400`
vs `0.9005` observed) without adding another pickle artifact.

### Operating point and cost

Serving uses the validation-optimized decline threshold (`0.070`) from
`models/metadata.json`, split into an approve/review band:

| Score | Decision |
| :--- | :--- |
| `p < 0.035` | `APPROVE` |
| `0.035 <= p < 0.070` | `MANUAL_REVIEW` |
| `p >= 0.070` | `DECLINE` |

Evaluating the validation-chosen `0.070` threshold on the untouched test split:

| Metric | Value |
| :--- | :---: |
| Review share of traffic | 8.13% (81.3 per 1,000) |
| Precision / recall at threshold | 26.4% / 62.3% |
| Fraud dollars prevented | $329,187.27 |
| Missed fraud dollars | $280,747.07 |
| False-positive cost | $141,340.00 |
| Total modeled loss | $479,471.57 |
| Savings vs. default 0.50 | **$92,677.26** |

The cost model is deliberately explicit: a missed fraud costs the transaction
amount plus a $25 chargeback fee and $10 brand-damage penalty; a false positive
costs $5 of investigation and $15 of customer friction; a true positive carries a
$1.50 review cost. These are configurable assumptions for comparing thresholds,
not audited business figures.

### Latency

Measured with `scripts/load_test.py`: 300 requests, concurrency 20, unique
transactions across 50 accounts. Times are server-side totals from the response
`latency_ms`, not client round trip.

| Path | p50 | p95 | p99 |
| :--- | :---: | :---: | :---: |
| `POST /predict?include_shap=false` | 1.70 ms | 2.74 ms | 5.00 ms |
| `POST /predict` with TreeSHAP (`test_latency.py`) | 24.27 ms | 32.02 ms | — |

Scoring alone meets the 25 ms p95 gate with a wide margin. Explanations are opt-in
because TreeSHAP adds ~22–30 ms on top of scoring; the test suite asserts explained
p95 stays under 100 ms. Batch scoring (`/predict/batch`) extracts causal features
sequentially and scores uncached rows in a single vectorized LightGBM call.

Throughput is not quoted here on purpose: the bundled load generator shares one
laptop with the API and tops out near 60 req/s even against a bare uvicorn route,
so that number would measure the harness, not the service. The p95 gate is the
claim.

The bundled load test runs against a fresh process; repeated runs inside one
minute can hit the default 600 requests/minute rate limit.

---

## Architecture

```mermaid
flowchart LR
    subgraph Ingest["Ingestion"]
        TX["Transaction payload"] --> VAL["Pydantic validation"]
        VAL --> ACC["Account proxy\ncard1|addr1"]
    end

    subgraph Features["Causal features"]
        ACC --> VEL["Velocity state\n1h/24h count, 24h spend,\nseconds since previous"]
        VEL --> PIPE["130-feature pipeline\n23 categorical vocabularies"]
    end

    subgraph Score["Decisioning"]
        PIPE --> LGBM["LightGBM + Isotonic calibration"]
        LGBM --> P{"fraud probability"}
        P -->|"< 0.035"| A["APPROVE"]
        P -->|"0.035–0.070"| R["MANUAL_REVIEW"]
        P -->|">= 0.070"| D["DECLINE"]
    end

    subgraph Explain["Explainability"]
        LGBM -. "include_shap=true" .-> SHAP["TreeSHAP top factors\n+ decoded feature values"]
    end

    subgraph Ops["Operators"]
        A --> FEED["WebSocket feed"]
        R --> FEED
        D --> FEED
        SHAP --> UI["Dashboard inspector"]
        META["metadata.json"] --> UI
    end
```

- Feature generation is causal: each event only sees earlier events for that
  account. Training and serving share the same pipeline artifact.
- Account state is bounded by LRU (`MAX_ACCOUNTS`) and a per-account history cap
  (`MAX_EVENTS_PER_ACCOUNT`), because a payment stream is attacker-shaped input.
- A repeated `(account, transaction_id)` returns the cached score instead of
  double-counting velocity.
- `models/metadata.json` is the single source of truth for thresholds, benchmark
  metrics, calibration, the PR curve and the cost curve. The dashboard reads it
  rather than hardcoding numbers.

---

## Quickstart

### 1. Prerequisites

- Python 3.11
- The IEEE-CIS competition data (Kaggle account and accepted competition rules)
- Docker only if you want the container path

```bash
git clone https://github.com/gunasekhar-7/Real-Time-Transaction-Fraud-Detection.git
cd Real-Time-Transaction-Fraud-Detection
```

### 2. Download the data

```bash
kaggle competitions download -c ieee-fraud-detection -p data/raw/ieee
cd data/raw/ieee && unzip ieee-fraud-detection.zip && cd ../../..
```

`src/data/ieee.py` expects `train_transaction.csv` and, optionally,
`train_identity.csv` in `data/raw/ieee/`. The first load builds a local pickle
cache at `data/processed/ieee.pkl` (~979 MB, gitignored).

### 3. Install and train

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt        # Windows
# source .venv/bin/activate && pip install -r requirements.txt  # macOS/Linux

.venv/Scripts/python -m src.models.train
```

Training takes roughly 10 minutes on the development machine and writes
`models/fraud_detector_lgbm.pkl`, `feature_pipeline.pkl`, `shap_explainer.pkl`,
`metadata.json` and a licensed-data stream sample at `models/stream_sample.pkl`
(gitignored).

### 4. Serve the API and dashboard

```bash
.venv/Scripts/python run_server.py
```

- Dashboard: <http://127.0.0.1:8000/>
- OpenAPI docs: <http://127.0.0.1:8000/docs>
- Health: <http://127.0.0.1:8000/health>
- Prometheus text: <http://127.0.0.1:8000/prometheus>

If `models/stream_sample.pkl` is absent, the dashboard falls back to a small
template stream instead of failing.

### 5. Test and load test

```bash
.venv/Scripts/python -m pip install -r requirements-dev.txt
.venv/Scripts/ruff check .
.venv/Scripts/ruff format --check .
node --check frontend/app.js
.venv/Scripts/python -m pytest -q

# With the API running:
.venv/Scripts/python scripts/load_test.py --requests 300 --concurrency 20 --max-p95 25
```

The suite has **86 tests** covering ingestion, 3-way splits, feature causality and
out-of-order safety, isotonic calibration, API contracts, finite/input bounds,
auth, rate-limit probe exemptions, LRU client eviction, state bounds, metrics,
SHAP decoding, strict JSON serialization and the latency gates. CI runs ruff lint,
format check, the frontend syntax check, pytest, then a Docker build.

### 6. Docker

```bash
docker build -t fraud-shield .
docker run --rm -p 8000:8000 \
  -e APP_ENV=production \
  -e API_KEY=replace-me \
  -e ALLOWED_ORIGINS=http://localhost:8000 \
  fraud-shield
```

For local development with no key, use `docker compose up --build`. The runtime
image is 1.06 GB, runs as UID 10001, installs only `requirements-serving.txt`
plus `libgomp1`, and deliberately uses one worker. It excludes `data/`, `tests/`
and `models/stream_sample.pkl`; the licensed sample is never baked into an image.

---

## API

| Method | Route | Auth | Purpose |
| :--- | :--- | :---: | :--- |
| `POST` | `/predict` | key | Score one transaction; `include_shap=true` adds explanations |
| `POST` | `/predict/batch` | key | Score up to 500 transactions |
| `GET` | `/threshold` | public | Read the active approve/decline thresholds |
| `POST` | `/threshold` | key | Set and validate new thresholds |
| `GET` | `/metrics` | public | Benchmarks, calibration, PR and cost curves |
| `GET` | `/health` | public | Liveness plus model-loaded state (503 when absent) |
| `GET` | `/prometheus` | public | Request, decision, cache, SHAP and state metrics |
| `WS` | `/ws/transactions` | public | Simulated live feed for the dashboard |
| `POST` | `/stream/attack` | key | Queue a card-testing / takeover burst for a demo |

Auth is `X-API-Key` when `API_KEY` is configured. Read-only routes and the demo
WebSocket stay public; the WebSocket is a simulation feed and is not a scoring
input path.

Example request:

```bash
curl -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -H "X-API-Key: replace-me" \
  -d '{
    "transaction_id": "demo-1",
    "card1": 9500,
    "addr1": 299,
    "TransactionDT": 3600,
    "TransactionAmt": 149.99,
    "ProductCD": "W",
    "features": {"V14": -2.3, "C1": 1.0}
  }'
```

`features` accepts up to 500 scalar vendor columns. Reserved fields
(`transaction_id`, `TransactionDT`, `TransactionAmt`, `card1`, `addr1`) are
rejected inside `features` so a nested copy cannot bypass top-level validation;
`transaction_id` is capped at 128 characters. The demo attack queue is capped at
500 events and the WebSocket feed at 100 subscribers.

---

## Security and configuration

Runtime settings come from environment variables only (`src/config.py`).

| Variable | Default | Effect |
| :--- | :--- | :--- |
| `APP_ENV` | `development` | `production` refuses to start without `API_KEY` or with wildcard CORS |
| `API_KEY` | unset | Enables `X-API-Key` on scoring and mutation routes |
| `ALLOWED_ORIGINS` | localhost:8000 | Comma-separated CORS allow-list |
| `RATE_LIMIT_PER_MINUTE` | `600` | Per-client sliding window; returns 429 with `Retry-After` |
| `MAX_ACCOUNTS` | `50000` | LRU bound on accounts tracked in velocity state |
| `MAX_EVENTS_PER_ACCOUNT` | `2000` | Per-account 24h history cap |
| `PREDICTOR_CACHE_SIZE` | `10000` | LRU entries for idempotent retries |
| `LOG_LEVEL` | `INFO` | JSON request logs on stdout |

`/prometheus` serves a dependency-free registry: request counters and latency
histogram, decision/cache/SHAP counters, and model/state gauges. Request logs use
route templates rather than raw URLs to keep cardinality bounded.

---

## Runbook

**Deploy**

1. Confirm artifacts exist: `models/metadata.json`, `fraud_detector_lgbm.pkl`,
   `feature_pipeline.pkl`, `shap_explainer.pkl`.
2. Build and tag the image, then start it with `APP_ENV=production`, `API_KEY`
   and an explicit `ALLOWED_ORIGINS`.
3. Wait for the container healthcheck (`/health` returns 200 and
   `model_loaded: true`).
4. Send one authenticated `/predict` request and check `/metrics` and
   `/prometheus`.

**Operate**

- Thresholds live in metadata and can be changed at runtime with
  `POST /threshold`; approve must stay strictly between 0 and decline.
- Run `scripts/load_test.py --max-p95 25` after infrastructure or dependency
  changes. It fails non-zero on errors or a breached gate.
- Watch the 429 rate, decision mix, cache gauges and state gauges in
  `/prometheus`. JSON logs carry method, route template, status, duration and
  client.
- The dashboard can pause the feed and show a SHAP breakdown per transaction;
  the cost panel is explicitly an offline held-out-test estimate.

**Roll back**

Redeploy the previous image tag and restore the matching `models/` artifacts.
Thresholds changed at runtime are not persisted, so a restart returns to the
metadata values.

---

## Repository layout

```
.
├── .github/workflows/ci.yml      # lint, format, node --check, pytest, docker build
├── .planning/                    # project scope, roadmap and verified state
├── data/
│   ├── README.md                 # local data contract
│   ├── raw/                      # Kaggle IEEE-CIS files (gitignored)
│   └── processed/                # local pickle cache (gitignored)
├── docs/dashboard.png            # dashboard screenshot
├── frontend/                     # vanilla HTML/CSS/JS operator dashboard
├── models/                       # trained artifacts and metadata (stream sample ignored)
├── scripts/load_test.py          # concurrency load test with p95 gate
├── src/
│   ├── api/                      # FastAPI app, routes, schemas, auth, rate limit
│   ├── config.py                 # env-only settings and production fail-fast
│   ├── data/                     # IEEE-CIS loader, schema, chronological split
│   ├── evaluation/               # metrics, calibration, cost-utility optimizer
│   ├── explainability/           # TreeSHAP explanations and reason text
│   ├── features/                 # causal velocity state and feature pipeline
│   ├── models/                   # training, predictor, isolation-forest baseline
│   ├── observability.py          # JSON logs and Prometheus registry
│   └── streaming/                # held-out replay and attack-burst generator
├── tests/                        # unit, API, regression and latency tests
├── .dockerignore
├── .gitattributes                # LF normalization; binary model/image rules
├── .gitignore
├── docker-compose.yml
├── Dockerfile
├── pyproject.toml                # package metadata, pytest and ruff config
├── README.md
├── requirements.txt              # runtime, training and test dependencies
├── requirements-dev.txt          # requirements.txt plus ruff
├── requirements-serving.txt      # runtime-only dependencies for the image
└── run_server.py                 # local dashboard/API launcher
```

---

## Limitations

- **Account proxy, not identity.** `card1|addr1` can merge households or split
  customers who move. A real system needs a customer key.
- **Replay starts from empty velocity.** Replayed held-out rows do not inherit the
  account history they had at that moment, so their velocity features are lower
  than in training. A production deployment needs a feature store.
- **Process-local state.** Rate limits, the idempotency cache, account state and
  Prometheus counters live in one process. The container intentionally runs one
  worker; scaling out requires Redis or a shared store.
- **Bounded memory, not durable history.** LRU eviction restarts an account's
  velocity history.
- **The cost model is an assumption set**, not a reconciliation with real
  chargebacks. It is useful for comparing thresholds, not for booking savings.
- **Calibration uses a validation-fit isotonic map.** Probabilities are calibrated
  via piecewise-linear interpolation stored in `models/metadata.json`; periodic
  recalibration is still needed as fraud base rates shift.
- **No drift or retraining loop.** There is no production feedback from
  chargebacks and no scheduled retraining.
- **The demo WebSocket is unauthenticated** because browsers cannot attach headers
  to a WebSocket handshake. It serves simulated data; mutations still require the
  API key.
- **Licensed data is not redistributed.** Download IEEE-CIS from Kaggle yourself;
  `data/` and `models/stream_sample.pkl` are gitignored.
