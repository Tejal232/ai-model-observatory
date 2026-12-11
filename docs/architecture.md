# Architecture

Model Observatory is a single-box, Docker Compose service. This document covers the runtime topology, data model, module contracts, and failure containment. The evaluation protocol lives in `evaluation-plan.md`.

## Components

| Component | Process | Responsibility |
|---|---|---|
| `api` | `uvicorn model_observatory.api.app:app` | Pydantic-validated ingestion (`POST /v1/events`), health, Prometheus `/metrics`, read endpoints for alerts/drift records. |
| `worker` | `python -m model_observatory.worker` | Periodic loop: pull recent events, run drift/quality/cost analysis, evaluate alert rules, emit notifications, write heartbeat. |
| `postgres` | postgres:16-alpine | System of record: events, drift records, alerts, episodes, heartbeats. |
| `prometheus` | prom/prometheus | Scrapes `api` and worker pushgateway-style counters; infra metrics only (ingest latency, error rate, lag). |
| `grafana` | grafana/grafana | Provisioned dashboards (`deploy/grafana/provisioning` + `src/model_observatory/dashboards`). |

No component requires external network access except the optional remote LLM judge (local judge container is the default for the $0 constraint).

## Data model (Postgres)

- `prediction_events`: id, ts, model_id, request_id, features JSONB, prediction, score, latency_ms, prompt_tokens, completion_tokens, cost_usd (nullable, computed), labels (late-arriving truth, nullable), meta JSONB. Index on (model_id, ts).
- `drift_records`: id, ts_computed, model_id, detector (`psi|ks|mmd|cramer|js`), feature (null = multivariate), window_id, score, p_value, verdict, details JSONB.
- `alerts`: id, ts, model_id, rule_key, severity, status (`firing|resolved`), dedup_key, drift_record_ids, incident_id, disposition (operator label, nullable).
- `synthetic_episodes`: id, stream, drift_type, feature, magnitude, t_start, t_end, direction, injected_run_id.
- `detections`: mapping of alert/drift_record to episode (matched, missed, false-alarm) written by meta-eval.
- `heartbeats`: source (`api|worker|sdk:<client>`), ts. Worker raises `collector_silent_failure` if age > threshold.
- `judge_scores`: event_id, judge, score_a, score_b, swapped_agreement, verbosity_flag.

Events are append-only. Analysis reads bounded windows via `ts` ranges; retention job (week 5) prunes past N days to fit disk.

## Analysis pipeline

1. **Reference management** (`drift/windows.py`): each `(model_id, feature)` has a frozen reference snapshot (first N events or explicit training set) and a sliding current window of W events. Windows are recomputed per tick; reference is only re-anchored on explicit promotion (post-retrain).
2. **Detectors** (`drift/`): pure functions over NumPy arrays returning `DriftVerdict(score, p_value, threshold, fired)`. Univariate detectors run per feature; MMD runs on the joint numeric matrix (subsampled to `mmd_sample_size`); categorical detectors run on value-count vectors over a shared support.
3. **Quality** (`quality/`): reference-free heuristics always run; judge sampling rate is configurable (`judge_sample_rate`) so local LLM capacity is the bottleneck knob. Judge bias checks (position swap, verbosity correlation) are stored alongside scores.
4. **Cost** (`cost/`): deterministic price table (`cost/pricing.py`, JSON from env) maps tokens -> USD at ingest time; aggregates per model per hour.
5. **Alerting** (`alerts/`): rules produce candidate alerts; dedup layer applies hysteresis (arm/dearm thresholds), cooldown (suppress re-fire within window), and grouping (same incident across features). Every suppression is logged - suppressed alerts are meta-eval inputs (they were fires the naive engine would have produced).
6. **Root cause** (`rootcause/`): on alert, rank contributing features by per-feature PSI delta and segment lift; correlate with deploy markers and episode table; write an `incident` bundle (JSON) referenced by the alert.
7. **Retraining policy** (`alerts/` in `rules.py`): fires a `retrain_request` only when drift persists for K windows AND quality score dropped beyond band AND >= min_labeled_samples accrued - prevents thrash.

## Scheduling and concurrency

Worker is single-threaded per tick (simple, debuggable) with bounded tick duration; the API is async and does not import torch (import isolation keeps ingest latency low). Detection work is O(W) per feature per tick; MMD is O(m^2) on the subsample m (target ceiling: m=512).

## Ingestion contract

`POST /v1/events` accepts a batch (1..500 events), returns 202 with per-item accept/reject list. SDK (`collect/sdk.py`) batches by count/age, retries with backoff, counts locally; hourly reconciliation (`collect/heartbeat.py`) compares SDK sent-counters to DB row-counts and alerts on divergence > tolerance.

## Failure containment

- Collector silent failure: heartbeat staleness + row-rate collapse + reconciliation counters (three independent tripwires).
- Worker crash: alerts are derived state; a missed tick means no new drift_records - Prometheus alert on drift_record production rate, not on worker liveness alone.
- Postgres unavailable: API buffers? No - API fails fast (503), SDK retries; this is deliberate (no hidden dual-write). Documented in risks.
- Clock skew: all analysis windows use DB-side `now()` bucketing.

## Deployment (AWS, $0)

One EC2 t3.micro (or the free-credit equivalent) runs the full compose stack; security group exposes 8000 only behind a basic token header; data volume is the instance EBS within free allowance. SQS (1M requests/month free) is the documented scale-out buffer; Lambda+API Gateway (1M/month, 400K GB-s free) the documented scale-out ingest tier. Grafana is port-forwarded, never public.
