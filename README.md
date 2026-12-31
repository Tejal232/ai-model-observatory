# Model Observatory

Self-hosted drift, quality, cost, and alert monitoring for production AI services - with a built-in meta-evaluation harness that measures the monitor's own detection sensitivity and false-alarm rate against injected ground-truth drift.

## Problem statement, target user, business impact

Teams that ship LLM or classical ML models into production fly blind: distributions shift, prompts and outputs degrade, token costs balloon, and nobody knows until customers complain. Existing platforms (commercial observability SaaS) are expensive, often closed-source, and - critically - their detectors are assumed correct. No one tells you what *their* false-alarm rate is.

Target user: an ML platform or applied-ML engineer at a company running 1-50 models in production who needs one Docker Compose command to go from "no visibility" to "drift alerts, latency/cost dashboards, quality scoring, and an evidence packet for the next incident."

Business impact: earlier detection of silent model degradation, fewer bill-shock incidents from runaway token spend, faster root-cause analysis, and - through the meta-evaluation layer - an alert budget that ops teams can actually trust, so on-call stops ignoring the monitoring channel.

## Why this is L4-level

An L1 portfolio project calls Evidently or Alibi Detect and screenshots a dashboard. This project is L4-grade because:

1. **The monitor is validated, not assumed.** A synthetic-drift injection harness replays production-shaped streams with known, labeled drift episodes (sudden, gradual, recurring, label-shift) and computes per-detector true-positive rate, false-alarm rate, time-to-detect, and precision@alert. Detector thresholds are chosen from measured ROC-style tradeoffs, not folklore values.
2. **Detection is engineered, not vendored.** PSI, two-sample KS, permutation MMD (kernel two-sample test), Cramer chi-square, and Jensen-Shannon divergence are implemented from scratch with reference-window management, then cross-checked against Alibi Detect on the same data.
3. **Drift-vs-seasonality is treated as the real problem it is.** Naive sliding-window detectors fire on weekly cycles; the design separates seasonal baselines from residual drift and quantifies the confusion with recurring-drift probes.
4. **Alert fatigue is a first-class metric.** Hysteresis, cooldown, deduplication, and a per-detector weekly false-alarm budget enforced by the meta-eval gate.
5. **Operational honesty.** $0/free-tier deployment plan with explicit ceilings, self-hosted stack, and silent-failure detection for the collector itself (heartbeat dead-man switch).

## Datasets

Streams that are monitored (all public, downloadable, production-shaped, time-ordered):

| Stream | Why it is a good production proxy | Canonical source |
|---|---|---|
| Covertype (UCI) | 581k tabular rows, mixed numeric/categorical, standard drift benchmark | https://archive.ics.uci.edu/ml/datasets/covertype |
| Credit Card Fraud (ULB/Kaggle) | 284k time-ordered transactions, extreme imbalance, real temporal structure | https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud |
| Airline On-Time Performance | US flight data with genuine daily/weekly seasonality; used by Alibi Detect's airline example (KDD Cup 2009 static copy at https://kdd.ics.uci.edu/databases/kddcup09/kddcup09.html) | https://www.transtats.bts.gov/ (primary) |
| Amazon Reviews (2018, UCSD) | Long-horizon text + ratings stream for output-quality and schema-drift scenarios | https://cseweb.ucsd.edu/~jmcauley/datasets/amazon_v2/ (mirror: https://snap.stanford.edu/data/web-Amazon.html) |
| Twitter Complaints / EDDI | Streaming short-text complaint triage, classic concept-drift corpus; shipped with River as `TwitterComplaints` | https://github.com/online-ml/river |
| ePetitions | Canonical recurring-concept-drift benchmark (online petition classifications), fetchable via Alibi Detect | https://github.com/SeldonIO/alibi-detect |

Ground truth is created by **corrupting these same streams** with the injector: drift type, start time, magnitude, and duration are known per episode. **Clean control streams** (stationary synthetic Gaussian/categorical processes) quantify each detector's pure false-positive rate.

## Labeling plan

- **Drift ground truth: free and exact.** Every synthetic episode writes a `synthetic_episode` row (stream, drift type, magnitude, t_start, t_end, direction). No human labeling needed for the meta-evaluation core.
- **Real-world drift labels: weak labels.** For uncorrupted streams, label known regime changes (e.g., the documented 2013 fraud campaign in the ULB dataset, the novelty wave in EDDI/Twitter Complaints) as soft episodes; meta-eval runs on synthetic ground truth, real data as sanity check.
- **Output-quality labels: 400 human-labeled pairs.** Generate model outputs for 400 sampled review/triage prompts; two annotators label usefulness/correctness (target Cohen's kappa >= 0.6). Used to calibrate the LLM-as-judge scorer: measured position bias, verbosity bias, and self-consistency, so judge scores are bias-adjusted.
- **Alert-disposition labels.** During the week-5 soak, every fired alert is labeled true/false positive by the operator; feeds the live false-alarm-rate tracker.

## System architecture

Ingestion is a thin FastAPI service; a single worker computes drift/quality/cost over rolling windows; Postgres is the source of truth; Prometheus+Grafana carry infra metrics and dashboards; the injector and meta-eval run as offline jobs against the same pipeline, so the monitor is tested end-to-end, not in a notebook.

```mermaid
flowchart LR
  subgraph Ingest
    SDK[Collector SDK] --> API[FastAPI ingest - v1-events]
    HB[Heartbeat dead-man] --> API
  end
  subgraph Offline
    DS[Dataset streams] --> INJ[Synthetic drift injector]
    INJ --> SDK
  end
  API --> PG[(Postgres)]
  API --> PROM[Prometheus]
  API --> WK[Worker scheduler]
  WK --> DR[Drift engine - PSI KS MMD chi2 JS]
  WK --> QU[Quality - heuristics and LLM judge]
  WK --> CO[Cost ledger]
  DR --> AL[Alert engine - hysteresis dedup cooldown]
  QU --> AL
  CO --> AL
  AL --> RC[Root-cause attribution]
  AL --> RG[Retraining trigger policy]
  RC --> PG
  DR --> PG
  PG --> GRAF[Grafana dashboards]
  PROM --> GRAF
  PG --> ME[Meta-eval scorecard - TPR FPR TTD precision-at-alert]
  ME --> GRAF
```

## Tech stack

Python 3.11, PyTorch (MMD kernel math, embedding drift), NumPy/SciPy for detector math, FastAPI + Pydantic v2, SQLAlchemy 2 + Postgres 16, Prometheus + Grafana (self-hosted in Docker), Docker Compose, pytest + ruff, GitHub Actions CI. Optional: River (streaming drift baselines ADWIN/DDM) and Alibi Detect (cross-validation of our detectors).

## Models, baselines, and rationale for each

We monitor a deployed fraud/risk scorer and an LLM triage summarizer, and run:

- **PSI (population stability index).** Quantile-binned divergence vs frozen reference. Chosen because it is the industry lingua franca (risk/finance), cheap, and auditable per-bin. Thresholds (0.1/0.25) are *seeds*, re-chosen from meta-eval ROC.
- **Two-sample KS (Smirnov).** Distribution-free, sensitive to CDF shifts PSI's binning hides. For LLM numeric metadata (latency, score histograms).
- **MMD with permutation null (Gretton et al., kernel two-sample test).** Multivariate, catches correlation/covariance drift marginal tests miss; PyTorch computes kernel matrices; permutation test gives an honest p-value at a chosen alpha. Expensive -> run at coarse cadence on subsamples.
- **Cramer chi-square stability (population-stability variant) and Jensen-Shannon divergence.** For categorical features and LLM intent/label distributions where PSI binning is meaningless.
- **Quality scorers.** (a) Reference-free heuristics: length z-score, repetition n-gram rate, schema compliance, empty/refusal rate - free, fast, no bias. (b) LLM-as-judge pairwise scoring - stronger agreement with humans but carries documented biases (position, verbosity, self-enhancement; MT-Bench, Zheng et al., arXiv:2306.05685). Mitigations: swap-position consensus, verbosity-length regression check, temperature-0 self-consistency, and weekly calibration against the 400 human-labeled pairs. Judge model runs locally in Docker or via a free-tier-capped API; cost is metered as its own line item.
- **Baselines to beat:** Evidently and Alibi Detect default configurations on the same episodes; naive fixed-threshold alerts. The scorecard reports ours vs theirs.

## Evaluation metrics, error analysis, success targets

All numbers below are **targets**, never achieved results.

- **Detection TPR** at episode magnitude "medium": target >= 0.90 within <= 3 evaluation windows.
- **False-alarm rate**: target <= 2 alerts/detector/week on real streams; <= 1/detector/week on clean control streams (this is the honest FPR, at fixed alpha).
- **Time-to-detect (TTD)**: median target <= 2 windows; reported per drift type (gradual will be worst - that is expected and quantified).
- **Precision@alert**: fraction of alerts matching a ground-truth episode; target >= 0.70 for high-severity tier.
- **Detector AUC** (score vs episode ground truth) per drift type/magnitude: report full grid; threshold = point satisfying the FPR budget with max TPR.
- **Error analysis:** confusion per drift type (missed gradual vs caught sudden); false-alarm taxonomy into seasonality confusion, small-bin noise, window-boundary artifacts; missed-episode autopsy pinned to detector assumptions (marginal vs multivariate).
- **End-to-end:** ingest p95 < 25 ms (TARGET), 100% cost coverage of LLM events, judge-human agreement >= 0.75 Cohen-adjacent metric on calibration set (TARGET).

## Deployment design (latency, cost, scaling, monitoring)

Local: `docker compose up` = api + worker + Postgres + Prometheus + Grafana. AWS, $0: one **EC2 t3.micro** running the compose stack. Free-tier ceilings to respect (verify current terms at deploy time; post-2025 accounts may be on the credits-based plan): EC2 750 h/month (legacy plan) or credits (~$100 + $100, 6-month window); **SQS** 1M requests/month (always free); **Lambda/API Gateway** 1M requests + 400K GB-s / 1M calls (always free); **S3** 5 GB storage; **CloudWatch** basic metrics free - we self-host metrics instead, so CloudWatch stays optional. Scaling path: buffer events through SQS, move ingest to Lambda at API Gateway rates, split worker to a larger instance; Postgres -> RDS only when free credits expire. Monitoring the monitor: Prometheus alert on ingest lag, worker heartbeat staleness, Postgres row-rate collapse, and a weekly meta-eval cron that fails loudly if detectors degrade.

## Risks, failure modes, mitigations

- **Alert fatigue** -> per-detector weekly FPR budget enforced by meta-eval; hysteresis + cooldown + dedup; severity tiers so only precision >= 0.7 alerts page.
- **Silent collector failure** (SDK drops events, worker crashes, Postgres full) -> dead-man heartbeat: worker alerts if no heartbeat in N minutes; row-rate collapse detector; client-side counter reconciled against server counts hourly; API request counters from Prometheus compared to DB inserts.
- **Drift vs seasonal confusion** -> day-of-week/time-of-day aware baselines (compare window to seasonal reference, not global), STL-style residual monitoring on temporal streams; airline dataset is the deliberate test case; recurring-drift episodes in meta-eval quantify this failure mode.
- **Judge bias/cost runaway** -> position/verbosity checks, local judge model, cost metering on the judge itself.
- **Free-tier overrun** -> everything self-hosted; AWS surface limited to one micro instance; no managed observability vendors.
- **Detector math bugs** -> closed-form unit tests (PSI identical == 0, JS bounds), property tests, cross-check vs Alibi Detect on shared fixtures.

## Week-by-week plan

- **Week 1 - Spine.** Schemas, ingest API + SDK, Postgres store, compose stack, Prometheus metrics, heartbeat dead-man. Ship: end-to-end event write on Airline + CreditCard streams; CI green.
- **Week 2 - Drift engine.** PSI, KS, chi-square/JS, MMD+permutation; reference/sliding windows; unit tests with analytic fixtures. Ship: drift records on real streams, no alerts yet.
- **Week 3 - Quality, cost, alerts.** Heuristic + judge scorers (with bias checks), cost ledger, alert engine with hysteresis/dedup/cooldown, Grafana dashboards provisioned. Ship: first live dashboards on Covertype + LLM triage replay.
- **Week 4 - Meta-evaluation.** Injector (sudden/gradual/recurring/label-shift/anomaly-burst, 3 magnitudes, 90 injected episodes over 6 streams + clean control windows), detection matching, scorecard (TPR, FPR/week, TTD, precision@alert), threshold re-selection from measured ROC, retraining-trigger policy, root-cause attribution v1. Ship: detector scorecard doc.
- **Week 5 - Deploy and soak.** AWS EC2 single-box deploy, 5-day soak on replayed streams, alert-disposition labeling, load test to ~500 events/s target ceiling, harden failure detectors, finalize README/report with target-vs-soak numbers.

## Repository layout

```
ai-model-observatory/
  README.md  LICENSE  Makefile  Dockerfile  docker-compose.yml  pyproject.toml
  requirements.txt  .env.example  .gitignore
  docs/            architecture.md  evaluation-plan.md
  deploy/          prometheus/  grafana/
  src/model_observatory/
    config.py  worker.py
    collect/   schemas.py sdk.py heartbeat.py
    store/     models.py repository.py
    drift/     psi.py ks.py mmd.py categorical.py windows.py engine.py
    quality/   heuristics.py judge.py scorer.py
    cost/      ledger.py
    alerts/    rules.py dedup.py notifier.py
    rootcause/ attribution.py segments.py
    inject_synthetics/ corruptions.py streams.py ground_truth.py
    meta_eval/ matching.py scorecard.py report.py
    api/       app.py
    dashboards/ build.py  grafana/observatory.json
  tests/       one file per behavior
```

## Resume bullets

- Built a self-hosted AI observability service (FastAPI, Postgres, Prometheus/Grafana, Docker on AWS free tier) implementing PSI, KS, MMD, chi-square, and Jensen-Shannon drift detectors plus LLM quality/cost scoring from scratch for 6 production-like streams, targeting >=90% drift-detection TPR within 3 windows and >=0.7 precision@alert against 90 injected ground-truth episodes across 6 streams plus clean controls.
- Designed a meta-evaluation harness that validates the monitor itself - synthetic sudden/gradual/recurring drift injection with a per-detector false-alarm budget (target <=2/week), measured time-to-detect (target median <=2 windows), seasonality-confusion analysis, and automated root-cause attribution with retraining triggers.

## Stretch goals

- Streaming detectors (River ADWIN/DDM comparison) and online window selection.
- Embedding-space drift for LLM text via sentence embeddings + torch MMD (CVSD-style).
- STL decomposition residual monitoring as a seasonal-aware detector tier.
- LLM-generated incident narratives from the root-cause bundle; Slack/Teams notifier.
- Closed-loop auto-retrain: trigger launches a training job in GitHub Actions and gates promotion on champion-challenger eval.
- OpenTelemetry GenAI semantic-convention ingest adapter.
- Publish a benchmark report comparing our detector suite vs Evidently/Alibi Detect defaults on the same episode corpus.
