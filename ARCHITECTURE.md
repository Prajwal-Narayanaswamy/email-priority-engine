# Architecture Decisions

## Problem Statement
Enterprise inboxes generate thousands of emails daily, burying time-sensitive
communications. This pipeline classifies email priority, extracts calendar-worthy
events, and monitors model performance over time — fully locally, with no data
leaving the machine.

## System Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                        DATA LAYER                               │
│                                                                 │
│  Enron .tar.gz → [Prefect: ingest_flow] → Parquet (processed) │
│                         ↓ Pydantic validation                   │
│               [Prefect: feature_flow] → Feature parquet         │
│                         ↓                                       │
│       Data artifacts stay local and gitignored (ADR-017)        │
└─────────────────────────────────────────────────────────────────┘
                          ↓
┌─────────────────────────────────────────────────────────────────┐
│                      TRAINING LAYER                             │
│                                                                 │
│  [Prefect: train_flow]                                          │
│    → MLflow: log params, metrics, artifacts, model              │
│    → MLflow Model Registry: register best model                 │
│    → ONNX export of best model                                  │
│                                                                 │
│  [Prefect: evaluate_flow]                                       │
│    → F1, Precision, Recall, ROC-AUC, confusion matrix          │
│    → Evidently: baseline report on training data                │
│    → HTML evaluation report saved to /reports                   │
└─────────────────────────────────────────────────────────────────┘
                          ↓
┌─────────────────────────────────────────────────────────────────┐
│                      SERVING LAYER                              │
│                                                                 │
│  FastAPI (Docker)                                               │
│    POST /predict        → single email prediction               │
│    POST /predict/batch  → batch prediction                      │
│    GET  /health         → liveness probe                        │
│    GET  /metrics        → Prometheus metrics                    │
│                                                                 │
│  Model loaded from MLflow registry at startup (not per-request) │
│  All predictions logged to SQLite for drift monitoring          │
└─────────────────────────────────────────────────────────────────┘
                          ↓
┌─────────────────────────────────────────────────────────────────┐
│                    MONITORING LAYER                             │
│                                                                 │
│  Evidently (background service)                                 │
│    → Compares live prediction inputs vs training distribution   │
│    → Drift report every 500 predictions or 1 hour              │
│    → Alert threshold: drift in >20% of features                │
│                                                                 │
│  Prometheus scrapes /metrics every 15s                          │
│  Grafana dashboard (M2): latency, volume, score, model version  │
└─────────────────────────────────────────────────────────────────┘
                          ↓
┌─────────────────────────────────────────────────────────────────┐
│                      CI/CD LAYER                                │
│                                                                 │
│  GitHub Actions on push to main:                                │
│    1. ruff lint + black format check                            │
│    2. pytest (unit + integration)                               │
│    3. If tests pass + drift alert exists → trigger retrain      │
│    4. If new model beats champion on F1 → promote in registry   │
│    5. Rebuild and push Docker image                             │
└─────────────────────────────────────────────────────────────────┘
```

## Decision Log

### ADR-001: Prefect over Airflow
Airflow requires a metadata DB + scheduler + webserver. Too much overhead for a
solo project on WSL. Prefect runs with zero infrastructure locally. Both are
orchestrators — the concepts transfer. Documented in README for interviewers.

### ADR-002: Local MLflow, not cloud
Zero cost. Sufficient for portfolio. Mitigate lack of shareability with screenshots
and exported HTML reports committed to /reports. MLflow UI screenshots in README.

### ADR-003: LightGBM as primary model, not neural
Faster iteration. Handles sparse TF-IDF features well. Interpretable feature
importance. DistilBERT is a stretch goal only after LightGBM baseline hits F1 ≥ 0.70.
Do not start neural models before baseline is solid.

### ADR-004: Subject-only NLP, not full email body
Enron body text is noisy — forwarded threads, signatures, legal disclaimers.
Subject line is a cleaner priority signal. Reduces dimensionality significantly.
Full-body NLP added only if subject-only F1 plateaus below 0.70.

### ADR-005: Heuristic labels (no ground truth)
Enron has no priority labels. Label definition:
  priority=1 if: sender is in known leadership list OR subject contains urgency keywords
  Urgency keywords: ["urgent", "asap", "immediately", "deadline", "action required",
                     "time sensitive", "eod", "eow", "by end of"]
  Source of truth: src/labels/labeling.py
  This is a documented limitation. Mentioned explicitly in README and reports.

### ADR-006: SQLite for prediction logging
Overkill would be Kafka or PostgreSQL. SQLite is sufficient for a local serving layer
logging predictions for drift input. Swap to PostgreSQL if serving goes to production.

### ADR-007: ONNX export (deferred: NOT STARTED; dependencies in the optional `onnx` extra, ADR-017)
Demonstrates understanding of edge/on-device inference constraints. Relevant for
Apple ML roles and any embedded/mobile ML position. LightGBM → ONNX via
sklearn-onnx. Validated by running inference through onnxruntime.

### ADR-008: Feature-layer engineering rules
Decisions for the Features stage (src/features/features.py):
- Sender normalization (extract addr-spec from the From header) is applied in
  feature engineering ONLY. Labels per ADR-005 remain keyed to the raw `from`
  header — the 3,526 positives are not recomputed. sender_frequency and
  sender_is_leadership use the normalized address; labeling does not.
- TF-IDF fitting is deferred to train_flow. The features layer only exposes
  fit_subject_vectorizer() and transform_subjects(); the vectorizer is fit on
  the training split to avoid label/data leakage. It is NEVER fit on the full
  dataset. The feature parquet holds the 8 tabular features, not TF-IDF columns.
- Unparseable dates produce sentinel -1 for hour_of_day and day_of_week, not NaN.
- TF-IDF output is stored as scipy sparse matrices, never dense float32 columns
  (517,401 x 100 dense ≈ 200MB, risks OOM on a 5.6GB host). Documented in the
  transform_subjects() docstring.
- features.py follows the same pattern as ingest.py: pure functions with no
  Prefect dependency. Prefect wrappers live in src/tasks/ and src/flows/.

### ADR-009: Label leakage in the with-keyword-features run
`urgency_keyword_count` and subject TF-IDF directly encode the ADR-005 labeling
heuristic, so the model reads the same inputs the label was derived from. Measured
consequence: test F1 = 1.00 on 517,401 rows. The run reproduces the labeling rule
rather than predicting an unseen outcome, and F1 reaching 1.00 immediately (reported
best_iteration = 1) is the expected signature of that, not a training bug.

Path A, chosen deliberately: DOCUMENT the leakage, do not "fix" the features. The run
is retained in the MLflow experiment as a labelled leakage example so the leak stays
visible and measured, and the known-limitation tag is attached to the run. Removing the
leaking features would destroy the demonstration that the leak exists and was caught.
`behavioral-only` is the production candidate — see ADR-010.

Evidence note: the F1=1.00 result and ADR-005 together establish the leakage. The
`diag_early_stopping.py` throwaway diagnostic confirmed only that the custom early-
stopping metric is wired correctly (invoked every iteration, reported as the sole
metric `f1_pos`); it did not run to completion and is not the basis for this ADR.

### ADR-010: behavioral-only is keyword-clean, leadership-leaky (amended 2026-10-06)
**Status:** Superseded by ADR-013
See ADR-013: candidate designation superseded; behavioral-only is a serving/monitoring reference only.
See ADR-012: all earlier performance metrics are superseded by confirmed duplicate leakage.
`behavioral-only` (7 tabular features, no `urgency_keyword_count`, no subject TF-IDF)
is clean of the KEYWORD channel but NOT of the leadership channel: it retains
`sender_is_leadership`, which is a direct readout of half the ADR-005 label rule
(leadership OR keyword). It is therefore NOT a production candidate until the
leadership-free variant (ADR-011) is trained and evaluated. The original
"production candidate" designation (2026-09-29) is superseded by this amendment;
the variant is retained as a measured example of partial leakage, same Path-A
treatment as ADR-009.

Evidence (read-only checks on the full 517,401 rows and the saved artifact):
- `sender_is_leadership == 1` implies `priority == 1` in all 732 rows, zero
  exceptions; 732 + 2,794 = 3,526 positives, so ~21% of positives are separable
  by this one feature alone.
- The saved model's single tree splits on `sender_is_leadership` at its ROOT
  (threshold ~0, gain 3.1M = 27.4% of total gain), ahead of `sender_frequency`
  (13.2%). `subject_length` leads on gain (53.5%) — see the ADR-011 caveat.
- Consequence: the test F1 = 0.12 mixes genuine behavioural signal with
  leadership-channel recall and must not be quoted as an honest-model number.
  The evaluation report separates the two with leadership-slice metrics.

Measured on the held-out test split (77,611 rows): F1 = 0.12, ROC-AUC = 0.85.

Low F1 is EXPECTED and is not grounds for further model work. The labels are heuristic
(ADR-005) and behavioural signals alone cannot perfectly recover a keyword-derived
label: at 0.68% prevalence, "who emails me, when, and how deep is the thread" is a
weak proxy for "did this subject contain an urgency keyword". Reporting the F1 without
this context would misrepresent the model as broken.

ROC-AUC = 0.85 shows ranking signal, but that reading is now qualified: part of it
comes through the leadership channel (see evidence above), which the
leadership-slice metrics in the evaluation report separate out. The F1/ROC-AUC
gap still indicates the 0.5 hard threshold is poorly calibrated for this base
rate, so threshold selection and PR-AUC belong in the evaluation-stage report
before anyone calls this model weak.

RESOLVED 2026-10-06 (was OPEN): best_iteration = 1 is explained, not a bug.
The artifact's own `evals_result_` shows 101 rounds ran with val F1 peaking at
round 1 (0.115967, never beaten), so early stopping halted at 1+100 correctly;
then `lgb.train()` re-serialized through `model_to_string()` with
`num_iteration=None` (the default unless `keep_training_booster=True`), which
saves the best iteration only — verified empirically on LightGBM 4.7.0. The
artifact is one tree by construction of the pipeline. Whether later trees
would have added RANKING signal (F1@0.5 never improved, but PR-AUC might have)
is tested by the diagnostic retrain, not by relitigating early stopping.

### ADR-011: third variant "no-label-inputs" (planned, not trained)
See ADR-013: whether to pursue this variant remains a pending decision.
A third training variant excluding every direct label input: 6 features —
`sender_frequency`, `hour_of_day`, `day_of_week`, `subject_length`,
`has_question_mark`, `thread_depth` (drops `sender_is_leadership` AND
`urgency_keyword_count`; no TF-IDF). Rationale: ADR-010 shows behavioral-only
leaks through the leadership channel; this variant removes it, so its score
measures behavioural recovery of the heuristic without either direct channel.

Caveat, stated before training: `sender_frequency` and `subject_length` may
still proxy label inputs (frequent senders overlap leadership; subject length
may correlate with keyword-bearing subjects), so even this variant's results
measure recovery of a heuristic, not true urgency. Report them with that
framing, never as production-ready priority prediction.

Status: scoped only — no code, no training run. Training it is out of scope
for the evaluation stage; it is the defined next step if a production
candidate is still wanted after this evaluation lands.

### ADR-012: Exact-key deduplication and grouped split (approved, not implemented)
**Context:** Read-only checks confirmed that 76.8% of the 517,401 rows share
`(from, subject, date)` with another row (78.8% of positives). In the seed-42
random split, 66.9% of validation rows (71.1% of validation positives) had an
identical email in train. After exact deduplication plus a random stratified
split, 28.3% of validation rows (30.4% of positives) still share an exact
`(from, subject)` pair with train, and 59.7% (61.2% of positives) share a
normalized subject. Exact deduplication alone is therefore insufficient to
evaluate generalization to unseen sender/subject groups.

**Decision:**
- Deduplicate by exact `(from, subject, date)`, keeping the first row in input
  order, BEFORE `engineer_features`, so `sender_frequency` counts unique emails.
  `from` remains raw in these keys, matching the measured analysis. The
  sender-normalization check found 2,430 of 517,401 rows where raw `from`
  differs from `normalize_sender(from)`, but both keys retain 251,741 unique
  emails (difference 0) and 1,494 positives. The raw dedupe key is confirmed.
- Group key is `(from, normalized subject)`. Normalize subjects by lowercasing,
  repeatedly stripping leading `RE:`/`FW:`/`FWD:`/`REW:` markers, collapsing
  whitespace, and stripping surrounding whitespace. Missing subjects map to
  the empty string, matching the feasibility check.
- Split with `StratifiedGroupKFold(n_splits=20, shuffle=True, random_state=42)`:
  folds 0-13 train, 14-16 validation, 17-19 test. Training, evaluation, and
  diagnostic reconstruction must share the same split function and group policy.
  Do not select folds based on scores or positive counts.
- Extend the split-reproducibility gate to check strategy/version, seed,
  deduplication policy, row and positive counts, and a membership fingerprint.
  Abort on mismatch before tuning thresholds or interpreting diagnostic scores.
- Derive `scale_pos_weight` at runtime from the training labels as
  `train_negatives / train_positives`, and log it. This supersedes the hard-coded
  145.7: the measured new training split gives 175,174 / 1,045, about 167.6.

**Measured outcome:** Exact-key deduplication retained 251,741 rows and 1,494
positives, including 295 leadership positives. No key group has mixed labels.
The grouped split produced:

| Split | Rows | Positives | Leadership positives |
|---|---:|---:|---:|
| Train | 176,219 | 1,045 | 175 |
| Validation | 37,761 | 224 | 60 |
| Test | 37,761 | 225 | 60 |

Zero `(from, normalized subject)` group overlap between all pairs of splits.

**Consequences:** Every earlier training and evaluation metric was measured on
a duplicate-leaky split and is superseded: F1 0.12, ROC-AUC 0.85, tuned threshold
0.9121, test F1 0.3765, and the tree-count curve must not be quoted as current
performance or compared against the new split. Preserve historical runs and
artifacts, but tag old MLflow runs `superseded` with the duplicate-leakage reason
and legacy data/split provenance. Rerun deduplication -> features -> training ->
evaluation -> diagnostic -> Evidently before drawing model conclusions or
choosing a tree count. Validation and test are thin (224/225 positives;
164/165 non-leadership positives), so evaluation must report confidence intervals.

**Known limitations:**
- Same-subject overlap across different senders remains; grouping by sender
  and normalized subject does not guarantee subject-only disjointness.
- Empty-subject senders form large single groups; the largest has 1,291 rows.
- `sender_frequency` is computed over all unique emails, including held-out
  ones; that existing transductive leakage is retained and disclosed.
- Labels remain heuristic (ADR-005), not independently assessed true urgency.
  Non-leadership positives are keyword labels by construction.

**Out of scope:** Early stopping, feature definitions, model settings other
than the explicitly approved runtime class-weight derivation, and variants.
No training-v2 ADR, new variant, or model promotion in this pass. This ADR
records the approved design only; pipeline code and stored models are unchanged.

### ADR-013: Clean-split evaluation — behavioral-only is a reference, not a production candidate
**Context:** ADR-012's deduplication and grouped split are implemented and
verified. Clean behavioral-only training run `7189707b198f47748f89965712eee4bc`
was first evaluated in run `db09d4a9c99040b2aefd2d374982410c`; Step 2c run
`559ccf6356494eecabb332c47eff2105` adds the baseline and cluster intervals.
The split/provenance gate passed; the saved model contains 1,886 trees.
Full suite verified in the user's WSL terminal: 263 passed.

**Evidence:**
- At the validation-selected threshold (~0.9943), the model flags exactly
  the 60 leadership rows in BOTH validation and test, identical to the
  leadership-only rule. Test precision=1.0, recall=0.267, F1=0.421,
  flag rate=0.00159; validation F1=0.423. Non-leadership F1=0.
- Non-leadership test PR-AUC=0.032 against prevalence ~0.0044 (about 7x
  chance). Validation non-leadership probes range 0.012-0.021 against
  prevalence 0.00435 (about 3-5x chance): weak behavioral ranking signal,
  not useful non-leadership recall at the chosen operating point.
- All-row validation PR-AUC: 0.293 at 1 tree, 0.322 at 1,000, 0.318 at
  1,886. Validation ROC-AUC: 0.795 at 1 tree versus 0.786 at 1,886.
  The tree-count curve is flat/non-monotonic rather than showing sustained
  gains; small differences are treated as within noise, not as established
  improvements. No paired tree-count comparison has been performed; Step 2c's
  intervals compare the saved model against the rule, not different tree counts.
- A 2,000-round diagnostic without early stopping reproduced the artifact's
  validation PR-AUC at 1,886 trees with gap ZERO; no deterministic retry.
  Evidently reported 0/7 drifted columns with a 50k train reference versus test.
- PRE-REGISTERED expectation: CONFIRMED descriptively. Non-leadership PR-AUC
  at 1,000 trees fell from 0.643 on the superseded leaky split to ~0.021 on
  the clean split, and the clean tree-count curve is flat. This historical
  contrast is NOT a controlled comparison: validation set and scale_pos_weight
  also changed (along with deduplicated training data/sender frequencies).
  It does not prove duplicates alone caused the earlier climb. Leaky-run
  scores remain superseded, not comparable current-performance benchmarks.

**Decision:**
- behavioral-only is NOT a production candidate for urgency prediction.
  ADR-010's original candidate designation is superseded. It stays the
  reference model for the serving and monitoring stages, explicitly documented
  as reproducing the leadership half of the label rule plus weak behavioral
  signal. Reference status does not establish genuine urgency prediction.
- F1 ~0.42 must NEVER be quoted without the leadership-only-rule baseline,
  its identical predictions at this threshold, and non-leadership F1=0.
- Training-v2 with early stopping on PR-AUC is NOT pursued: there is no
  convincing evidence that more trees help. Do not select a new tree count,
  replace the saved model, or change early stopping based on this curve.
- Variant 3 (ADR-011, no-label-inputs): decision pending; no implementation
  or training authorized by this ADR.

**Step 2c uncertainty results:** Test-only 95% percentile cluster bootstrap,
1,000 resamples, seed 42, 26,676 `(from, normalized subject)` groups; zero
skipped resamples for all metrics. Threshold fixed at 0.9943359717873594.

| Test metric | Point estimate | 95% cluster interval |
|---|---:|---|
| Precision | 1.000 | [1.000, 1.000] |
| Recall | 0.267 | [0.114, 0.480] |
| F1 | 0.421 | [0.205, 0.649] |
| All-row PR-AUC | 0.327 | [0.188, 0.514] |
| Non-leadership PR-AUC | 0.032 | [0.006, 0.087] |

Non-leadership prevalence is ~0.0044. Leadership-only baseline: F1=0.421,
PR-AUC=0.271. Paired model-minus-baseline F1=0.000 [0.000, 0.000]
(identical predictions); PR-AUC=+0.056 [+0.013, +0.104]. Precision=1 with
interval [1,1] is by construction for these leadership-only predictions,
since leadership implies priority in the heuristic labels, not evidence of
perfect urgency recognition. The positive paired PR-AUC interval supports
ranking value over this rule under the specified resampling procedure.

Ranking value over the rule is supported, but no usable operating point exists
past the leadership rows. At the chosen threshold non-leadership recall/F1
remain zero; ranking improvement does not add classification gain here.

**Consequences:** Serving and monitoring may demonstrate the MLOps stack
using this documented reference model; they must preserve its limitations
and label-rule baseline. This decision does not itself implement those stages.

**Known limitations:**
- Only about 164 non-leadership positives per held-out split (164 validation,
  165 test); the measured recall/F1 and non-leadership AP intervals are wide.
- Intervals condition on the saved model and fixed validation-selected
  threshold. They do not cover training or threshold-selection variability,
  and precision [1,1] is not a future-email precision guarantee.
- No paired tree-count comparison was done. "Within noise" remains a working
  interpretation of the validation curve, not a significance test or proof
  that tree counts are equivalent; these model-vs-rule CIs do not change that.
- Rows within sender/subject groups are correlated; the measured intervals
  resample whole groups rather than treating individual emails as independent.
- Heuristic labels, leadership-label leakage, potential sender-frequency and
  subject-length proxies (ADR-011), cross-sender subject overlap, and frequency
  computed using held-out emails remain as disclosed in ADR-012.

### ADR-014: Serving contract and decisions (approved and implemented; registered as `email-priority` version 1 with alias `champion`)
**Context:** A minimal API exists (`GET /health`, `POST /predict`,
`GET /model-info` in `src/serving/`). It serves the ADR-013 reference model
and departs from the architecture diagram above:
- The model is loaded by training run ID via a LoggedModel search, not from the
  MLflow registry (no `register_model` exists in the code).
- No prediction logging (ADR-006 SQLite), no `/metrics`, no `/predict/batch`,
  no Docker image, no ONNX export.
- The threshold is read from the evaluation run's `tuned_threshold` param, and
  the `sender_frequency` lookup is an unversioned, untracked JSON file.
- Earlier text calling behavioral-only "the production candidate" (ADR-010
  and the line pointing to it) is left as history; ADR-010 is superseded by
  ADR-013.

**Decisions:**
1. **Training-serving parity.** Serving reuses the `src/features/features.py`
   functions for six of the seven features (confirmed in `build_feature_row`).
   A parity test on real rows from `data/features/features.parquet` guards that
   the serving path reproduces the stored offline features exactly.
2. **Versioned sender_frequency lookup.** The lookup artifact embeds the
   parquet sha256, row count and build date. Startup fails on a hash mismatch.
   It is logged to a NEW MLflow run (`serving-artifacts`) carrying
   `source_run_id`; it is never written to the finished training run.
3. **Registry with alias.** The reference model is registered once as
   `email-priority` with alias `champion`. This is documented as reference-only
   per ADR-013; the future CI/CD stage promotes by moving the alias. The
   registered version carries tags `tuned_threshold`, `threshold_source_run`,
   `lookup_sha256`, `lookup_run_id`, `split_fingerprint` and `source_run_id`.
   Serving loads `models:/email-priority@champion` through a `MODEL_URI`
   environment variable, with NO automatic fallback to run-ID loading: a
   missing alias fails startup.
4. **Score, not probability.** The response field `probability` is renamed
   `score` and documented as an uncalibrated score inflated by
   `scale_pos_weight`. The caveats state that, on the held-out test split, the
   flagged rows were exactly the leadership-sender rows (60 of 60; test F1 about
   0.42, same as the leadership-only rule; non-leadership F1 0), and that this is
   an empirical property of that split, not a guarantee. The full caveats are
   returned only by `/model-info`; `/predict` returns a one-line `note`.
   (Corrected 2026-11-01: an earlier draft said the flag "equals the
   leadership-only rule" at the tuned threshold, which a live request disproved:
   `kenneth.lay@enron.com`, `RE: budget?` scored 0.5446 against a 0.9943
   threshold and was not flagged.)
5. **Fail loudly.** Startup fails if the model, threshold or lookup is missing
   or the lookup hash mismatches. No degraded or partial serving mode.

**Known limitations:**
- Unseen senders default to `sender_frequency` 1, and a known sender's stored
  count excludes the incoming email, whereas training counts included the email
  itself. Serving is therefore off by one relative to training for new emails
  from known senders. A seen-once sender and an unseen sender look identical.
- A parity test on historical rows cannot detect this, because those rows are
  already counted in the lookup.
- `sender_frequency` was computed over all unique emails including held-out
  ones (ADR-012), and the lookup is a static training snapshot.
- On the held-out test split the reference model's flags coincided with the
  leadership-only rule (ADR-013), but that is not a property of arbitrary
  inputs: a leadership sender's email can score below the threshold. Registry
  promotion does not make it a production model.
- MLflow internals create default clients (for example the registry store's
  `create_model_version` builds `MlflowClient()`), which ignore a client's
  explicit URI and read the global tracking and registry URIs. With
  `MLFLOW_TRACKING_URI` unset the default is the `./mlruns` file store, which
  MLflow 3.x refuses. Every entry point (serving startup, registration and
  lookup-logging scripts) therefore calls `configure_mlflow(config.TRACKING_URI)`
  before creating any client, and the Docker container's environment must set
  `MLFLOW_TRACKING_URI` (or run the same entry points). Found when the first
  `--apply` failed and left an empty registered model, which a re-run now reuses.
- Registered versions point at an absolute WSL artifact path
  (`/home/<user>/code/project-a/mlruns/<exp>/models/<model_id>/artifacts`,
  recorded in the tracking DB). A container or another machine cannot load them
  as-is. How the model reaches a container (identical-path mount, a baked
  bundle, or an artifact-serving MLflow server) is a Docker-stage decision to
  be recorded in its own ADR.
- `lookup_sha256` is the sha256 of the lookup FILE bytes; the file's header holds
  the sha256 of the source PARQUET. Registration verifies the header against the
  current parquet, and startup verifies the file against the tag.
- Registration uses the MLflow client route (`create_model_version` with a
  `models:/<logged-model-id>` source), verified on a temporary DB to leave the
  finished LoggedModel's tags untouched; `mlflow.register_model` would add an
  `mlflow.modelVersions` tag to it.

**Out of scope for this pass:** Docker, `/predict/batch`, `/metrics`, SQLite
prediction logging and ONNX. Each needs its own approval.
*(ADR-018 later lifted `/metrics` and prediction logging for monitoring M1 and added the
`monitoring` compose profile in M2.)*

### ADR-015: Serving image and model bundle (approved; bundle code implemented; Dockerfile, compose and lock written; image built and verified 2026-11-17)
**Context:** The existing `docker/api/Dockerfile` and `docker-compose.yml` predate
the serving code: the `CMD` names a module that does not exist
(`src.serving.main:app`), `HEALTHCHECK` uses `curl` (absent in
`python:3.12-slim`), `pip install -e .` runs before the source is copied and
installs the whole project dependency list, there is no `.dockerignore` and no
non-root user, and the compose file pins an MLflow 2.x server against the
project's 3.15.1 store and wires monitoring services that have nothing to scrape.
ADR-014 also recorded that registered versions point at absolute WSL artifact
paths, so a container cannot load them from the registry as-is.

**Decisions:**
1. **Model bundle.** `scripts/export_model_bundle.py` resolves
   `email-priority@champion` (read-only against the registry) and writes a
   directory (default `./serving_bundle`, gitignored): `model/MLmodel`,
   `model/model.skops`, `sender_frequency.json`, `metadata.json` (model name,
   version, alias, threshold, all tags, sha256 of every payload file, library
   versions of the exporting environment, the model's own `requirements.txt`,
   export time) and `manifest.json` (sha256 of all four files). Export refuses if
   the lookup's sha256 differs from the registered `lookup_sha256` tag, and
   refuses to overwrite an existing bundle without `--force`.
2. **Verification, no fallback.** `MODEL_SOURCE` is `registry` or `bundle`, with
   no default; unset or unknown fails startup, and a failing source never falls
   back to the other. The bundle loader verifies that the manifest lists exactly
   the four files and that every hash matches, that `metadata.json` agrees with
   the manifest, that the tags are complete and the threshold valid (same checks
   as the registry source), and the app re-checks the lookup hash against the
   `lookup_sha256` tag. Both sources return the same `ServingMetadata`. The
   manifest detects corruption and accidental edits; it is not a signature, so
   whoever can rewrite the bundle can rewrite the manifest too.
3. **mlflow is dropped from the image.** In bundle mode the model is loaded with
   `skops.io.load`, trusting exactly the types in the bundle's `MLmodel`
   (`skops_trusted_types`), which is the call `mlflow.sklearn.load_model` makes.
   The condition was a parity test: the same bundle loaded both ways must give
   identical `predict_proba` (rtol 0, atol 1e-12). It holds on the 300-row
   fixture and on 2,000 real rows for the real model (local-only test), and a
   served Lay request returns the same score, 0.5446273611788119, as registry
   mode. A subprocess test asserts that importing the serving app imports neither
   mlflow, matplotlib, `src.training.train`, prefect nor evidently.
   `BEHAVIORAL_FEATURES` moved to `src/features/columns.py` (training re-exports
   it) so serving does not import the training module. Registry mode keeps
   mlflow and stays the local-development path.
4. **The image is generic.** It contains code and pinned dependencies only; the
   bundle is mounted read-only at run time (`MODEL_BUNDLE_DIR`). Alternative
   rejected: baking the model into the image. CI cannot reach the registry or
   the artifacts (they are local and gitignored), so a baked image could not be
   built or tested there, and every model change would force a rebuild.
5. **Dependencies.** `pyproject.toml` declares `skops` (previously only a
   transitive pin of full mlflow) and lists the API's runtime needs as a `serving`
   extra. An extra is additive on top of `[project.dependencies]`, so
   `pip install .[serving]` would still install prefect, mlflow and the rest; the
   image therefore installs `requirements-serving.lock`, compiled with
   `uv pip compile` from `requirements-serving.in` (a test keeps it identical to
   the extra) plus `requirements-serving.constraints.txt`. The lock has hashes, is
   for Python 3.12 on `x86_64-manylinux_2_28`, and holds 31 packages. lightgbm
   4.7.0, scikit-learn 1.9.0, numpy 2.5.2, pandas 2.3.3, scipy 1.18.0 and skops
   0.14.0 are pinned to the training environment recorded in the bundle's
   `metadata.json` (a test compares the lock with a committed copy of those
   versions); fastapi, pydantic, uvicorn, python-dotenv and pyyaml are pinned to
   the versions the serving tests ran against. The base image is
   `python:3.12-slim-bookworm` by tag (no digest yet). The remaining project
   dependencies are floors with no lock and are unchanged.
   `/model-info` reports `runtime_versions` and `bundle_versions`, and startup
   logs one WARNING if they differ (Python by major.minor, libraries exactly); a
   mismatch never blocks startup.
6. **Container hygiene.** Non-root user, `PYTHONUNBUFFERED`,
   `PYTHONDONTWRITEBYTECODE`, a strict `.dockerignore` (`.venv`, `data`, `mlruns`,
   `.git`, `.env`, logs, bundles), and a stdlib `HEALTHCHECK` (`urllib.request`
   against `/health`; startup blocks until the model loads, so a passing check
   means the model is ready).
7. **Compose scope: the `api` service only,** with the bundle mounted read-only,
   `MODEL_SOURCE=bundle`, a read-only root filesystem and a tmpfs for `/tmp`.
   The host port is `127.0.0.1:${API_PORT:-8000}` (added after Windows port 8000
   was found occupied by another service during verification).

**Out of scope:** MLflow server, Prometheus and Grafana services, `/metrics`,
prediction logging, `/predict/batch`, ONNX, and registry mode inside the
container. *(ADR-018 later lifted `/metrics` and prediction logging for monitoring
M1, and added Prometheus and Grafana as the `monitoring` compose profile in M2.)*

**Known limitations:**
- A bundle is a snapshot of one version: rolling back means re-exporting a
  different version, and nothing in the container follows later alias moves.
- The bundle contains the 20,312-sender lookup (real Enron addresses), so
  bundles and any image or volume holding one stay local and private.
- Library versions are pinned to what the model was logged with; a mismatch
  with the bundle is warned about, not refused.
- The lock targets one platform (linux x86_64, Python 3.12); an arm64 host needs
  its own lock.
- The Dockerfile copies the `src/serving`, `src/features` and `src/labels`
  packages whole, so `registry.py` and `registration.py` are in the image but
  need mlflow: `MODEL_SOURCE=registry` fails inside it (intended). A test checks
  that the copied packages are exactly the import closure of the app.
- The compose bind mount sets `create_host_path: false`, but on Docker Desktop
  with WSL that does NOT prevent Docker creating an empty root-owned
  `serving_bundle/` when the bundle is missing (observed 2026-11-17). Startup
  still fails safe: exit 3 with "bundle file manifest.json is missing in
  /bundle". Recovery: `sudo rm -rf serving_bundle`, then re-export. The test
  asserts only that the setting is present, not the behavior.
- The CI docker job was rewritten under ADR-016 (it now starts the container
  against a synthetic bundle).

### ADR-016: CI design (approved; workflow written, first GitHub run pending)
**Context:** The first `ci.yml` was a template. Its `retrain` job ran
`src.flows.promote_flow`, which does not exist, and on PR #3 and on main it was
green while doing nothing (no drift file in a checkout; the job was skipped on
PRs). Its docker job only built the image on `main`, never started it. Linting
skipped `scripts/`, the job-wide `MLFLOW_TRACKING_URI` pointed at a server nobody
runs, coverage went to a codecov step that cannot fail, and the Python patch
version floated unnoticed (CI ran 3.12.16, local 3.12.3).

**Decisions:**
1. **Triggers:** push to `main` and pull requests to `main`. A concurrency group
   per ref cancels superseded runs on PRs only. Every job has `timeout-minutes`,
   the token is read-only, there are no secrets, and actions are pinned to major
   versions.
2. **Three independent jobs, no `needs` chain:** `Lint`, `Tests`, `Docker image`.
   Branch protection is the gate, so a failure in one does not hide the others.
3. **Lint:** black, ruff and isort in check mode over `src`, `tests` and `scripts`,
   installed at exact versions equal to the maintainer's environment (black
   26.5.1, ruff 0.16.3, isort 8.0.1). Update the pins together with local tools.
4. **Tests:** `pip install -e ".[dev]"` on Python 3.12, `pytest -rs` (skip reasons
   are printed), junit and coverage XML uploaded as artifacts, no MLflow URI in
   the environment. The four local-only parity tests skip because the registry,
   lookup and features parquet are not in a checkout; nothing else may skip.
5. **Coverage floor:** `fail_under = 90` in `pyproject.toml`, enforced by
   pytest-cov whenever `--cov` is used (verified: a floor of 99 failed a run at
   95%). CI measured 94% before `build_lookup` was tested. Ratchet up, never down.
6. **Docker job:** run `tests/test_docker_files.py`, build `docker/api/Dockerfile`
   with buildx and a GitHub Actions layer cache, then an end-to-end smoke test
   without real data. `scripts/build_smoke_bundle.py` runs inside the freshly
   built image, so the synthetic LightGBM model is serialized with the lock's
   library versions, and verifies the bundle with the loaders the API uses. The
   container then starts read-only with all capabilities dropped; the job waits
   for the healthcheck and runs `scripts/smoke_check_api.py` (`/health`,
   `/model-info`, one `/predict`) and asserts the process is not uid 0.
7. **Python policy:** the supported minor is 3.12 (`requires-python =
   ">=3.12,<3.13"`). CI and the image float on the latest 3.12 patch; the
   reported results were produced on 3.12.3.

**Out of scope (each needs its own ADR):** deployment, pushing images to a
registry, retraining or drift-triggered jobs, any access to the MLflow registry or
`mlflow.db` from CI, scheduled runs, a Python version matrix, Codecov, and the
monitoring stack. *(ADR-018 added steps to the existing Docker job for the M1
log and `/metrics`, and in M2 the compose profile check, promtool and a Prometheus
target-up check; job names are unchanged.)*

**Known limitations:**
- The workflow has been validated as YAML and every script and test it uses has
  been run locally, but the workflow itself has not yet run on GitHub, and the
  Docker steps have not yet run anywhere.
- The compose file is checked statically only; the CI container uses the same
  hardening flags but is started with `docker run`.
- Unpinned transitive dependencies mean a test could change behavior between
  runs; the serving image is the only locked environment.

### ADR-017: Dependency regrouping (approved and implemented)
**Context:** The 2026-11-02 audit found that no code in `src/`, `scripts/` or
`tests/` imports `dvc`, `nltk`, `tqdm`, `onnx`, `onnxruntime`, `skl2onnx` or
`prometheus_client` (an import scan, at module level and inside functions). They
belong to stages that do not exist yet, yet every `pip install -e ".[dev]"`
pulled them and their transitive trees (about 250 packages in total).

**Decisions:**
1. **Removed:** `dvc`, `nltk` and `tqdm`. Data artifacts stay local and gitignored
   (`data/` is never committed), and there is no `.dvc/` directory or DVC
   remote. There was never a DVC ADR; the only mention was the data-layer line in
   the architecture diagram, which now says so. Re-adding DVC needs its own ADR.
2. **Optional extras:** `onnx` (`onnx`, `onnxruntime`, `skl2onnx`; ADR-007 is
   deferred). Install with `pip install -e ".[dev,onnx]"` when that stage starts.
   A `monitoring` extra (`prometheus-client`) was created here and removed by
   ADR-018: `prometheus-client` is now a core dependency and in the `serving`
   extra.
3. **Kept:** `evidently`, imported by `src/tasks/evaluate_tasks.py`
   (`evidently_baseline_task`).
4. **`requires-python = ">=3.12,<3.13"`.** Only 3.12 is tested; CI follows the
   latest 3.12 patch (ADR-016) and the reported numbers were produced on 3.12.3.
5. The serving import closure was unchanged at the time, so
   `requirements-serving.in` and the lock were untouched. ADR-018 later added
   `prometheus-client` to both.

**Consequences:** a smaller dev install and a smaller dependency-resolution
surface. `prometheus-client` and `tqdm` may still arrive as transitive
dependencies of other packages; they are no longer declared by this project.

## Feature Hypotheses
Every feature requires a hypothesis before implementation. Validate in EDA notebook.

| Feature | Hypothesis | Status |
|---|---|---|
| sender_frequency | High-frequency senders send more important mail | Unvalidated |
| sender_is_leadership | C-suite email = high priority by definition | Unvalidated |
| hour_of_day | Off-hours email may signal urgency | Unvalidated |
| day_of_week | Monday/Friday emails may differ in urgency | Unvalidated |
| urgency_keyword_count | Direct lexical signal for priority | Unvalidated |
| subject_length | Very short subjects may be urgent (terse = urgent) | Unvalidated |
| has_question_mark | Questions in subject may require action | Unvalidated |
| thread_depth | Deep threads are follow-ups, lower priority | Unvalidated |
| tfidf_subject_top100 | Sparse NLP features for content signal | Unvalidated |

Update Status column in EDA notebook. Remove features that show no signal.

*See ADR-018: `prometheus-client` moved into the core and `serving` dependencies and the `monitoring` extra was removed.*

### ADR-018: Monitoring M1 (prediction log, /metrics) and M2 (Prometheus, Grafana) (M1 merged; M2 verified locally on 2026-12-03, CI run pending)
Plan: `docs/plans/monitoring-m1.md` (source of truth for M1; M2 and M3 are outlined
there and not approved).

**Context:** ADR-006 already approves SQLite for prediction logging. ADR-015 and
ADR-016 listed `/metrics`, prediction logging and the monitoring stack as out of
scope for their stages. **This ADR lifts those items for M1 only** (log and
`/metrics`); Prometheus, Grafana and the drift service stay out until M2 and M3.

**Decisions:**
1. **Synchronous insert in `/predict`**, not a queue and writer thread. One SQLite
   connection per process (`check_same_thread=False`, `threading.Lock`), WAL,
   `synchronous=NORMAL`, `busy_timeout=50` ms. Any exception is counted in
   `prediction_log_failures_total{reason}` and the request still returns 200.
   Reasons: `open` (path missing or unwritable; reopen at most every 30 s, never
   per request; a skipped retry is not counted) and `write`. An unset
   `PREDICTION_LOG_DB` means logging is off. The model load stays first at
   startup and still aborts it; logging opens afterwards and can never abort it.
2. **Schema** (`PRAGMA user_version = 1`): `ts_utc`, `model_version`, the 7
   `BEHAVIORAL_FEATURES` (INTEGER, generated from the constant), `score`,
   `flagged`, `sender_seen_in_training`, `latency_ms`. No sender, subject or hash
   of either. `sender_seen_in_training` is logged because unseen senders get
   `sender_frequency` 1, which collides with the rarest trained senders.
3. **`/metrics`** is a plain route on a fresh registry per lifespan; labels are
   route templates and status codes only. The metric list is in the plan. Request series
   for every known route template (and `unmatched`) at status 200, 404, 422 and 500
   are created at 0 at startup, so the first burst after a restart is visible to
   `rate()` (found in M2 verification: lazily created series gave an empty p95 panel).
4. **Dependencies:** `prometheus-client` is a core dependency and in the `serving`
   extra (and so in the serving lock); the `monitoring` extra (ADR-017) is removed.
5. **Container:** the root filesystem stays read-only; the log lives on a Docker
   named volume at `/predictions` (not a WSL bind mount: WAL is unreliable on
   9p/drvfs). The image runs a single uvicorn worker.

**Known limitations (accepted):**
- **Residual privacy risk.** The 7 features include `sender_frequency` and
  `sender_is_leadership`, so someone holding the 20k-row sender lookup could
  sometimes match a near-unique frequency to a sender. The log is therefore
  handled like the bundle: private, gitignored (`data/predictions.db*`), never in
  an image or a CI artifact.
- **No pruning** in M1; rows are about 100-150 bytes.
- Counting only actual open attempts means a log that stays down for hours shows
  a slow `open` failure count (one per 30 s of traffic), not one per dropped row.

**Measured (this machine, `tmp_path` on the WSL ext4 disk, not a Docker volume):**
insert latency over 1000 inserts, three runs: p50 0.02-0.03 ms, p99 0.12-0.53 ms
(limit 5 ms), max about 20 ms (one slow insert per run, not investigated).

**Verified locally on 2026-12-03 (reported by the user, plan section 8):** full
suite 472 passed, coverage 95.41% (floor 90). Image built (127.9 s) with
`/predictions` owned by uid 10001. Compose on `API_PORT=8001`: healthy; after 3
predictions `api_requests_total{handler="/predict",status="200"}`,
`predictions_total` and `prediction_log_written_total` were each 3.0,
`model_info` carried the bundle sha256, the table columns matched the code with 3
rows, and `id -u` was 10001. Failure mode with `PREDICTION_LOG_DB=/nonexistent/x.db`:
`/predict` returned 200 and `prediction_log_failures_total{reason="open"}` was 1.0.
`docker compose down` was clean.

**M1 CI:** the new Docker-job steps (compose config, log write check, unwritable-path
container) ran in PR #7, which was merged with all checks green (reported by the user).

#### ADR-018, M2: Prometheus and Grafana (plan: `docs/plans/monitoring-m2.md`)
**Decisions:**
1. **Compose profile `monitoring`** with `prometheus` (`prom/prometheus:v3.16.0`) and
   `grafana` (`grafana/grafana:13.3.2`), pinned by tag (chosen from the GitHub
   latest-release API and Docker Hub tag checks on 2026-12-03; `v3.17.0` existed
   only as a release candidate). The `api` service is unchanged and
   `docker compose up api` starts neither. Host ports are bound to 127.0.0.1 and
   overridable (`PROMETHEUS_PORT`, default 9090; `GRAFANA_PORT`, default 3000).
2. **Prometheus** scrapes `api:8000` (the container port) every 15 s, keeps 7 days
   (and at most 500 MB) in the named volume `prometheus_data`, and its config is
   checked with `promtool` from the same image. This replaced a scaffold that
   targeted `api:8001`.
3. **Grafana:** the admin password comes from `GRAFANA_ADMIN_PASSWORD` in `.env`;
   there is no default, and an entrypoint guard makes Grafana exit 1 when it is
   empty (a `${VAR:?}` check could break `up api`). Anonymous access and sign-up
   are off; outbound analytics and update checks are off. The datasource and the
   dashboard are provisioned from files with fixed uids; data is in the named
   volume `grafana_data`.
4. **Dashboard** (`email-priority-reference-model`, 10 panels, titles say
   "reference model"; no F1 or accuracy): a caveat text panel, model version,
   request rate by handler and status (Docker health checks excluded), errors,
   `/predict` p50 and p95, a score heatmap, score quantiles with `model_threshold`
   as a dashed line (axis capped at 1), flagged rate, unseen-sender rate (both 0 to
   100%) and log failures by reason. A test checks that every metric and label name
   in a query is exported by `src/serving/metrics.py`.
5. **Hardening:** `cap_drop: ALL`, `no-new-privileges`, read-only root filesystems
   with writable named volumes only, config and dashboards mounted read-only, no
   docker socket.
6. **CI** (existing Docker job, no new job names): `docker compose --profile
   monitoring config -q`, `promtool check config`, and an end-to-end step that
   starts the pinned Prometheus image on a shared network with the running API
   container and requires the target to be `up` at `http://api:8000/metrics` and
   `predictions_total` to be at least 1.

**Pitfall found in verification, and its fix (`239addb`):** labelled series were
created lazily, so a series born with its first event has no earlier sample for
`rate()` to start from. 30 requests in one second after startup left the `/predict`
p95 panel empty, while a second, spread-out batch filled it. `Metrics` now creates
`api_request_duration_seconds` for every known route template (not `/metrics`) and
`api_requests_total` for statuses 200, 404, 422 and 500 at 0 at startup, and also
for `unmatched`. Statuses outside that list (405, for example) are still created
lazily.

**Verified locally on 2026-12-03 (reported by the user, `API_PORT=8001`):**
- Static tests in a bare environment (serving lock plus pytest only): 54 passed.
- `up api` starts only `api`. With no password, `up grafana` exits 1 with
  "GRAFANA_ADMIN_PASSWORD is empty: set it in .env".
- Prometheus: the api target is up at `http://api:8000/metrics`; `predictions_total`
  was 30 after 30 predictions; the failure counters were 0; `promtool` printed
  SUCCESS; with the API stopped for 40 s the target showed `down`.
- Grafana: 401 without credentials and 200 with; dashboard "Email priority API,
  reference model (ADR-013)" with 10 panels and `provisioned` true; datasource
  health OK; provisioning finished with no errors in the log.
- After the lazy-series fix and a rebuild: `api_request_duration_seconds_count{handler="/predict"}`
  was 0.0 at startup; after a 30-request burst in about 1 s,
  `rate(...[5m])` was 0.106 and the p95 panel drew.
- Users and hardening: api uid 10001, prometheus 65534, grafana 472 (`user: 472:0`);
  all three have a read-only root filesystem, `cap_drop: [ALL]`,
  `no-new-privileges:true` and ports bound to 127.0.0.1.
- Persistence: across `down` and `up` and several Prometheus restarts,
  `max_over_time(predictions_total[2h])` was 60, the peak from traffic sent before
  the restarts.

**Dashboard fixes after verification (`9aea16c`):** the request-rate panel excludes
`handler="/health"` (the Docker health check polls it every 30 s) and the score
quantiles axis has `max: 1`.

**Known limitations (accepted):**
- **Grafana runs as `472:0`**: uid 472 with the root group (gid 0), the image
  default. It is not restricted further in M2.
- No TLS anywhere (HTTP on 127.0.0.1) and no authentication on the Prometheus API;
  the Grafana admin password is a plain environment variable, visible in
  `docker inspect`.
- Grafana applies the admin password only when it first creates its database;
  changing `.env` later does not change an existing `grafana_data` volume.
- A heatmap cannot overlay the threshold, so the threshold is on the quantiles
  panel. Quantiles come from histogram buckets (coarse at low traffic; resolution
  near the 0.9943 threshold is `.99 .994 .996 .998 1.0`). The heatmap's
  rendering in Grafana 13 is not recorded as checked.
- Retention is 7 days and no alert rules exist (out of scope).
- Prometheus range queries need `curl -g` or URL-encoding (see the README).

**Not yet verified:** the new CI Docker-job steps (the profile config check,
promtool, and the Prometheus target-up check) have not run on GitHub. M3 (drift
service, traffic simulator) is NOT STARTED and needs its own approved plan.
