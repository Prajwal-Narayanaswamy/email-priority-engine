# Monitoring stage, step M2: Prometheus and Grafana (compose profile `monitoring`)

Status: APPROVED (2026-12-03) with the decisions below; implemented and verified locally 2026-12-03, CI run pending. Dashboard changes after verification are listed at the end.
Rules: AGENTS.md applies; where ponytail guidance conflicts with AGENTS.md, AGENTS.md wins.
Branch: `feature/monitoring-m2`, created from `main` at `674f940` (PR #7, M1, merged).
Builds on: `docs/plans/monitoring-m1.md` (M2 outline at its end) and ADR-018.

## Approved decisions (2026-12-03)

1. End-to-end CI check added (api + prometheus, target `up`), inside the existing Docker job; no new job names.
2. AGENTS.md line 90 is updated in the docs commit after verification, not before.
3. Image tags only: `prom/prometheus:v3.16.0`, `grafana/grafana:13.3.2`.
4. The screenshot stays local in M2; the README screenshot comes after M3's simulator run.
5. Dashboard limited to the panels of the request's item 4 plus at most a model-version stat (section 4 lists what was cut and why each extra stays).
6. Verification must not rely on the screenshot: it also queries Grafana's HTTP API (dashboard by uid, datasource health), greps the Grafana logs for provisioning errors, and queries Prometheus `/api/v1/targets` and `/api/v1/query` (section 7).
7. Windows port check: **not reported yet** (the message carried a placeholder). 9090 and 3000 stay unconfirmed; both are overridable and step 7.1 still runs first.

## Scope

- In: a compose profile `monitoring` with `prometheus` and `grafana`; one provisioned dashboard; static tests and CI checks; local verification.
- Out: M3 (drift service, traffic simulator, reference parquet), Alertmanager and alert rules, exporters (node, cAdvisor), OpenTelemetry, authentication proxies, Grafana users beyond the admin, retention beyond 7 days, any change to the API code or the `api` service.

## What I read and found

- `docker-compose.yml`: one service, `api`, no profiles. Its header comment says monitoring "returns in its own stage".
- `prometheus/prometheus.yml` (mode 755, scaffolding) scrapes `api:8001`; the container listens on 8000, so it is wrong (already noted in the M1 plan). Job name `email-pipeline-api`.
- `grafana/provisioning/datasources/prometheus.yml`: a datasource with `url: http://prometheus:9090`, no `uid`, no `timeInterval`. No dashboards, no dashboard provider.
- `.env.example` has `PROMETHEUS_PORT=8001` under "# Prometheus". That collides with the `API_PORT=8001` you use on this machine and is not the Prometheus default. It is wrong and gets fixed (see 1).
- `.dockerignore` already excludes `prometheus` and `grafana`, so neither can reach the API image.
- `tests/test_docker_files.py::_service` asserts `list(compose["services"]) == ["api"]`; it must change.
- AGENTS.md line 90 says "Compose is currently api-only". After M2 that is false (see Decisions).
- ARCHITECTURE.md line 58 describes a dashboard with "drift score"; M2 has no drift panel (M3). The doc fix goes in the docs step.

## 1. Compose profile `monitoring`

Services `prometheus` and `grafana`, both with `profiles: ["monitoring"]`. The `api` service is not edited (a test asserts it has no `profiles` and no `depends_on`, and the diff must show no change inside its block).

| | Image (exact tag) | Host port (127.0.0.1 only) | Env override |
|---|---|---|---|
| prometheus | `prom/prometheus:v3.16.0` | 9090 | `PROMETHEUS_PORT` |
| grafana | `grafana/grafana:13.3.2` | 3000 | `GRAFANA_PORT` |

Behavior:
- `docker compose up -d api` starts only `api`. `docker compose --profile monitoring up -d` starts all three.
- `prometheus` has `depends_on: api` (condition `service_started`), so the profile command also starts the API without naming it. `grafana` depends on `prometheus` (started).
- No `latest` tags (AGENTS.md). Both services `restart: "no"`, like `api`.

**How I checked the tags (2026-12-03, from this machine):**
- GitHub releases API, `releases/latest`: `prometheus/prometheus` returned `v3.16.0` (2026-11-05, not a prerelease); `grafana/grafana` returned `v13.3.2` (2026-11-24, not a prerelease).
- Docker Hub tags API, one request per exact tag: `prom/prometheus:v3.16.0` and `grafana/grafana:13.3.2` both exist (digests below). `prom/prometheus:v3.17.0` does not exist; only `v3.17.0-rc.0` does, so I did not choose it. Grafana 13.3.2 is the newest 13.3 tag listed.
- Digests, for reference only: prometheus `sha256:e04987641b57704f408e31f6373ba4138ecf27cb4a165d24aabb6c38fddd0f06`, grafana `sha256:81556409ba48b2b922e0adb69a2511337d8ba7578f11962eefa6149a2d815101`. The plan pins by tag, like the API image's base (`python:3.12-slim-bookworm`); digest pinning is a decision for you (below).
- Not checked: release notes or known issues for either version, and I did not pull either image.

**Ports.** 9090 and 3000 are not defaults of anything I know on this machine's stack (Splunk's defaults include 8000, 8089, 8088, 9997; none is 9090 or 3000). From WSL, `ss -ltn` shows nothing listening on 9090, 3000, 8000, 8001 or 8002, but WSL cannot see Windows-side listeners (it also would not show splunkd on 8000), so this is weak evidence. Port 3000 is a common dev-server port (Node, Next.js); 9090 is used by Cockpit and by some other Prometheus installs. Both are overridable. Step 7 has a Windows-side check to run first.

**`.env.example`** (documentation only; compose reads the real `.env`): replace `PROMETHEUS_PORT=8001` with `PROMETHEUS_PORT=9090`, add `GRAFANA_PORT=3000` and `GRAFANA_ADMIN_PASSWORD=` (empty, comment: choose one, no default exists).

## 2. Prometheus

New `prometheus/prometheus.yml` (replaces the stale one; mode becomes 644):

```yaml
global:
  scrape_interval: 15s
  evaluation_interval: 15s
scrape_configs:
  - job_name: email-priority-api
    metrics_path: /metrics
    static_configs:
      - targets: ["api:8000"]
```

- Target `api:8000`: the container port on the compose network, never the host `API_PORT` (a test asserts it equals the container side of the `api` port mapping and the Dockerfile's `EXPOSE`).
- 15 s interval (the API's metrics are cheap and the dashboard rate window is built on it). No rule files, no alerting block.
- Retention via `command:` flags: `--config.file=/etc/prometheus/prometheus.yml`, `--storage.tsdb.path=/prometheus`, `--storage.tsdb.retention.time=7d`, `--storage.tsdb.retention.size=500MB`. Overriding `command` replaces the image defaults, so the first two must be repeated. The size cap is a safety net; at about 60 series and 15 s I expect well under 100 MB for 7 days (an estimate, not measured).
- Named volume `prometheus_data` at `/prometheus`. Config: bind mount of the directory `./prometheus` to `/etc/prometheus` read-only (a directory, not the single file, so an editor that replaces the file cannot leave a stale mount).
- Config check with `promtool`, which ships in the image: `docker run --rm --entrypoint promtool -v "$PWD/prometheus:/etc/prometheus:ro" <prometheus image> check config /etc/prometheus/prometheus.yml`. The image reference is read from the compose file (`docker compose --profile monitoring config --images`), so the tag lives in one place.
- Healthcheck: `promtool check healthy --url=http://127.0.0.1:9090` (assumes promtool is on the image's PATH; verified in steps 7.6 and 7.11).

## 3. Grafana

- **Admin password from `.env`, no default in the repo.** `GF_SECURITY_ADMIN_PASSWORD: ${GRAFANA_ADMIN_PASSWORD:-}`.
  - I deliberately do not use `${GRAFANA_ADMIN_PASSWORD:?...}`: my recollection is that Compose interpolates the whole file even for services in inactive profiles, which would make a plain `docker compose up -d api` fail for anyone without the variable. I have not verified that; a safer design makes the question moot.
  - Instead the grafana service overrides `entrypoint` with a small `sh -c` guard that exits 1 with a clear message when `$GF_SECURITY_ADMIN_PASSWORD` is empty, then `exec /run.sh`. So the API workflow is never affected, and starting Grafana without a password fails loudly instead of falling back to `admin/admin`. (Needs `sh` in the image; this is why I pick the default image and not a `-distroless` variant. Verified in step 7.)
  - Grafana applies the admin password only when it first creates its database. Changing `.env` later does not change an existing volume's password (needs `grafana cli admin reset-admin-password`, or deleting the volume). This goes in the README.
- `GF_SECURITY_ADMIN_USER=admin` (not a secret), `GF_AUTH_ANONYMOUS_ENABLED=false`, `GF_USERS_ALLOW_SIGN_UP=false`, `GF_SECURITY_DISABLE_GRAVATAR=true`, `GF_ANALYTICS_REPORTING_ENABLED=false`, `GF_ANALYTICS_CHECK_FOR_UPDATES=false`, `GF_ANALYTICS_CHECK_FOR_PLUGIN_UPDATES=false` (the project is fully local; no outbound telemetry), `GF_LOG_MODE=console` (the default also writes `/var/log/grafana`, which a read-only root filesystem forbids).
- **Provisioning from files** (mounted read-only):
  - `grafana/provisioning/datasources/prometheus.yml`: add `uid: email-priority-prometheus`, `jsonData.timeInterval: 15s` (so `$__rate_interval` matches the scrape interval), keep `url: http://prometheus:9090`, `access: proxy`, `editable: false`.
  - `grafana/provisioning/dashboards/provider.yml` (new): provider `email-priority`, `type: file`, `path: /etc/grafana/dashboards`, `disableDeletion: true`, `allowUiUpdates: false`.
  - `grafana/dashboards/email-priority-reference-model.json` (new), mounted at `/etc/grafana/dashboards`.
- **Stable dashboard uid:** `email-priority-reference-model` (URL `/d/email-priority-reference-model`).
- Named volume `grafana_data` at `/var/lib/grafana`. Anonymous access off (above); a test asserts the env var and the absence of any literal password in compose, provisioning and `.env.example`.
- Healthcheck: `wget -q --spider http://127.0.0.1:3000/api/health` (busybox wget is assumed to exist in the default image; verified in steps 7.6 and 7.11).

## 4. Dashboard

Title: "Email priority API, reference model (ADR-013)". Time range last 1 h, refresh 10 s, datasource uid `email-priority-prometheus`, `editable: false`. All metric names below exist in `src/serving/metrics.py`; no panel uses `up` or any series the API does not export.

Nine data panels plus one text panel (the original 12 were cut as described below):

| # | Title | Type | PromQL (exact) |
|---|---|---|---|
| 1 | Reference model (ADR-013) | text | none. "Reference model per ADR-013; not a genuine urgency predictor. Scores are uncalibrated. No F1 or accuracy is shown here." |
| 2 | Model version (reference model) | stat | `model_info`, legend `v{{model_version}}`, shows the series name |
| 3 | Request rate by handler and status (excluding /health) | time series | `sum by (handler, status) (rate(api_requests_total{handler!="/health"}[$__rate_interval]))` |
| 4 | Errors per second | time series | A (5xx): `sum(rate(api_requests_total{status=~"5.."}[$__rate_interval])) or vector(0)`; B (4xx): `sum(rate(api_requests_total{status=~"4.."}[$__rate_interval])) or vector(0)` |
| 5 | /predict latency p50 and p95 | time series | A: `histogram_quantile(0.5, sum by (le) (rate(api_request_duration_seconds_bucket{handler="/predict"}[$__rate_interval])))`; B: same with `0.95` |
| 6 | Score distribution over time (reference model) | heatmap | `sum by (le) (increase(prediction_score_bucket[$__rate_interval]))`, format `heatmap`, legend `{{le}}` |
| 7 | Score quantiles against the threshold (reference model) | time series | A/B/C: `histogram_quantile(0.5 / 0.9 / 0.99, sum by (le) (rate(prediction_score_bucket[$__rate_interval])))`; D `threshold`: `model_threshold` (dashed red). The legend is a table with the last value, so the threshold number is shown. |
| 8 | Flagged rate, flagged / predictions (reference model) | time series | `sum(rate(predictions_flagged_total[$__rate_interval])) / sum(rate(predictions_total[$__rate_interval]))` |
| 9 | Unseen-sender rate (reference model) | time series | `sum(rate(predictions_unseen_sender_total[$__rate_interval])) / sum(rate(predictions_total[$__rate_interval]))` |
| 10 | Prediction log failures by reason | time series | `sum by (reason) (increase(prediction_log_failures_total[$__rate_interval]))` |

**What was cut from the 12 in the draft, and why each extra stays:**
- Cut: "API up" (`up{...}`; not exported by the API, and a down API already shows as empty panels), "Prediction log enabled" (`prediction_log_enabled`), and the standalone "Flag threshold" stat (the threshold is now a dashed line with its value in panel 7's legend table).
- Kept beyond the request's item 4: the text panel (ADR-013 and the "never present it as an urgency predictor" rule, no query), the model-version stat (allowed), and panel 6 next to panel 7 (they are two views of the one "score distribution with the threshold" item: only the heatmap shows the distribution, and a heatmap cannot overlay the threshold line, which panel 7 does). Panels 3 and 4 are the item's "request rate and errors": rate by handler and status, and error rate separately so 4xx/5xx are not buried.

Known limits, stated now so they are not discovered later:
- A Grafana heatmap cannot overlay another query, so the threshold is not drawn on panel 6 (see panel 7). Whether panel 6 renders the Prometheus `le` buckets correctly in Grafana 13 is checked in the screenshot (step 7.9), not assumed.
- Quantiles come from histogram buckets (resolution `.99 .994 .996 .998 1.0` near the 0.9943 threshold). With low traffic they are coarse and noisy; at zero traffic the ratios (8, 9) and quantiles show no data (division by zero or empty histogram), which is correct, not a bug.
- Counters with labels (`api_requests_total`) only exist after the first event; `prediction_log_failures_total{reason}` is pre-created at 0 by M1. Panel 4 uses `or vector(0)` for that reason.
- Panel 5 is `/predict` only; `/health` is polled every 30 s by the healthcheck and would otherwise dominate.
- No F1, precision, recall or accuracy appears anywhere (a test asserts it).

## 5. Hardening

For both new services: `cap_drop: [ALL]`, `security_opt: [no-new-privileges:true]`, `read_only: true`, `tmpfs: [/tmp]`, only named volumes writable, config and dashboards mounted `:ro`, published ports bound to 127.0.0.1, no `privileged`, no docker socket.

| | prometheus | grafana |
|---|---|---|
| User | image default (I believe `nobody`, 65534), set explicitly as `user: "65534:65534"` | image default (I believe uid 472, group 0), set explicitly as `user: "472:0"` |
| Writable | `/prometheus` (named volume) | `/var/lib/grafana` (named volume), `/tmp` (tmpfs) |
| Read-only root | expected to work | expected to work with `GF_LOG_MODE=console`; if it does not, I will keep every other control, drop `read_only` for grafana only, record that in ADR-018 and tell you |
| Not supported / not applied | no TLS, no auth on the Prometheus API (it is bound to 127.0.0.1 only); `--web.enable-lifecycle` stays off | no TLS (HTTP on 127.0.0.1); the admin password is the only control; no secrets manager, the password is a plain env var visible in `docker inspect` |
| Known gap | the volume's first-use ownership comes from the image; if it is wrong, startup fails with a permission error | same |

The user ids and the read-only behavior are my expectations from how these images are usually built; I have not inspected either image. Step 7 prints `docker inspect` output so they are confirmed before any doc claims them.

## 6. Tests and CI

All checks go inside the existing `Docker image` job. No job is added or renamed.

**Tests (agent-session verifiable, no Docker):**
- `tests/test_docker_files.py` (updated): services are `api`, `prometheus`, `grafana`; `api` has no `profiles` and no `depends_on`; both new services have `profiles == ["monitoring"]`; images are pinned `name:vX` and not `latest`; every published port starts with `127.0.0.1:`; cap_drop ALL, no-new-privileges, read-only on both; named volumes `prometheus_data`, `grafana_data` declared; no literal password anywhere in the compose file.
- `tests/test_monitoring_files.py` (new, one file for the new files):
  - Prometheus config parses; target is `api:8000` and equals the container side of the `api` port mapping; `metrics_path` is `/metrics`; retention flags are present.
  - Datasource provisioning has the fixed uid and `timeInterval`; the provider path equals the dashboard mount target.
  - Dashboard JSON loads; fixed uid and title; panel ids unique; every panel datasource uid equals the provisioned one; no F1, precision, recall or accuracy text; the prediction panels' titles contain "reference model".
  - **Metric names:** build `Metrics(make_metadata(), True)`, exercise every series (`observe_request`, `observe_prediction`, `log_failure`, `log_written`), take every sample name and label name from its exposition text, then extract metric names and label names from every panel expression and assert each is exported (whitelist: `up`, and label `le`/`job`). A typo like `prediction_score_buckets` fails the test.
  - `.env.example` has `GRAFANA_ADMIN_PASSWORD=` empty and `PROMETHEUS_PORT=9090`.
- These run in the existing "Static Docker file checks" step by adding `tests/test_monitoring_files.py` to its command. That step installs only the serving lock plus pytest, and `prometheus-client`, `pyyaml`, `numpy` and `pandas` are all in the lock, so no new install is needed (to be confirmed on the first run).

**New CI steps in the Docker job:**
1. `docker compose --profile monitoring config -q` (next to the existing `docker compose config -q`).
2. promtool check (above). It pulls the Prometheus image (about 100 to 150 MB, an estimate), roughly 10 to 20 s. Chosen over installing promtool on the runner because it uses the exact pinned image.
3. **End-to-end check (approved).** After the existing smoke check, `docker network create ci-net`, `docker network connect ci-net api` (the existing container is named `api`, so `api:8000` resolves unchanged), start the pinned Prometheus image on that network with the repo config and `-p 127.0.0.1:9090:9090`, then poll `http://127.0.0.1:9090/api/v1/targets` until the `email-priority-api` target reports `health == "up"` (limit 60 s), and check `predictions_total` is at least 1 through `/api/v1/query`. Cost: about 40 to 60 s (image pull plus one or two scrapes), small next to the 25-minute job limit. Value: it is the check that would have caught the `api:8001` mistake, which no static test can (the static test compares two files I wrote; this one proves Prometheus can reach the container). It does not test Grafana or the dashboard rendering; that stays local (step 7.10).
4. Container logs step: also print `docker logs prom` when the e2e step ran.

CI cannot run the full `docker compose --profile monitoring up` because the compose file bind-mounts `./serving_bundle`, which the runner does not have (it builds a synthetic bundle elsewhere); that is why step 3 uses `docker run`, like the rest of the job.

## 7. Local verification (your terminal, `API_PORT=8001`, one step at a time)

Run from `~/code/project-a`. Put the Grafana password in `.env` with an editor (so it stays out of shell history): `GRAFANA_ADMIN_PASSWORD=<your choice>`. For the API calls below, read it into a variable without echo or history: `read -rs GF_PW; export GF_PW`.

1. Port check on the Windows side: `powershell.exe -NoProfile -Command "Get-NetTCPConnection -State Listen -ErrorAction SilentlyContinue | Where-Object { $_.LocalPort -in 3000,8000,8001,9090 } | Select LocalPort,OwningProcess"`. Expect 8000 (splunkd) at most; if 3000 or 9090 appear, set `GRAFANA_PORT` or `PROMETHEUS_PORT` (and use that port below) and tell me.
2. Targeted tests and lint: `pytest -q tests/test_docker_files.py tests/test_monitoring_files.py` and `black --check src tests scripts && ruff check src tests scripts && isort --check-only src tests scripts`.
3. Config: `docker compose config -q && docker compose --profile monitoring config -q`; `docker compose config --images` must list only the API image, `docker compose --profile monitoring config --images` three.
4. Profile isolation: with `GRAFANA_ADMIN_PASSWORD` commented out of `.env`, `API_PORT=8001 docker compose up -d api`, wait until healthy; `docker compose ps --format '{{.Service}}'` must print only `api`.
5. Password guard: still without the password, `docker compose --profile monitoring up grafana` must exit with the "GRAFANA_ADMIN_PASSWORD is empty" message and not start. Then restore the password in `.env`.
6. Start monitoring: `API_PORT=8001 docker compose --profile monitoring up -d`; wait for healthy on all three (`docker compose --profile monitoring ps`).
7. Traffic (synthetic bodies only): 30 `POST localhost:8001/predict` (vary the subject), 2 invalid bodies (expect 422), one `GET localhost:8001/nope` (404). Wait 30 s.
8. **Prometheus, by API (no screenshot):**
   - `curl -s localhost:9090/api/v1/targets | python3 -c "import sys,json; [print(t['scrapeUrl'], t['health'], t['lastError'] or '-') for t in json.load(sys.stdin)['data']['activeTargets']]"` must print `http://api:8000/metrics up -`.
   - `curl -s 'localhost:9090/api/v1/query?query=predictions_total'` must show value 30.
   - `curl -s 'localhost:9090/api/v1/query?query=prediction_log_failures_total'` must show 0 for `open` and `write`.
   - `docker run --rm --entrypoint promtool -v "$PWD/prometheus:/etc/prometheus:ro" prom/prometheus:v3.16.0 check config /etc/prometheus/prometheus.yml` must end in SUCCESS.
9. **Grafana, by API (no screenshot):**
   - Anonymous is refused: `curl -s -o /dev/null -w '%{http_code}\n' localhost:3000/api/dashboards/uid/email-priority-reference-model` prints 401.
   - Provisioned dashboard by uid: `curl -s -o /dev/null -w '%{http_code}\n' -u "admin:$GF_PW" localhost:3000/api/dashboards/uid/email-priority-reference-model` prints 200; `curl -s -u "admin:$GF_PW" localhost:3000/api/dashboards/uid/email-priority-reference-model | python3 -c "import sys,json; d=json.load(sys.stdin); print(d['dashboard']['title'], len(d['dashboard']['panels']), 'panels', d['meta']['provisioned'])"` prints the title, `10 panels` and `True`.
   - Datasource health: `curl -s -u "admin:$GF_PW" localhost:3000/api/datasources/uid/email-priority-prometheus/health` must show `"status":"OK"`.
   - Provisioning errors: `docker compose --profile monitoring logs grafana | grep -iE 'error|failed|invalid' | grep -iE 'provision|dashboard|datasource'` must print nothing, and `docker compose --profile monitoring logs grafana | grep -i 'finished to provision dashboards'` must print a line. Also paste `docker compose --profile monitoring logs grafana | grep -ciE 'level=(error|eror)'` so I see the total error-level count.
10. Dashboard, by eye: open `http://localhost:3000/d/email-priority-reference-model`, log in, check every panel renders (panels 4 and 10 may legitimately read 0). Take a screenshot (Windows: Win+Shift+S) and give me the file path so I can look at it. It stays local (not committed); it supplements steps 8 and 9, it does not replace them.
11. Hardening and users: `docker compose --profile monitoring exec prometheus id -u`; `docker compose --profile monitoring exec grafana id -u`; `docker inspect -f '{{.Name}} user={{.Config.User}} ro={{.HostConfig.ReadonlyRootfs}} caps={{.HostConfig.CapDrop}} sec={{.HostConfig.SecurityOpt}} ports={{.HostConfig.PortBindings}}' $(docker compose --profile monitoring ps -q)`.
12. Failure and persistence: `docker compose stop api`; within about 30 s `curl -s localhost:9090/api/v1/targets` shows the target `down`. `docker compose start api`, then `docker compose --profile monitoring down` (keeps volumes) and `API_PORT=8001 docker compose --profile monitoring up -d` again: `predictions_total` history is still queryable over a range and the dashboard still loads.
13. Cleanup: `docker compose --profile monitoring down`. Removing the volumes (`prometheus_data`, `grafana_data`, `prediction_log`) is your call.

Anything unexpected is reported to me before I change code.

## 8. Docs, after verification only

- ADR-018 gets an "M2" section: decisions above, the verified results, the known limits (heatmap/threshold, coarse quantiles, 7-day retention, plain-env password, anything that did not support read-only), "CI pending" until the PR's checks pass.
- README monitoring section: M2 commands (`API_PORT=8001`, port 8000 may be taken), the profile, ports, the admin-password note, and the roadmap row. No screenshot: it stays local in M2; the README screenshot comes after M3's simulator run.
- AGENTS.md line 90 ("Compose is currently api-only...") is updated to describe the `monitoring` profile (approved; in this docs commit, not before verification).
- ARCHITECTURE.md diagram line 58: remove "drift score" or mark it M3; the cross-reference lines in ADR-015/016 where compose scope is stated.
- SESSION_LOG.md end-of-session entry; also `chmod 644 docs/plans/monitoring-m1.md` (and `prometheus/prometheus.yml` is rewritten at 644), recorded as a mode-only change.
- Commits by explicit path, with the usual prefixes. Nothing pushed.

## 9. First commit on the branch

`docs: approve monitoring M2 plan; log M1 merge`, with explicit paths: this plan (status APPROVED), `SESSION_LOG.md` (a new top entry: PR #7, monitoring M1, merged with all CI checks green **as reported by the user**, since I have not seen the CI run; `feature/monitoring-m1` is already gone from the local clone; next step is this plan), and the mode-only change of `docs/plans/monitoring-m1.md` from 100755 to 100644.

## Implementation order (after approval)

1. First commit (section 9), then plan-file commit with Status changed to APPROVED.
2. Prometheus config + compose services + `.env.example` + compose-file tests.
3. Datasource and provider provisioning + dashboard JSON + `tests/test_monitoring_files.py`.
4. CI steps. Targeted tests and lint, then STOP and print the section 7 commands.
5. After your results: docs (section 8), commits, push command and compare URL. You merge.

Estimated effort: one agent session of about 2 to 3 hours for steps 1 to 4, then your verification (about 30 to 45 minutes) and a short docs session. This is inside the monitoring stage the M1 plan outlined, so I am not flagging it as out of scope.

## Decisions (answered 2026-12-03)

See "Approved decisions" at the top. The four open questions were answered as: add the e2e CI check; edit AGENTS.md after verification; pin tags only; keep the screenshot local.

## Not checked

- Neither image has been pulled or inspected: users, shells, `wget`/`promtool` presence, read-only behavior and volume ownership are expectations, each with a verification step above.
- The Compose behavior around required variables in inactive profiles is from memory; the design avoids depending on it.
- Grafana 13 dashboard JSON schema details (heatmap options in particular) are written from memory of the 10 to 12 format; the screenshot step is the real test.
- Release notes and security advisories for Prometheus v3.16.0 and Grafana 13.3.2.

## Changes after verification (2026-12-03)

- Request-rate panel excludes `handler="/health"` (Docker health checks) and the score-quantiles axis has `max: 1`.
- `Metrics` pre-creates the route-template and status series at 0 (commit `239addb`), after the first burst after startup left the p95 panel empty. The plan's section 4 said counters with labels only appear after the first event; that is no longer true for known routes and statuses 200, 404, 422 and 500.
