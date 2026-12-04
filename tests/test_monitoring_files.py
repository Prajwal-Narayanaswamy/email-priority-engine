"""Static checks of the Prometheus and Grafana files (no Docker needed, ADR-018 M2).

Runs in the Docker CI job's static step, which installs only the serving lock and
pytest, so it imports nothing outside the serving closure.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import yaml
from prometheus_client.parser import text_string_to_metric_families

from src.serving.metrics import Metrics
from tests.serving_helpers import make_metadata

ROOT = Path(__file__).resolve().parents[1]
PROM_CONFIG = ROOT / "prometheus/prometheus.yml"
DATASOURCE = ROOT / "grafana/provisioning/datasources/prometheus.yml"
PROVIDER = ROOT / "grafana/provisioning/dashboards/provider.yml"
DASHBOARD = ROOT / "grafana/dashboards/email-priority-reference-model.json"
COMPOSE = ROOT / "docker-compose.yml"
DOCKERFILE = ROOT / "docker/api/Dockerfile"

DASHBOARD_UID = "email-priority-reference-model"
DATASOURCE_UID = "email-priority-prometheus"
#: Names in a query that the API does not export: labels Prometheus attaches.
EXTERNAL_LABELS = {"job"}
PROMQL_WORDS = {
    "sum", "rate", "increase", "histogram_quantile", "by", "without", "or", "vector",
    "avg", "max", "min", "count", "on", "ignoring", "group_left", "group_right",
}  # fmt: skip


def exported() -> tuple[set[str], set[str]]:
    """Every sample name and label name the API exposes once every series exists."""
    metrics = Metrics(make_metadata(), log_enabled=True)
    metrics.observe_request("/predict", 200, 0.01)
    metrics.observe_prediction(0.5, True, False)
    metrics.log_failure("open")
    metrics.log_written.inc()
    names: set[str] = set()
    labels: set[str] = set()
    for family in text_string_to_metric_families(metrics.render().decode()):
        for sample in family.samples:
            names.add(sample.name)
            labels.update(sample.labels)
    return names, labels


def query_names(expr: str) -> tuple[set[str], set[str]]:
    """Return (metric names, label names) used by a PromQL expression."""
    text = re.sub(r'"[^"]*"', '""', expr)
    labels = set(re.findall(r"([A-Za-z_]\w*)\s*(?:=~|!~|!=|=)", text))
    for group in re.findall(r"\b(?:by|without)\s*\(([^)]*)\)", text):
        labels.update(re.findall(r"[A-Za-z_]\w*", group))
    text = re.sub(r"\b(?:by|without)\s*\([^)]*\)", " ", text)
    text = re.sub(r"\{[^}]*\}", " ", text)
    text = re.sub(r"\[[^\]]*\]", " ", text)
    words = set(re.findall(r"[A-Za-z_:][A-Za-z0-9_:]*", text)) - PROMQL_WORDS
    return words, labels


def unknown_in(expr: str, names: set[str], labels: set[str]) -> set[str]:
    metric_names, label_names = query_names(expr)
    return (metric_names - names) | (label_names - labels - EXTERNAL_LABELS)


def _dashboard() -> dict:
    return json.loads(DASHBOARD.read_text(encoding="utf-8"))


def _exprs() -> list[tuple[str, str]]:
    return [
        (panel["title"], target["expr"])
        for panel in _dashboard()["panels"]
        for target in panel.get("targets", [])
    ]


# ---- the query checker itself


def test_query_checker_flags_a_misspelled_metric_and_label() -> None:
    names, labels = exported()
    good = (
        'sum by (handler) (rate(api_requests_total{status=~"5.."}[$__rate_interval]))'
    )
    assert unknown_in(good, names, labels) == set()
    assert unknown_in("rate(api_request_total[1m])", names, labels) == {
        "api_request_total"
    }
    assert unknown_in("sum by (route) (predictions_total)", names, labels) == {"route"}


def test_every_metric_the_dashboard_queries_is_exported_by_the_api() -> None:
    names, labels = exported()
    assert {"api_requests_total", "model_info", "prediction_score_bucket"} <= names
    exprs = _exprs()
    assert len(exprs) >= 10
    for title, expr in exprs:
        assert unknown_in(expr, names, labels) == set(), (title, expr)


def test_legend_labels_exist() -> None:
    _, labels = exported()
    for panel in _dashboard()["panels"]:
        for target in panel.get("targets", []):
            for used in re.findall(r"\{\{(\w+)\}\}", target.get("legendFormat", "")):
                assert used in labels | {"le"}, (panel["title"], used)


# ---- dashboard JSON


def test_dashboard_identity_and_provisioning_settings() -> None:
    dashboard = _dashboard()
    assert dashboard["uid"] == DASHBOARD_UID
    assert "reference model" in dashboard["title"].lower()
    assert dashboard["editable"] is False
    ids = [p["id"] for p in dashboard["panels"]]
    assert len(ids) == len(set(ids)) == 10


def test_every_panel_uses_the_provisioned_datasource_uid() -> None:
    provisioned = yaml.safe_load(DATASOURCE.read_text())["datasources"][0]["uid"]
    assert provisioned == DATASOURCE_UID
    for panel in _dashboard()["panels"]:
        if panel["type"] == "text":
            continue
        assert panel["datasource"]["uid"] == DATASOURCE_UID, panel["title"]
        for target in panel["targets"]:
            assert target["datasource"]["uid"] == DATASOURCE_UID


def test_prediction_panels_say_reference_model_and_no_quality_metrics() -> None:
    text = DASHBOARD.read_text(encoding="utf-8").lower()
    for banned in ("f1", "accuracy", "precision", "recall"):
        assert not re.search(
            rf"\b{banned}\b", text.replace("no f1 or accuracy", "")
        ), banned
    for panel in _dashboard()["panels"]:
        if re.search(r"score|flagged|unseen|model version", panel["title"], re.I):
            assert "reference model" in panel["title"].lower(), panel["title"]


def test_threshold_is_shown_next_to_the_score_quantiles() -> None:
    panel = next(p for p in _dashboard()["panels"] if "quantiles" in p["title"])
    assert any(t["expr"] == "model_threshold" for t in panel["targets"])
    assert "lastNotNull" in panel["options"]["legend"]["calcs"]


# ---- Prometheus and provisioning files


def test_prometheus_scrapes_the_container_port_not_the_host_port() -> None:
    config = yaml.safe_load(PROM_CONFIG.read_text(encoding="utf-8"))
    (job,) = config["scrape_configs"]
    assert job["metrics_path"] == "/metrics"
    (target,) = job["static_configs"][0]["targets"]
    api = yaml.safe_load(COMPOSE.read_text())["services"]["api"]
    container_port = api["ports"][0].rsplit(":", 1)[1]
    assert target == f"api:{container_port}" == "api:8000"
    assert f"EXPOSE {container_port}" in DOCKERFILE.read_text()
    assert config["global"]["scrape_interval"] == "15s"
    assert "rule_files" not in config and "alerting" not in config


def test_datasource_matches_scrape_interval_and_compose_service() -> None:
    source = yaml.safe_load(DATASOURCE.read_text())["datasources"][0]
    assert source["url"] == "http://prometheus:9090"
    assert source["jsonData"]["timeInterval"] == "15s"
    assert source["editable"] is False


def test_dashboard_provider_path_is_the_compose_mount_target() -> None:
    provider = yaml.safe_load(PROVIDER.read_text())["providers"][0]
    grafana = yaml.safe_load(COMPOSE.read_text())["services"]["grafana"]
    targets = {v["target"]: v["source"] for v in grafana["volumes"]}
    assert provider["options"]["path"] == "/etc/grafana/dashboards"
    assert targets["/etc/grafana/dashboards"] == "./grafana/dashboards"
    assert targets["/etc/grafana/provisioning"] == "./grafana/provisioning"
    assert provider["allowUiUpdates"] is False


def test_ratio_panels_are_percent_from_zero_to_one() -> None:
    panels = {p["title"]: p for p in _dashboard()["panels"]}
    ratios = [t for t in panels if "Flagged rate" in t or "Unseen-sender rate" in t]
    assert len(ratios) == 2
    for title in ratios:
        defaults = panels[title]["fieldConfig"]["defaults"]
        assert defaults["unit"] == "percentunit", title
        assert defaults["min"] == 0 and defaults["max"] == 1, title


def test_request_rate_panel_excludes_docker_health_checks() -> None:
    panel = next(p for p in _dashboard()["panels"] if "Request rate" in p["title"])
    (target,) = panel["targets"]
    assert 'handler!="/health"' in target["expr"]
    assert "excluding /health" in panel["title"]
    # The error and latency panels are not filtered: only the rate panel is.
    errors = next(
        p for p in _dashboard()["panels"] if "Errors per second" in p["title"]
    )
    assert all("handler!=" not in t["expr"] for t in errors["targets"])


def test_score_quantiles_axis_tops_out_at_one() -> None:
    panel = next(p for p in _dashboard()["panels"] if "quantiles" in p["title"])
    assert panel["fieldConfig"]["defaults"]["max"] == 1
