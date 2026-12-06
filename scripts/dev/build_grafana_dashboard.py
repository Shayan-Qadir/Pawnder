"""Regenerate monitoring/grafana/dashboards/pawnder.json (run after editing panels)."""
import json
from pathlib import Path

DS = {"type": "prometheus", "uid": "prometheus"}
OUT = Path(__file__).resolve().parents[2] / "monitoring" / "grafana" / "dashboards" / "pawnder.json"
panels, pid = [], [0]


def _id():
    pid[0] += 1
    return pid[0]


def stat(title, expr, x, y, w=4, h=4, unit="none", steps=None, mappings=None, decimals=None):
    p = {
        "id": _id(), "type": "stat", "title": title, "datasource": DS,
        "gridPos": {"x": x, "y": y, "w": w, "h": h},
        "targets": [{"refId": "A", "expr": expr, "datasource": DS}],
        "options": {"reduceOptions": {"calcs": ["lastNotNull"]}, "colorMode": "background", "graphMode": "none"},
        "fieldConfig": {"defaults": {"unit": unit, "thresholds": {"mode": "absolute", "steps": steps or [
            {"color": "green", "value": None}]}, "mappings": mappings or []}, "overrides": []},
    }
    if decimals is not None:
        p["fieldConfig"]["defaults"]["decimals"] = decimals
    panels.append(p)


def ts(title, targets, x, y, w=12, h=8, unit="none", thresholds=None, log=False, stack=False):
    defaults = {"unit": unit, "custom": {"lineWidth": 2, "fillOpacity": 15 if stack else 5,
                                         "stacking": {"mode": "normal" if stack else "none"}}}
    if log:
        defaults["custom"]["scaleDistribution"] = {"type": "log", "log": 10}
    if thresholds:
        defaults["thresholds"] = {"mode": "absolute", "steps": thresholds}
        defaults["custom"]["thresholdsStyle"] = {"mode": "line+area"}
    panels.append({
        "id": _id(), "type": "timeseries", "title": title, "datasource": DS,
        "gridPos": {"x": x, "y": y, "w": w, "h": h},
        "targets": [{"refId": chr(65 + i), "expr": e, "legendFormat": l, "datasource": DS}
                    for i, (e, l) in enumerate(targets)],
        "fieldConfig": {"defaults": defaults, "overrides": []},
        "options": {"legend": {"displayMode": "table", "placement": "right", "calcs": ["lastNotNull"]}},
    })


def row(title, y):
    panels.append({"id": _id(), "type": "row", "title": title, "collapsed": False,
                   "gridPos": {"x": 0, "y": y, "w": 24, "h": 1}, "panels": []})


RED_GREEN = [{"color": "green", "value": None}, {"color": "red", "value": 1}]
row("Service health", 0)
stat("Champion model version", "pawnder_champion_version", 0, 1, steps=[{"color": "blue", "value": None}])
stat("Input drift", "pawnder_drift_detected", 4, 1, steps=RED_GREEN, mappings=[
    {"type": "value", "options": {"0": {"text": "OK"}, "1": {"text": "DRIFT"}}}])
stat("Drifted feature share", "pawnder_drift_share", 8, 1, unit="percentunit",
     steps=[{"color": "green", "value": None}, {"color": "orange", "value": 0.25}, {"color": "red", "value": 0.5}])
stat("Requests / s", "sum(rate(pawnder_http_requests_total[1m]))", 12, 1, unit="reqps", decimals=2)
stat("Error rate (5xx)", "sum(rate(pawnder_http_errors_total[5m])) / clamp_min(sum(rate(pawnder_http_requests_total[5m])), 1e-9)",
     16, 1, unit="percentunit", steps=[{"color": "green", "value": None}, {"color": "red", "value": 0.05}], decimals=2)
stat("p95 predict latency",
     'histogram_quantile(0.95, sum by (le) (rate(pawnder_http_request_duration_seconds_bucket{route="/api/scenario/predict"}[5m])))',
     20, 1, unit="s", steps=[{"color": "green", "value": None}, {"color": "orange", "value": 0.15}, {"color": "red", "value": 0.5}],
     decimals=3)

row("Latency & errors", 5)
ts("Request rate by route", [('sum by (route) (rate(pawnder_http_requests_total[1m]))', "{{route}}")], 0, 6, unit="reqps")
ts("Latency p50 / p95 by route", [
    ('histogram_quantile(0.5, sum by (le, route) (rate(pawnder_http_request_duration_seconds_bucket[5m])))', "p50 {{route}}"),
    ('histogram_quantile(0.95, sum by (le, route) (rate(pawnder_http_request_duration_seconds_bucket[5m])))', "p95 {{route}}"),
], 12, 6, unit="s")
ts("HTTP status codes", [('sum by (status) (rate(pawnder_http_requests_total[1m]))', "{{status}}")], 0, 14, stack=True,
   unit="reqps")
ts("Model inference p95 (forward + explanation)", [
    ('histogram_quantile(0.95, sum by (le, model_kind) (rate(pawnder_model_inference_seconds_bucket[5m])))', "{{model_kind}}")
], 12, 14, unit="s", thresholds=[{"color": "green", "value": None}, {"color": "red", "value": 0.15}])

row("Input & prediction drift (vs. champion training reference)", 22)
ts("PSI per feature (alert > 0.2)", [("pawnder_feature_psi", "{{feature}}")], 0, 23,
   thresholds=[{"color": "green", "value": None}, {"color": "red", "value": 0.2}])
ts("KS-test p-value (numeric features, drift < 0.01)", [("pawnder_feature_ks_pvalue", "{{feature}}")], 12, 23, log=True,
   thresholds=[{"color": "red", "value": None}, {"color": "green", "value": 0.01}])
ts("Mean prediction confidence", [
    ("rate(pawnder_prediction_confidence_sum[5m]) / clamp_min(rate(pawnder_prediction_confidence_count[5m]), 1e-9)", "mean confidence")
], 0, 31, unit="percentunit")
ts("Predictions served by model version", [
    ("sum by (model_version, model_kind) (rate(pawnder_predictions_total[1m]))", "v{{model_version}} {{model_kind}}")
], 12, 31, stack=True, unit="reqps")

row("Closed loop: retraining, promotion, rollback", 39)
ts("Retraining runs by outcome", [("sum by (outcome, trigger) (pawnder_retrain_runs_total)", "{{outcome}} ({{trigger}})")],
   0, 40, w=8)
ts("Promotions / rollbacks", [("pawnder_model_promotions_total", "promotions"),
                              ("sum(pawnder_model_rollbacks_total)", "rollbacks")], 8, 40, w=8)
ts("Retrain in progress / drift window", [("pawnder_retrain_in_progress", "retraining"),
                                           ('pawnder_drift_window_size{kind="inputs"} / 100', "inputs in window (x100)")],
   16, 40, w=8)

dashboard = {
    "uid": "pawnder-mlops", "title": "Pawnder — serving, drift & retraining", "tags": ["pawnder", "mlops"],
    "timezone": "browser", "schemaVersion": 39, "version": 1, "refresh": "5s",
    "time": {"from": "now-30m", "to": "now"},
    "annotations": {"list": [{
        "name": "Champion changed", "datasource": DS, "enable": True, "iconColor": "green",
        "expr": "changes(pawnder_champion_version[1m]) > 0", "step": "15s", "titleFormat": "Champion model changed",
    }]},
    "panels": panels,
}
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(dashboard, indent=2), encoding="utf-8")
print(f"wrote {OUT} ({len(panels)} panels)")
