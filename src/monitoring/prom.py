"""All Prometheus metrics exposed on GET /metrics, defined in one place.

Run the API with a single uvicorn worker: these collectors (and the drift
window) are per-process.
"""
from prometheus_client import Counter, Gauge, Histogram

LATENCY_BUCKETS = (0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0)

HTTP_REQUESTS = Counter(
    "pawnder_http_requests_total", "HTTP requests", ["method", "route", "status"]
)
HTTP_LATENCY = Histogram(
    "pawnder_http_request_duration_seconds", "HTTP request latency", ["method", "route"],
    buckets=LATENCY_BUCKETS,
)
HTTP_ERRORS = Counter(
    "pawnder_http_errors_total", "HTTP 5xx responses and unhandled exceptions", ["route"]
)
INFERENCE_LATENCY = Histogram(
    "pawnder_model_inference_seconds", "Scenario model forward pass + explanation", ["model_kind"],
    buckets=(0.001, 0.0025, 0.005, 0.01, 0.025, 0.05, 0.1, 0.15, 0.25, 0.5, 1.0),
)
PREDICTIONS = Counter(
    "pawnder_predictions_total", "Scenarios served", ["model_kind", "model_version"]
)
CONFIDENCE = Histogram(
    "pawnder_prediction_confidence", "Softmax probability of the served drill",
    buckets=(0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
)
CHAMPION_VERSION = Gauge("pawnder_champion_version", "Model registry version serving traffic")

FEATURE_PSI = Gauge("pawnder_feature_psi", "Population stability index vs training reference", ["feature"])
FEATURE_KS_P = Gauge("pawnder_feature_ks_pvalue", "Kolmogorov-Smirnov p-value vs reference", ["feature"])
FEATURE_DRIFTED = Gauge("pawnder_feature_drifted", "1 if the feature is drifted", ["feature"])
DRIFT_SHARE = Gauge("pawnder_drift_share", "Share of monitored features that drifted")
DRIFT_DETECTED = Gauge("pawnder_drift_detected", "1 when dataset drift is detected")
DRIFT_WINDOW = Gauge("pawnder_drift_window_size", "Observations in the live window", ["kind"])

RETRAIN_RUNS = Counter("pawnder_retrain_runs_total", "Retraining runs by outcome", ["outcome", "trigger"])
RETRAIN_IN_PROGRESS = Gauge("pawnder_retrain_in_progress", "1 while a retraining subprocess runs")
PROMOTIONS = Counter("pawnder_model_promotions_total", "Champion promotions")
ROLLBACKS = Counter("pawnder_model_rollbacks_total", "Champion rollbacks", ["kind"])
BATCHES = Counter("pawnder_ingested_batches_total", "New data batches received", ["name"])
