"""
grafana_exporter.py — Grafana / Prometheus Metrics Exporter

Pushes benchmark results to:
  1. Prometheus Pushgateway (for Grafana dashboards)
  2. InfluxDB line protocol (alternative)

Metrics exported:
  - vdb_recall_at_k{database, dataset}
  - vdb_qps{database, dataset}
  - vdb_latency_ms{database, dataset, percentile}
  - vdb_cost_per_query_usd{database, dataset}
  - vdb_ingestion_qps{database, dataset}
"""
import os
try:
    from prometheus_client import CollectorRegistry, Gauge, push_to_gateway
    PROMETHEUS_AVAILABLE = True
except ImportError:
    PROMETHEUS_AVAILABLE = False

PUSHGATEWAY_URL = os.environ.get("PROMETHEUS_PUSHGATEWAY", "http://localhost:9091")
JOB_NAME        = "vector_db_benchmark"


class GrafanaExporter:
    def push(self, results: list[dict]):
        if not PROMETHEUS_AVAILABLE:
            raise ImportError("prometheus_client not installed")

        registry = CollectorRegistry()

        metrics = {
            "recall":    Gauge("vdb_recall_at_k",       "Recall@k",                ["database", "dataset"], registry=registry),
            "qps":       Gauge("vdb_qps",               "Queries per second",       ["database", "dataset"], registry=registry),
            "p50":       Gauge("vdb_latency_p50_ms",    "Latency p50 ms",           ["database", "dataset"], registry=registry),
            "p95":       Gauge("vdb_latency_p95_ms",    "Latency p95 ms",           ["database", "dataset"], registry=registry),
            "p99":       Gauge("vdb_latency_p99_ms",    "Latency p99 ms",           ["database", "dataset"], registry=registry),
            "mean":      Gauge("vdb_latency_mean_ms",   "Latency mean ms",          ["database", "dataset"], registry=registry),
            "cost":      Gauge("vdb_cost_per_query_usd","Cost per query USD",        ["database", "dataset"], registry=registry),
            "ingest":    Gauge("vdb_ingestion_qps",     "Ingestion vectors/second", ["database", "dataset"], registry=registry),
        }

        for r in results:
            if r.get("status") != "ok":
                continue
            db  = r["database"]
            ds  = r.get("dataset", "unknown")
            ce  = r.get("cost_estimate", {})

            metrics["recall"].labels(database=db, dataset=ds).set(r.get("recall_at_k", 0))
            metrics["qps"].labels(database=db, dataset=ds).set(r.get("qps", 0))
            metrics["p50"].labels(database=db, dataset=ds).set(r.get("latency_p50_ms", 0))
            metrics["p95"].labels(database=db, dataset=ds).set(r.get("latency_p95_ms", 0))
            metrics["p99"].labels(database=db, dataset=ds).set(r.get("latency_p99_ms", 0))
            metrics["mean"].labels(database=db, dataset=ds).set(r.get("latency_mean_ms", 0))
            metrics["cost"].labels(database=db, dataset=ds).set(ce.get("cost_per_query_usd", 0))
            metrics["ingest"].labels(database=db, dataset=ds).set(r.get("ingestion_qps", 0))

        push_to_gateway(PUSHGATEWAY_URL, job=JOB_NAME, registry=registry)