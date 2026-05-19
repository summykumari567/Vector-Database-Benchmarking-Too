"""
reporter.py — Benchmark Reporter

Generates reports in multiple formats:
  - Terminal summary table
  - JSON (machine-readable)
  - CSV (spreadsheet)
  - Markdown (GitHub-ready)
"""
import csv
import json
from pathlib import Path
from datetime import datetime


class BenchmarkReporter:
    def __init__(self, results: list[dict], dataset: dict):
        self.results = results
        self.dataset = dataset
        self.ok_results = [r for r in results if r.get("status") == "ok"]

    def print_summary(self):
        print(f"\n{'='*80}")
        print(f"  BENCHMARK RESULTS — {self.dataset['name'].upper()}")
        print(f"  {datetime.utcnow().strftime('%Y-%m-%d %H:%M:%S UTC')}")
        print(f"{'='*80}\n")

        if not self.ok_results:
            print("  No successful results to display.")
            print("  Check that vector databases are running (docker-compose up)\n")
            for r in self.results:
                if r.get("error"):
                    print(f"  ✗ {r['database']}: {r['error']}")
            return

        # Header
        print(f"  {'Database':<12} {'Recall@k':<12} {'QPS':<10} {'p50 (ms)':<10} {'p95 (ms)':<10} {'p99 (ms)':<10} {'Cost/Query'}")
        print(f"  {'─'*76}")

        for r in sorted(self.ok_results, key=lambda x: x.get("recall_at_k", 0), reverse=True):
            recall = r.get("recall_at_k", -1)
            recall_str = f"{recall:.4f}" if recall >= 0 else "N/A"
            cost = r.get("cost_estimate", {}).get("cost_per_query_usd", 0)
            cost_str = f"${cost:.8f}" if cost > 0 else "self-hosted"

            print(
                f"  {r['database']:<12} {recall_str:<12} "
                f"{r.get('qps', 0):<10.0f} "
                f"{r.get('latency_p50_ms', 0):<10.1f} "
                f"{r.get('latency_p95_ms', 0):<10.1f} "
                f"{r.get('latency_p99_ms', 0):<10.1f} "
                f"{cost_str}"
            )

        print(f"\n  {'─'*76}")
        print(f"  Index size: {self.dataset['index_vectors'].shape[0]:,} vectors | "
              f"Dimensions: {self.dataset['dimensions']} | "
              f"Top-K: {self.ok_results[0].get('top_k', '?')}")

        # Winner
        if len(self.ok_results) > 1:
            best_recall = max(self.ok_results, key=lambda x: x.get("recall_at_k", 0))
            best_qps    = max(self.ok_results, key=lambda x: x.get("qps", 0))
            best_lat    = min(self.ok_results, key=lambda x: x.get("latency_p99_ms", 9999))
            print(f"\n  🏆 Best recall:  {best_recall['database']} ({best_recall.get('recall_at_k', 0):.4f})")
            print(f"  🏆 Best QPS:     {best_qps['database']} ({best_qps.get('qps', 0):.0f})")
            print(f"  🏆 Best p99:     {best_lat['database']} ({best_lat.get('latency_p99_ms', 0):.1f}ms)")

        print()

    def save_json(self, path: Path):
        report = {
            "generated_at": datetime.utcnow().isoformat(),
            "dataset": {k: v for k, v in self.dataset.items() if k not in ("index_vectors", "query_vectors", "ground_truth")},
            "results": self.results,
        }
        with open(path, "w") as f:
            json.dump(report, f, indent=2, default=str)
        print(f"  [Report] JSON → {path}")

    def save_csv(self, path: Path):
        if not self.ok_results:
            return
        fields = [
            "database", "dataset", "dimensions", "index_size", "query_count",
            "top_k", "recall_at_k", "qps", "ingestion_qps",
            "latency_p50_ms", "latency_p95_ms", "latency_p99_ms",
            "latency_mean_ms", "latency_min_ms", "latency_max_ms",
            "timestamp", "status",
        ]
        with open(path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
            writer.writeheader()
            writer.writerows(self.ok_results)
        print(f"  [Report] CSV  → {path}")

    def save_markdown(self, path: Path):
        lines = [
            f"# Vector DB Benchmark — {self.dataset['name']}",
            f"\n**Generated:** {datetime.utcnow().strftime('%Y-%m-%d %H:%M UTC')}  ",
            f"**Dataset:** {self.dataset['name']} | "
            f"**Dimensions:** {self.dataset['dimensions']} | "
            f"**Index size:** {self.dataset['index_vectors'].shape[0]:,}",
            "",
            "## Results",
            "",
            "| Database | Recall@k | QPS | p50 (ms) | p95 (ms) | p99 (ms) | Cost/Query |",
            "|----------|----------|-----|----------|----------|----------|------------|",
        ]

        for r in sorted(self.ok_results, key=lambda x: x.get("recall_at_k", 0), reverse=True):
            recall = r.get("recall_at_k", -1)
            recall_str = f"{recall:.4f}" if recall >= 0 else "N/A"
            cost = r.get("cost_estimate", {}).get("cost_per_query_usd", 0)
            cost_str = f"${cost:.8f}" if cost > 0 else "self-hosted"
            lines.append(
                f"| {r['database']} | {recall_str} | {r.get('qps', 0):.0f} | "
                f"{r.get('latency_p50_ms', 0):.1f} | "
                f"{r.get('latency_p95_ms', 0):.1f} | "
                f"{r.get('latency_p99_ms', 0):.1f} | {cost_str} |"
            )

        lines += ["", "## Cost Estimates", ""]
        lines += ["| Database | Monthly Storage | Cost/Query | Notes |", "|----------|----------------|------------|-------|"]
        for r in self.ok_results:
            ce = r.get("cost_estimate", {})
            lines.append(
                f"| {r['database']} | ${ce.get('monthly_storage_usd', 0):.2f} | "
                f"${ce.get('cost_per_query_usd', 0):.8f} | {ce.get('note', '')} |"
            )

        with open(path, "w") as f:
            f.write("\n".join(lines))
        print(f"  [Report] MD   → {path}")