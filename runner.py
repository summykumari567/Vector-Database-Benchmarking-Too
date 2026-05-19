"""
runner.py — Benchmark Runner

Orchestrates benchmarking across all vector databases:
  1. Connect to each database
  2. Create collection / index
  3. Insert vectors (measure ingestion throughput)
  4. Run warmup queries
  5. Run timed queries (concurrently)
  6. Calculate recall@k against ground truth
  7. Collect latency percentiles (p50, p95, p99)
  8. Estimate cost per query
  9. Teardown
"""
import asyncio
import time
import numpy as np
from datetime import datetime
from typing import Optional

from databases.qdrant_client   import QdrantBenchmark
from databases.weaviate_client import WeaviateBenchmark
from databases.pinecone_client import PineconeBenchmark
from databases.milvus_client   import MilvusBenchmark
from databases.pgvector_client import PgvectorBenchmark

DB_CLASSES = {
    "qdrant":   QdrantBenchmark,
    "weaviate": WeaviateBenchmark,
    "pinecone": PineconeBenchmark,
    "milvus":   MilvusBenchmark,
    "pgvector": PgvectorBenchmark,
}

# Monthly pricing estimates (USD) per 1M vectors stored + 1M queries
COST_ESTIMATES = {
    "qdrant":   {"storage_per_1m": 25,  "query_per_1m": 0,   "note": "Self-hosted; cloud from $25/mo"},
    "weaviate": {"storage_per_1m": 40,  "query_per_1m": 0,   "note": "Self-hosted; cloud from $25/mo"},
    "pinecone": {"storage_per_1m": 70,  "query_per_1m": 8,   "note": "Serverless: $0.08/1M reads"},
    "milvus":   {"storage_per_1m": 20,  "query_per_1m": 0,   "note": "Self-hosted (free) or Zilliz Cloud"},
    "pgvector": {"storage_per_1m": 15,  "query_per_1m": 0,   "note": "PostgreSQL extension; minimal overhead"},
}


class BenchmarkRunner:
    def __init__(
        self,
        databases: list[str],
        top_k: int = 10,
        ef: int = 200,
        m: int = 16,
        concurrency: int = 10,
        warmup_queries: int = 100,
    ):
        self.databases = databases
        self.top_k = top_k
        self.ef = ef
        self.m = m
        self.concurrency = concurrency
        self.warmup_queries = warmup_queries

    async def run_all(self, dataset: dict) -> list[dict]:
        """Run benchmarks across all configured databases."""
        results = []
        for db_name in self.databases:
            print(f"{'─'*60}")
            print(f"  Benchmarking: {db_name.upper()}")
            print(f"{'─'*60}")
            try:
                result = await self._benchmark_db(db_name, dataset)
                results.append(result)
            except Exception as e:
                print(f"  [ERROR] {db_name}: {e}")
                results.append(self._error_result(db_name, str(e)))
        return results

    async def _benchmark_db(self, db_name: str, dataset: dict) -> dict:
        db_class = DB_CLASSES.get(db_name)
        if not db_class:
            raise ValueError(f"Unknown database: {db_name}")

        db = db_class(
            dimensions=dataset["dimensions"],
            top_k=self.top_k,
            ef=self.ef,
            m=self.m,
        )

        result = {
            "database": db_name,
            "dataset": dataset["name"],
            "dimensions": dataset["dimensions"],
            "index_size": len(dataset["index_vectors"]),
            "query_count": len(dataset["query_vectors"]),
            "top_k": self.top_k,
            "ef": self.ef,
            "m": self.m,
            "timestamp": datetime.utcnow().isoformat(),
            "status": "ok",
        }

        # Connect
        print(f"  Connecting...")
        connected = await db.connect()
        if not connected:
            result["status"] = "connection_failed"
            result["error"] = "Could not connect (is the service running?)"
            print(f"  ✗ Connection failed — skipping")
            return result

        try:
            # Setup collection
            print(f"  Creating collection...")
            await db.setup()

            # Ingest
            print(f"  Indexing {len(dataset['index_vectors']):,} vectors...")
            ingest_start = time.perf_counter()
            await db.insert(dataset["index_vectors"])
            ingest_time = time.perf_counter() - ingest_start
            result["ingestion_time_s"] = round(ingest_time, 2)
            result["ingestion_qps"] = round(len(dataset["index_vectors"]) / ingest_time, 0)
            print(f"  Indexed in {ingest_time:.1f}s ({result['ingestion_qps']:.0f} vectors/s)")

            # Warmup
            if self.warmup_queries > 0:
                print(f"  Warming up ({self.warmup_queries} queries)...")
                warmup_vecs = dataset["query_vectors"][:self.warmup_queries]
                for vec in warmup_vecs:
                    await db.query(vec)

            # Benchmark queries
            print(f"  Running {len(dataset['query_vectors']):,} queries (concurrency={self.concurrency})...")
            latencies, all_results = await self._run_queries(db, dataset["query_vectors"])

            # Recall@k
            recall = self._calculate_recall(
                all_results,
                dataset.get("ground_truth"),
                self.top_k,
            )

            # Stats
            lat_arr = np.array(latencies) * 1000  # convert to ms
            qps = len(latencies) / (sum(latencies) / self.concurrency)

            result.update({
                "recall_at_k": round(recall, 4),
                "qps": round(qps, 1),
                "latency_p50_ms": round(float(np.percentile(lat_arr, 50)), 2),
                "latency_p95_ms": round(float(np.percentile(lat_arr, 95)), 2),
                "latency_p99_ms": round(float(np.percentile(lat_arr, 99)), 2),
                "latency_mean_ms": round(float(np.mean(lat_arr)), 2),
                "latency_min_ms": round(float(np.min(lat_arr)), 2),
                "latency_max_ms": round(float(np.max(lat_arr)), 2),
                "cost_estimate": self._estimate_cost(
                    db_name,
                    len(dataset["index_vectors"]),
                    len(dataset["query_vectors"]),
                ),
            })

            print(f"  ✓ QPS: {result['qps']:.0f}  Recall@{self.top_k}: {result['recall_at_k']:.4f}  p99: {result['latency_p99_ms']:.1f}ms")

        finally:
            await db.teardown()

        return result

    async def _run_queries(self, db, query_vectors: np.ndarray) -> tuple[list, list]:
        """Run queries concurrently using a semaphore."""
        sem = asyncio.Semaphore(self.concurrency)
        latencies = []
        all_results = []
        lock = asyncio.Lock()

        async def query_one(vec):
            async with sem:
                start = time.perf_counter()
                ids = await db.query(vec)
                elapsed = time.perf_counter() - start
                async with lock:
                    latencies.append(elapsed)
                    all_results.append(ids)

        tasks = [query_one(vec) for vec in query_vectors]
        await asyncio.gather(*tasks)
        return latencies, all_results

    def _calculate_recall(
        self,
        results: list[list],
        ground_truth: Optional[np.ndarray],
        k: int,
    ) -> float:
        """Calculate recall@k against ground truth nearest neighbors."""
        if ground_truth is None:
            return -1.0  # No ground truth available

        hits = 0
        total = 0
        for i, result_ids in enumerate(results):
            if i >= len(ground_truth):
                break
            gt_set = set(ground_truth[i][:k])
            result_set = set(result_ids[:k])
            hits += len(gt_set & result_set)
            total += k

        return hits / total if total > 0 else 0.0

    def _estimate_cost(self, db_name: str, index_size: int, query_count: int) -> dict:
        pricing = COST_ESTIMATES.get(db_name, {"storage_per_1m": 0, "query_per_1m": 0})
        monthly_storage = pricing["storage_per_1m"] * (index_size / 1_000_000)
        monthly_queries = pricing["query_per_1m"] * (query_count / 1_000_000)
        cost_per_query  = (monthly_storage + monthly_queries) / max(query_count, 1)
        return {
            "monthly_storage_usd": round(monthly_storage, 4),
            "query_batch_usd": round(monthly_queries, 6),
            "cost_per_query_usd": round(cost_per_query, 8),
            "note": pricing.get("note", ""),
        }

    def _error_result(self, db_name: str, error: str) -> dict:
        return {
            "database": db_name,
            "status": "error",
            "error": error,
            "timestamp": datetime.utcnow().isoformat(),
        }