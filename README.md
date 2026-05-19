# Vector Database Benchmarking Tool

![Python](https://img.shields.io/badge/Python-3.11%2B-blue?logo=python)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker)
![Grafana](https://img.shields.io/badge/Grafana-Dashboard-F46800?logo=grafana)
![Status](https://img.shields.io/badge/Status-Active-brightgreen)

Benchmark Pinecone, Weaviate, Qdrant, Milvus, and pgvector against your real datasets. Tests recall@k, QPS, latency percentiles, and cost per query at scale.

---

## Project Status

| Component | Status |
|---|---|
| Qdrant Client | ✅ Complete |
| Weaviate Client | ✅ Complete |
| Pinecone Client | ✅ Complete |
| Milvus Client | ✅ Complete |
| pgvector Client | ✅ Complete |
| Dataset Loader (GloVe, SIFT, random, custom) | ✅ Complete |
| Benchmark Runner (concurrent queries) | ✅ Complete |
| Recall@k Calculation | ✅ Complete |
| Latency Percentiles (p50/p95/p99) | ✅ Complete |
| Cost Per Query Estimation | ✅ Complete |
| Reports (JSON / CSV / Markdown) | ✅ Complete |
| Grafana Dashboard | ✅ Complete |
| Prometheus Metrics Push | ✅ Complete |
| Docker Compose (all databases) | ✅ Complete |

---

## Project Structure

```
vector-db-benchmarking-tool/
├── main.py                      # CLI entry point
├── runner.py                    # Benchmark orchestrator
├── datasets.py                  # Dataset loader (GloVe, SIFT, random, custom)
├── reporter.py                  # JSON / CSV / Markdown report generator
├── grafana_exporter.py          # Prometheus Pushgateway exporter
├── databases/
│   ├── __init__.py
│   ├── qdrant_client.py         # Qdrant benchmark client
│   ├── weaviate_client.py       # Weaviate benchmark client
│   ├── pinecone_client.py       # Pinecone benchmark client
│   ├── milvus_client.py         # Milvus benchmark client
│   └── pgvector_client.py       # pgvector benchmark client
├── grafana/
│   └── dashboards/
│       └── vdb_benchmark.json   # Grafana dashboard JSON
├── benchmarks/                  # Output directory for results
├── datasets/cache/              # Auto-downloaded dataset cache
├── docker-compose.yml           # All DBs + Prometheus + Grafana
├── requirements.txt
├── .env.example
└── README.md
```

---

## Quick Start

### 1. Start all databases

```bash
docker-compose up -d qdrant weaviate pgvector
```

### 2. Install dependencies

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Run a benchmark

```bash
# Benchmark Qdrant vs pgvector with random vectors
python main.py --databases qdrant pgvector --dataset random --queries 5000

# Benchmark all databases with GloVe-100
python main.py --databases all --dataset glove-100 --queries 10000 --index-size 50000

# Benchmark with your own vectors
python main.py --databases qdrant weaviate --dataset custom --data-path ./my_vecs.npy
```

---

## CLI Options

| Option | Default | Description |
|---|---|---|
| `--databases` | `qdrant` | Databases to test: `qdrant weaviate pinecone milvus pgvector all` |
| `--dataset` | `random` | `glove-25 glove-100 glove-200 sift-128 random custom` |
| `--data-path` | — | Path to custom `.npy` file (required for `custom`) |
| `--queries` | `1000` | Number of query vectors |
| `--index-size` | `100000` | Vectors to index |
| `--dimensions` | `128` | Vector dimensions (random dataset only) |
| `--top-k` | `10` | Nearest neighbors to retrieve |
| `--ef` | `200` | HNSW ef search parameter |
| `--m` | `16` | HNSW M graph connections |
| `--concurrency` | `10` | Concurrent query workers |
| `--warmup` | `100` | Warmup queries before measuring |
| `--output` | `results` | Output directory |
| `--format` | `all` | Report format: `json csv markdown all` |
| `--no-grafana` | `false` | Skip Prometheus push |
| `--list-datasets` | — | List available datasets and exit |

---

## Example Output

```
════════════════════════════════════════════════════════════════════════════════
  BENCHMARK RESULTS — RANDOM-128D
  2025-01-15 14:23:01 UTC
════════════════════════════════════════════════════════════════════════════════

  Database     Recall@k     QPS        p50 (ms)   p95 (ms)   p99 (ms)   Cost/Query
  ────────────────────────────────────────────────────────────────────────────
  qdrant       0.9821       12450      0.8        1.4        2.1        self-hosted
  pgvector     0.9634       4230       2.3        5.1        8.9        self-hosted
  weaviate     0.9712       8100       1.2        2.8        4.2        self-hosted
  pinecone     0.9890       6300       1.6        3.2        5.1        $0.00000013

  🏆 Best recall:  pinecone (0.9890)
  🏆 Best QPS:     qdrant (12450)
  🏆 Best p99:     qdrant (2.1ms)
```

---

## Metrics Explained

| Metric | Description |
|---|---|
| **Recall@k** | Fraction of true nearest neighbors found (0–1). Higher = more accurate. |
| **QPS** | Queries per second under concurrent load. Higher = faster. |
| **p50 latency** | Median query latency in milliseconds. |
| **p95 latency** | 95th percentile latency — most users see this or better. |
| **p99 latency** | 99th percentile — worst-case latency experienced by 1% of queries. |
| **Ingestion QPS** | Vectors indexed per second during bulk insert. |
| **Cost/query** | Estimated USD cost per query (cloud pricing for managed services). |

---

## Grafana Dashboard

```bash
# Start Prometheus + Grafana
docker-compose up -d prometheus pushgateway grafana

# Run benchmark and push metrics
python main.py --databases qdrant weaviate pgvector --dataset random
```

Open http://localhost:3000 (admin/admin) → Import `grafana/dashboards/vdb_benchmark.json`

---

## Supported Datasets

| Dataset | Dimensions | Metric | Source |
|---|---|---|---|
| `glove-25` | 25 | Angular (cosine) | GloVe word embeddings |
| `glove-100` | 100 | Angular (cosine) | GloVe word embeddings |
| `glove-200` | 200 | Angular (cosine) | GloVe word embeddings |
| `sift-128` | 128 | Euclidean | SIFT image descriptors |
| `random` | any | Cosine | Synthetic Gaussian |
| `custom` | any | Cosine | Your own `.npy` file |

GloVe and SIFT datasets are auto-downloaded from ann-benchmarks.com.

---

## Environment Variables

| Variable | Default | Description |
|---|---|---|
| `PINECONE_API_KEY` | — | Required for Pinecone |
| `QDRANT_URL` | `http://localhost:6333` | Qdrant server URL |
| `WEAVIATE_URL` | `http://localhost:8080` | Weaviate server URL |
| `MILVUS_HOST` | `localhost` | Milvus host |
| `MILVUS_PORT` | `19530` | Milvus port |
| `PGVECTOR_URL` | `postgresql://postgres:postgres@localhost:5432/benchmark` | pgvector connection string |
| `PROMETHEUS_PUSHGATEWAY` | `http://localhost:9091` | Prometheus pushgateway URL |
| `DATASET_CACHE_DIR` | `./datasets/cache` | Where to cache downloaded datasets |

---

