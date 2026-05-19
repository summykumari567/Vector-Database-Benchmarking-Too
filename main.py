"""
Vector Database Benchmarking Tool
Benchmarks Pinecone, Weaviate, Qdrant, Milvus, and pgvector
against real datasets. Tests recall@k, QPS, latency percentiles,
and cost per query at scale.

Usage:
    python main.py --databases qdrant weaviate --dataset glove-100 --queries 10000
    python main.py --databases all --dataset custom --data-path ./my_vectors.npy
    python main.py --list-datasets
"""
import argparse
import asyncio
import json
import sys
from datetime import datetime
from pathlib import Path

from runner import BenchmarkRunner
from reporter import BenchmarkReporter
from datasets import DatasetLoader


def parse_args():
    parser = argparse.ArgumentParser(
        description="Vector Database Benchmarking Tool",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--databases", nargs="+",
        choices=["pinecone", "weaviate", "qdrant", "milvus", "pgvector", "all"],
        default=["qdrant"],
        help="Vector databases to benchmark",
    )
    parser.add_argument(
        "--dataset",
        choices=["glove-25", "glove-100", "glove-200", "sift-128", "random", "custom"],
        default="random",
        help="Dataset to use for benchmarking",
    )
    parser.add_argument("--data-path",  default=None, help="Path to custom .npy vectors file")
    parser.add_argument("--queries",    type=int, default=1000,  help="Number of queries to run")
    parser.add_argument("--top-k",      type=int, default=10,    help="Number of nearest neighbors")
    parser.add_argument("--dimensions", type=int, default=128,   help="Vector dimensions (for random dataset)")
    parser.add_argument("--index-size", type=int, default=100000,help="Number of vectors to index")
    parser.add_argument("--ef",         type=int, default=200,   help="HNSW ef parameter (search quality)")
    parser.add_argument("--m",          type=int, default=16,    help="HNSW M parameter (graph connections)")
    parser.add_argument("--output",     default="results",       help="Output directory for results")
    parser.add_argument("--format",     choices=["json", "csv", "markdown", "all"], default="all")
    parser.add_argument("--list-datasets", action="store_true",  help="List available datasets and exit")
    parser.add_argument("--no-grafana", action="store_true",     help="Skip Grafana metric push")
    parser.add_argument("--concurrency",type=int, default=10,    help="Concurrent query workers")
    parser.add_argument("--warmup",     type=int, default=100,   help="Warmup queries before measuring")

    return parser.parse_args()


async def main():
    args = parse_args()

    if args.list_datasets:
        DatasetLoader.list_datasets()
        return

    # Resolve database list
    db_list = (
        ["pinecone", "weaviate", "qdrant", "milvus", "pgvector"]
        if "all" in args.databases
        else args.databases
    )

    print(f"\n{'='*60}")
    print(f"  VECTOR DATABASE BENCHMARKING TOOL")
    print(f"{'='*60}")
    print(f"  Databases  : {', '.join(db_list)}")
    print(f"  Dataset    : {args.dataset}")
    print(f"  Index size : {args.index_size:,} vectors")
    print(f"  Queries    : {args.queries:,}")
    print(f"  Top-K      : {args.top_k}")
    print(f"  Dimensions : {args.dimensions}")
    print(f"{'='*60}\n")

    # Load dataset
    loader = DatasetLoader()
    dataset = loader.load(
        name=args.dataset,
        dimensions=args.dimensions,
        index_size=args.index_size,
        query_count=args.queries,
        data_path=args.data_path,
    )
    print(f"[Dataset] {dataset['name']}: {dataset['index_vectors'].shape} index, {dataset['query_vectors'].shape} queries\n")

    # Run benchmarks
    runner = BenchmarkRunner(
        databases=db_list,
        top_k=args.top_k,
        ef=args.ef,
        m=args.m,
        concurrency=args.concurrency,
        warmup_queries=args.warmup,
    )

    results = await runner.run_all(dataset)

    # Generate reports
    output_dir = Path(args.output)
    output_dir.mkdir(exist_ok=True)

    reporter = BenchmarkReporter(results, dataset)
    reporter.print_summary()

    if args.format in ("json", "all"):
        reporter.save_json(output_dir / f"results_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.json")
    if args.format in ("csv", "all"):
        reporter.save_csv(output_dir / f"results_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.csv")
    if args.format in ("markdown", "all"):
        reporter.save_markdown(output_dir / f"results_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.md")

    print(f"\n[Results] Saved to ./{args.output}/")

    # Push to Grafana if available
    if not args.no_grafana:
        try:
            from grafana_exporter import GrafanaExporter
            exporter = GrafanaExporter()
            exporter.push(results)
            print("[Grafana] Metrics pushed successfully")
        except Exception as e:
            print(f"[Grafana] Skipped: {e}")


if __name__ == "__main__":
    asyncio.run(main())