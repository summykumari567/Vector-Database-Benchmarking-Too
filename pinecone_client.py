"""
databases/pinecone_client.py — Pinecone Benchmark Client

Pinecone: https://pinecone.io
Python SDK: pinecone-client v3+

Requires PINECONE_API_KEY environment variable.
Uses serverless index on AWS us-east-1.
"""
import os
import time
import numpy as np

try:
    from pinecone import Pinecone, ServerlessSpec
    PINECONE_AVAILABLE = True
except ImportError:
    PINECONE_AVAILABLE = False

PINECONE_API_KEY = os.environ.get("PINECONE_API_KEY", "")
INDEX_NAME       = "benchmark-index"
BATCH_SIZE       = 100
CLOUD            = "aws"
REGION           = "us-east-1"


class PineconeBenchmark:
    def __init__(self, dimensions: int, top_k: int, ef: int = 200, m: int = 16):
        self.dimensions = dimensions
        self.top_k = top_k
        self._pc = None
        self._index = None

    async def connect(self) -> bool:
        if not PINECONE_AVAILABLE:
            print("  [Pinecone] pinecone-client not installed")
            return False
        if not PINECONE_API_KEY:
            print("  [Pinecone] PINECONE_API_KEY not set")
            return False
        try:
            self._pc = Pinecone(api_key=PINECONE_API_KEY)
            return True
        except Exception as e:
            print(f"  [Pinecone] Connection error: {e}")
            return False

    async def setup(self):
        # Delete existing index
        existing = [i.name for i in self._pc.list_indexes()]
        if INDEX_NAME in existing:
            self._pc.delete_index(INDEX_NAME)

        self._pc.create_index(
            name=INDEX_NAME,
            dimension=self.dimensions,
            metric="cosine",
            spec=ServerlessSpec(cloud=CLOUD, region=REGION),
        )

        # Wait for index to be ready
        print("  [Pinecone] Waiting for index to be ready...")
        while True:
            status = self._pc.describe_index(INDEX_NAME).status
            if status.get("ready"):
                break
            time.sleep(2)

        self._index = self._pc.Index(INDEX_NAME)

    async def insert(self, vectors: np.ndarray):
        for batch_start in range(0, len(vectors), BATCH_SIZE):
            batch = vectors[batch_start:batch_start + BATCH_SIZE]
            upsert_data = [
                (str(batch_start + i), vec.tolist())
                for i, vec in enumerate(batch)
            ]
            self._index.upsert(vectors=upsert_data)

        # Wait for vectors to be indexed
        print("  [Pinecone] Waiting for vectors to be indexed...")
        while True:
            stats = self._index.describe_index_stats()
            if stats.total_vector_count >= len(vectors):
                break
            time.sleep(3)

    async def query(self, vector: np.ndarray) -> list[int]:
        results = self._index.query(
            vector=vector.tolist(),
            top_k=self.top_k,
        )
        return [int(m.id) for m in results.matches]

    async def teardown(self):
        if self._pc:
            try:
                self._pc.delete_index(INDEX_NAME)
            except Exception:
                pass