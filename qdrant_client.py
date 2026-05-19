"""
databases/qdrant_client.py — Qdrant Benchmark Client

Qdrant: https://qdrant.tech
Python SDK: qdrant-client

Collection uses HNSW index with cosine distance.
"""
import os
import numpy as np

try:
    from qdrant_client import QdrantClient
    from qdrant_client.models import (
        Distance, VectorParams, PointStruct,
        SearchParams, HnswConfigDiff,
    )
    QDRANT_AVAILABLE = True
except ImportError:
    QDRANT_AVAILABLE = False

QDRANT_URL  = os.environ.get("QDRANT_URL",  "http://localhost:6333")
QDRANT_KEY  = os.environ.get("QDRANT_API_KEY", "")
COLLECTION  = "benchmark"
BATCH_SIZE  = 1000


class QdrantBenchmark:
    def __init__(self, dimensions: int, top_k: int, ef: int = 200, m: int = 16):
        self.dimensions = dimensions
        self.top_k = top_k
        self.ef = ef
        self.m = m
        self._client = None

    async def connect(self) -> bool:
        if not QDRANT_AVAILABLE:
            print("  [Qdrant] qdrant-client not installed")
            return False
        try:
            kwargs = {"url": QDRANT_URL}
            if QDRANT_KEY:
                kwargs["api_key"] = QDRANT_KEY
            self._client = QdrantClient(**kwargs)
            self._client.get_collections()
            return True
        except Exception as e:
            print(f"  [Qdrant] Connection error: {e}")
            return False

    async def setup(self):
        # Delete if exists
        try:
            self._client.delete_collection(COLLECTION)
        except Exception:
            pass

        self._client.create_collection(
            collection_name=COLLECTION,
            vectors_config=VectorParams(
                size=self.dimensions,
                distance=Distance.COSINE,
            ),
            hnsw_config=HnswConfigDiff(m=self.m, ef_construct=self.ef),
        )

    async def insert(self, vectors: np.ndarray):
        points = []
        for i, vec in enumerate(vectors):
            points.append(PointStruct(id=i, vector=vec.tolist()))
            if len(points) == BATCH_SIZE:
                self._client.upsert(COLLECTION, points)
                points = []
        if points:
            self._client.upsert(COLLECTION, points)

    async def query(self, vector: np.ndarray) -> list[int]:
        results = self._client.search(
            collection_name=COLLECTION,
            query_vector=vector.tolist(),
            limit=self.top_k,
            search_params=SearchParams(hnsw_ef=self.ef),
        )
        return [r.id for r in results]

    async def teardown(self):
        if self._client:
            try:
                self._client.delete_collection(COLLECTION)
            except Exception:
                pass