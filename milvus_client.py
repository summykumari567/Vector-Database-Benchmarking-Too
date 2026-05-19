"""
databases/milvus_client.py — Milvus Benchmark Client

Milvus: https://milvus.io
Python SDK: pymilvus
"""
import os
import numpy as np

try:
    from pymilvus import (
        connections, utility, Collection,
        FieldSchema, CollectionSchema, DataType,
    )
    MILVUS_AVAILABLE = True
except ImportError:
    MILVUS_AVAILABLE = False

MILVUS_HOST  = os.environ.get("MILVUS_HOST", "localhost")
MILVUS_PORT  = os.environ.get("MILVUS_PORT", "19530")
COLLECTION   = "benchmark"
BATCH_SIZE   = 1000


class MilvusBenchmark:
    def __init__(self, dimensions: int, top_k: int, ef: int = 200, m: int = 16):
        self.dimensions = dimensions
        self.top_k = top_k
        self.ef = ef
        self.m = m
        self._collection = None

    async def connect(self) -> bool:
        if not MILVUS_AVAILABLE:
            print("  [Milvus] pymilvus not installed")
            return False
        try:
            connections.connect(host=MILVUS_HOST, port=MILVUS_PORT)
            return True
        except Exception as e:
            print(f"  [Milvus] Connection error: {e}")
            return False

    async def setup(self):
        if utility.has_collection(COLLECTION):
            utility.drop_collection(COLLECTION)

        fields = [
            FieldSchema(name="id", dtype=DataType.INT64, is_primary=True, auto_id=False),
            FieldSchema(name="embedding", dtype=DataType.FLOAT_VECTOR, dim=self.dimensions),
        ]
        schema = CollectionSchema(fields=fields)
        self._collection = Collection(name=COLLECTION, schema=schema)

        index_params = {
            "index_type": "HNSW",
            "metric_type": "IP",
            "params": {"M": self.m, "efConstruction": self.ef},
        }
        self._collection.create_index("embedding", index_params)
        self._collection.load()

    async def insert(self, vectors: np.ndarray):
        for i in range(0, len(vectors), BATCH_SIZE):
            batch = vectors[i:i + BATCH_SIZE]
            ids = list(range(i, i + len(batch)))
            self._collection.insert([ids, batch.tolist()])
        self._collection.flush()

    async def query(self, vector: np.ndarray) -> list[int]:
        results = self._collection.search(
            data=[vector.tolist()],
            anns_field="embedding",
            param={"metric_type": "IP", "params": {"ef": self.ef}},
            limit=self.top_k,
        )
        return [hit.id for hit in results[0]]

    async def teardown(self):
        try:
            utility.drop_collection(COLLECTION)
        except Exception:
            pass