"""
databases/weaviate_client.py — Weaviate Benchmark Client

Weaviate: https://weaviate.io
Python SDK: weaviate-client v4
"""
import os
import numpy as np

try:
    import weaviate
    import weaviate.classes as wvc
    WEAVIATE_AVAILABLE = True
except ImportError:
    WEAVIATE_AVAILABLE = False

WEAVIATE_URL = os.environ.get("WEAVIATE_URL", "http://localhost:8080")
WEAVIATE_KEY = os.environ.get("WEAVIATE_API_KEY", "")
CLASS_NAME   = "BenchmarkVector"
BATCH_SIZE   = 500


class WeaviateBenchmark:
    def __init__(self, dimensions: int, top_k: int, ef: int = 200, m: int = 16):
        self.dimensions = dimensions
        self.top_k = top_k
        self.ef = ef
        self.m = m
        self._client = None

    async def connect(self) -> bool:
        if not WEAVIATE_AVAILABLE:
            print("  [Weaviate] weaviate-client not installed")
            return False
        try:
            self._client = weaviate.connect_to_local(
                host=WEAVIATE_URL.replace("http://", "").split(":")[0],
                port=int(WEAVIATE_URL.split(":")[-1]) if ":" in WEAVIATE_URL else 8080,
            )
            self._client.is_ready()
            return True
        except Exception as e:
            print(f"  [Weaviate] Connection error: {e}")
            return False

    async def setup(self):
        if self._client.collections.exists(CLASS_NAME):
            self._client.collections.delete(CLASS_NAME)

        self._client.collections.create(
            name=CLASS_NAME,
            vectorizer_config=wvc.config.Configure.Vectorizer.none(),
            vector_index_config=wvc.config.Configure.VectorIndex.hnsw(
                ef_construction=self.ef,
                max_connections=self.m,
                ef=self.ef,
            ),
        )
        self._collection = self._client.collections.get(CLASS_NAME)

    async def insert(self, vectors: np.ndarray):
        with self._collection.batch.dynamic() as batch:
            for i, vec in enumerate(vectors):
                batch.add_object(
                    properties={"vec_id": i},
                    vector=vec.tolist(),
                )

    async def query(self, vector: np.ndarray) -> list[int]:
        results = self._collection.query.near_vector(
            near_vector=vector.tolist(),
            limit=self.top_k,
            return_properties=["vec_id"],
        )
        return [int(o.properties["vec_id"]) for o in results.objects]

    async def teardown(self):
        if self._client:
            try:
                self._client.collections.delete(CLASS_NAME)
                self._client.close()
            except Exception:
                pass