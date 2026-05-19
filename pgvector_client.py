"""
databases/pgvector_client.py — pgvector Benchmark Client

pgvector: https://github.com/pgvector/pgvector
PostgreSQL extension for vector similarity search.

Requires: psycopg2, pgvector extension installed in PostgreSQL.
Index types: HNSW (default) or IVFFlat.
"""
import os
import numpy as np

try:
    import psycopg2
    import psycopg2.extras
    PSYCOPG2_AVAILABLE = True
except ImportError:
    PSYCOPG2_AVAILABLE = False

PG_URL     = os.environ.get("PGVECTOR_URL", "postgresql://postgres:postgres@localhost:5432/benchmark")
TABLE_NAME = "benchmark_vectors"
BATCH_SIZE = 1000


class PgvectorBenchmark:
    def __init__(self, dimensions: int, top_k: int, ef: int = 200, m: int = 16):
        self.dimensions = dimensions
        self.top_k = top_k
        self.ef = ef
        self.m = m
        self._conn = None

    async def connect(self) -> bool:
        if not PSYCOPG2_AVAILABLE:
            print("  [pgvector] psycopg2 not installed")
            return False
        try:
            self._conn = psycopg2.connect(PG_URL)
            self._conn.autocommit = True
            with self._conn.cursor() as cur:
                cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
            return True
        except Exception as e:
            print(f"  [pgvector] Connection error: {e}")
            return False

    async def setup(self):
        with self._conn.cursor() as cur:
            cur.execute(f"DROP TABLE IF EXISTS {TABLE_NAME}")
            cur.execute(f"""
                CREATE TABLE {TABLE_NAME} (
                    id   BIGINT PRIMARY KEY,
                    vec  vector({self.dimensions})
                )
            """)

    async def insert(self, vectors: np.ndarray):
        with self._conn.cursor() as cur:
            for i in range(0, len(vectors), BATCH_SIZE):
                batch = vectors[i:i + BATCH_SIZE]
                rows = [(i + j, vec.tolist()) for j, vec in enumerate(batch)]
                psycopg2.extras.execute_values(
                    cur,
                    f"INSERT INTO {TABLE_NAME} (id, vec) VALUES %s",
                    rows,
                    template="(%s, %s::vector)",
                )

        # Create HNSW index after insertion
        with self._conn.cursor() as cur:
            cur.execute(f"""
                CREATE INDEX ON {TABLE_NAME}
                USING hnsw (vec vector_cosine_ops)
                WITH (m = {self.m}, ef_construction = {self.ef})
            """)
            cur.execute(f"SET hnsw.ef_search = {self.ef}")

    async def query(self, vector: np.ndarray) -> list[int]:
        with self._conn.cursor() as cur:
            cur.execute(f"SET hnsw.ef_search = {self.ef}")
            cur.execute(
                f"SELECT id FROM {TABLE_NAME} ORDER BY vec <=> %s::vector LIMIT %s",
                (vector.tolist(), self.top_k),
            )
            return [row[0] for row in cur.fetchall()]

    async def teardown(self):
        if self._conn:
            try:
                with self._conn.cursor() as cur:
                    cur.execute(f"DROP TABLE IF EXISTS {TABLE_NAME}")
                self._conn.close()
            except Exception:
                pass