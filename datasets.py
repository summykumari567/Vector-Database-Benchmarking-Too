"""
datasets.py — Dataset Loader

Supports standard ANN benchmark datasets:
  - GloVe-25, GloVe-100, GloVe-200  (word embeddings)
  - SIFT-128                          (image descriptors)
  - random                            (synthetic Gaussian)
  - custom                            (your own .npy file)

Auto-downloads ANN benchmark datasets from ann-benchmarks.com HDF5 files.
"""
import os
import numpy as np
from pathlib import Path

DATASET_INFO = {
    "glove-25":  {"url": "http://ann-benchmarks.com/glove-25-angular.hdf5",  "dims": 25,  "metric": "angular"},
    "glove-100": {"url": "http://ann-benchmarks.com/glove-100-angular.hdf5", "dims": 100, "metric": "angular"},
    "glove-200": {"url": "http://ann-benchmarks.com/glove-200-angular.hdf5", "dims": 200, "metric": "angular"},
    "sift-128":  {"url": "http://ann-benchmarks.com/sift-128-euclidean.hdf5","dims": 128, "metric": "euclidean"},
}

CACHE_DIR = Path(os.environ.get("DATASET_CACHE_DIR", "./datasets/cache"))


class DatasetLoader:
    @staticmethod
    def list_datasets():
        print("\nAvailable datasets:")
        print(f"  {'Name':<15} {'Dims':<8} {'Metric':<12} Description")
        print(f"  {'─'*60}")
        for name, info in DATASET_INFO.items():
            print(f"  {name:<15} {info['dims']:<8} {info['metric']:<12} ANN Benchmarks standard")
        print(f"  {'random':<15} {'any':<8} {'cosine':<12} Synthetic Gaussian vectors")
        print(f"  {'custom':<15} {'any':<8} {'cosine':<12} Your own .npy file (--data-path)")
        print()

    def load(
        self,
        name: str,
        dimensions: int = 128,
        index_size: int = 100_000,
        query_count: int = 1_000,
        data_path: str = None,
    ) -> dict:
        if name == "random":
            return self._generate_random(dimensions, index_size, query_count)
        elif name == "custom":
            return self._load_custom(data_path, query_count)
        elif name in DATASET_INFO:
            return self._load_ann_benchmark(name, index_size, query_count)
        else:
            raise ValueError(f"Unknown dataset: {name}")

    def _generate_random(self, dims: int, index_size: int, query_count: int) -> dict:
        """Generate synthetic L2-normalized random vectors."""
        print(f"[Dataset] Generating {index_size:,} random {dims}-dim vectors...")
        rng = np.random.default_rng(42)

        index_vecs  = rng.standard_normal((index_size, dims)).astype(np.float32)
        query_vecs  = rng.standard_normal((query_count, dims)).astype(np.float32)

        # L2 normalize
        index_vecs /= np.linalg.norm(index_vecs, axis=1, keepdims=True) + 1e-8
        query_vecs /= np.linalg.norm(query_vecs, axis=1, keepdims=True) + 1e-8

        # Compute approximate ground truth via brute force
        print(f"[Dataset] Computing ground truth (brute force)...")
        ground_truth = self._brute_force_knn(query_vecs, index_vecs, k=100)

        return {
            "name": f"random-{dims}d",
            "dimensions": dims,
            "metric": "cosine",
            "index_vectors": index_vecs,
            "query_vectors": query_vecs,
            "ground_truth": ground_truth,
        }

    def _load_custom(self, data_path: str, query_count: int) -> dict:
        """Load vectors from a .npy file."""
        if not data_path:
            raise ValueError("--data-path required for custom dataset")
        data_path = Path(data_path)
        if not data_path.exists():
            raise FileNotFoundError(f"File not found: {data_path}")

        print(f"[Dataset] Loading custom vectors from {data_path}...")
        all_vecs = np.load(data_path).astype(np.float32)

        if all_vecs.ndim != 2:
            raise ValueError("Expected 2D array of shape (n_vectors, dimensions)")

        split = len(all_vecs) - query_count
        index_vecs = all_vecs[:split]
        query_vecs = all_vecs[split:]

        print(f"[Dataset] Computing ground truth...")
        ground_truth = self._brute_force_knn(query_vecs, index_vecs, k=100)

        return {
            "name": f"custom-{all_vecs.shape[1]}d",
            "dimensions": all_vecs.shape[1],
            "metric": "cosine",
            "index_vectors": index_vecs,
            "query_vectors": query_vecs,
            "ground_truth": ground_truth,
        }

    def _load_ann_benchmark(self, name: str, index_size: int, query_count: int) -> dict:
        """Download and load an ANN benchmark HDF5 dataset."""
        try:
            import h5py
        except ImportError:
            raise ImportError("Install h5py: pip install h5py")

        info = DATASET_INFO[name]
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        cache_file = CACHE_DIR / f"{name}.hdf5"

        if not cache_file.exists():
            print(f"[Dataset] Downloading {name} from ann-benchmarks.com...")
            import urllib.request
            urllib.request.urlretrieve(info["url"], cache_file)
            print(f"[Dataset] Downloaded to {cache_file}")

        print(f"[Dataset] Loading {name}...")
        with h5py.File(cache_file, "r") as f:
            index_vecs = np.array(f["train"][:index_size], dtype=np.float32)
            query_vecs = np.array(f["test"][:query_count], dtype=np.float32)
            ground_truth = np.array(f["neighbors"][:query_count], dtype=np.int32) if "neighbors" in f else None

        return {
            "name": name,
            "dimensions": info["dims"],
            "metric": info["metric"],
            "index_vectors": index_vecs,
            "query_vectors": query_vecs,
            "ground_truth": ground_truth,
        }

    @staticmethod
    def _brute_force_knn(queries: np.ndarray, index: np.ndarray, k: int = 100) -> np.ndarray:
        """Compute exact k-nearest neighbors via brute-force dot product."""
        # Process in batches to avoid memory issues
        batch_size = 100
        results = []
        for i in range(0, len(queries), batch_size):
            batch = queries[i:i + batch_size]
            scores = batch @ index.T  # (batch, index_size)
            top_k = np.argsort(-scores, axis=1)[:, :k]
            results.append(top_k)
        return np.vstack(results)