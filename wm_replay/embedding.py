"""Disk cached query embeddings, preserving the configured framework backend."""
from pathlib import Path
import threading

from or_harness.strategy.embedding_index import (
    LocalHashEmbeddingBackend, OpenAICompatibleEmbeddingBackend, validate_vectors)
from .common import digest, read_json, write_json

_LOCK = threading.Lock()


class CachedQueries:
    def __init__(self, backend, directory, namespace=None):
        self.backend = backend
        self.model_id = backend.model_id
        self.dimension = backend.dimension
        self.directory = Path(directory)
        self.namespace = namespace or self.describe()
        self.calls = 0

    def describe(self):
        return self.backend.describe() if hasattr(self.backend, "describe") else {"model_id": self.model_id}

    def embed_documents(self, texts, *, deadline=None):
        # The lock also prevents duplicate requests for overlapping concurrent batches.
        with _LOCK:
            paths = {text: self.directory / (digest([self.namespace, self.model_id, self.dimension, text]) + ".json")
                     for text in texts}
            found = {text: read_json(path)["vector"] for text, path in paths.items() if path.exists()}
            absent = [text for text in paths if text not in found]
            if absent:
                from or_harness.strategy.embedding_index import embed_queries
                generated = embed_queries(self.backend, absent, deadline=deadline, expected_dimension=self.dimension)
                self.calls += 1
                for text, vector in generated.items():
                    write_json(paths[text], {"vector": vector})
                    found[text] = vector
            return validate_vectors([found[text] for text in texts], len(texts), dimension=self.dimension)

    def embed_query(self, text, *, deadline=None):
        return self.embed_documents([text], deadline=deadline)[0]


def backend_from_config(config, directory):
    import os
    kind = config.get("kind", "none")
    if kind == "none":
        return None
    if kind == "local-hashing":
        backend = LocalHashEmbeddingBackend(dimension=int(config.get("dimension", 384)))
    elif kind == "http":
        backend = OpenAICompatibleEmbeddingBackend(
            base_url=config["base_url"], model_id=config["model"],
            api_key=os.environ.get(config.get("api_key_env", "OR_EMBEDDING_API_KEY"), ""),
            timeout_seconds=float(config.get("timeout_s", 60)))
        backend.dimension = int(config["dimension"])
    else:
        raise ValueError("embedding.kind must be none, local-hashing or http")
    return CachedQueries(backend, directory, namespace=config)
