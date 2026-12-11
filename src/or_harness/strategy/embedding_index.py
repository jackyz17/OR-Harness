"""Rebuildable embedding index for retrieval (discovery layer only).

Split of responsibilities (the design rule this module exists to serve):

- Embedding decides WHICH memories are SEEN. It is a discovery signal and
  nothing else: a cosine similarity is never a quality estimate, never a
  cost, never a failure probability, and never widens a claim's applicability.
- The deterministic structural predicates only prove MACHINE compatibility
  (a necessary check), never full applicability: a rule's semantic
  condition is its ``when`` paragraph, judged by the agent. The machine
  check lives in :mod:`or_harness.strategy.applicability` and is untouched
  by this module.

So this module is deliberately narrow: backend adapters, an atomic
sidecar-JSON vector index, and the two document builders that turn an
execution fact / a strategic entry into comparable text. It stores NO record
snapshot — only ``{id, doc_digest, vector}`` per item — because recall reads
the CURRENT state of a record by id and compares ``doc_digest`` to detect
staleness. An index is therefore pure derived data: rebuildable at any time,
safe to delete, and never a source of truth.

Ports the legacy project's retrieval index (``EmbeddingBackend`` protocol,
OpenAI-compatible adapter over stdlib urllib, thread + ``flock`` rebuild
lock, atomic ``.tmp`` → ``replace()`` publication, ``model_id``
invalidation on load) with two deliberate changes:

1. ``auto`` NO LONGER falls back to local hashing. A hashing backend is a
   deterministic bag-of-features vector — useful for offline tests, but it
   is NOT semantic retrieval, and silently presenting it as one would make
   text similarity look meaningful when it is not. Without a configured
   real model the vector channel is skipped and retrieval degrades to the
   profile path, honestly reported.
2. Credentials come from ``OR_EMBEDDING_BASE_URL`` / ``OR_EMBEDDING_MODEL``
   / ``OR_EMBEDDING_API_KEY``. These are NOT the ``OR_WM_*`` variables: the
   chat model used for outcome prediction and the embedding model may be
   different endpoints with different dimensions, and sharing one variable
   set would silently mix them.

Pure stdlib: ``json`` / ``hashlib`` / ``math`` / ``os`` / ``re`` /
``threading`` / ``urllib`` / ``fcntl``.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import re
import threading
import time
import urllib.request
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Protocol, Sequence, Tuple

from or_harness.core.schema import ExecutionRecord, StrategicEntry
from or_harness.deadline import check_deadline, PlanningDeadlineExceeded
from or_harness.planning_runtime import timed_function
#: ONE digest convention across the harness: the same truncation, the same
#: sort-keys/compact separators, the same ``default=str`` width rules. The
#: helper is imported rather than re-implemented so an index digest can
#: never disagree with a task/snapshot digest about the same text.
from or_harness.world_model.state import _stable_digest

#: The two indexed layers. Named after the layering of the memory itself —
#: facts (execution evidence) vs derived commitments (strategic knowledge).
LAYER_EXECUTION = "execution_evidence"
LAYER_STRATEGIC = "strategic_knowledge"
LAYERS: Tuple[str, ...] = (LAYER_EXECUTION, LAYER_STRATEGIC)

#: Index files live in a sidecar subdirectory of the harness home. They are
#: DERIVED data: deleting the whole directory loses nothing but work.
INDEX_SUBDIR = "index"

#: Payload schema token (versioned independently of the SQLite schema).
INDEX_SCHEMA_VERSION = "1.0"

TOKEN_PATTERN = re.compile(r"[A-Za-z][A-Za-z0-9_+.-]*|[\u4e00-\u9fff]")

#: Readable dimension names for predicate transcription (the grouping
#: features are the only predicate dimensions that exist).
_DIMENSION_LABELS = {
    "resource_coupling": "resource coupling",
    "temporal_coupling": "temporal coupling",
    "route_complexity": "route complexity",
}

# Cross-process/thread lock guard for index writes: parallel ``orx``
# invocations are real (a harness may run several tasks at once), and two
# writers racing on the same ``.tmp`` file clobber each other's payload.
_THREAD_LOCKS: Dict[str, threading.Lock] = {}
_THREAD_LOCKS_GUARD = threading.Lock()


@contextmanager
def _rebuild_lock(index_dir: Path, *, deadline=None):
    """Serialize index writes within a process (thread lock) and across
    processes (flock on a sidecar lock file)."""
    lock_path = Path(index_dir) / ".index_rebuild.lock"
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    key = str(lock_path.resolve())
    with _THREAD_LOCKS_GUARD:
        thread_lock = _THREAD_LOCKS.setdefault(key, threading.Lock())
    from or_harness.planning_runtime import timed_lock, flock
    with timed_lock(thread_lock, deadline=deadline, name="index_thread_lock"):
        with lock_path.open("a+b") as handle:
            if fcntl is not None:
                flock(handle.fileno(), fcntl.LOCK_EX, deadline=deadline, name="index_file_lock")
            try:
                yield
            finally:
                if fcntl is not None:
                    fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def tokenize(text: str) -> List[str]:
    """Lower-cased word/character tokens (CJK falls back to single chars)."""
    return [token.lower() for token in TOKEN_PATTERN.findall(text or "")]


# ---------------------------------------------------------------------------
# Backends
# ---------------------------------------------------------------------------

class EmbeddingBackend(Protocol):
    """The whole backend contract: an identity, a width, and two calls."""

    model_id: str
    dimension: int

    def embed_documents(self, texts: Sequence[str]) -> List[List[float]]:
        ...

    def embed_query(self, text: str) -> List[float]:
        ...


class LocalHashEmbeddingBackend:
    """Deterministic local embedding — EXPLICIT-USE ONLY (never ``auto``).

    Token and character n-gram features are signed-hashed into a fixed dense
    vector; no fitted vocabulary, no external service. This is a lexical
    feature hash, NOT a semantic model: two sentences with the same meaning
    and no shared tokens are unrelated to it. Kept for tests and for an
    explicitly requested offline run (``OR_EMBEDDING_BACKEND=local-hashing``),
    so a hermetic environment can exercise the vector path without pretending
    it has semantic understanding.
    """

    model_id = "local-hashing-embedding-v1"

    def __init__(self, dimension: int = 384):
        self.dimension = dimension

    def embed_documents(self, texts: Sequence[str]) -> List[List[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> List[float]:
        return self._embed(text)

    def _embed(self, text: str) -> List[float]:
        normalized = (text or "").lower()
        features = tokenize(normalized)
        compact = re.sub(r"\s+", "", normalized)
        features.extend(compact[i:i + 3] for i in range(max(0, len(compact) - 2)))
        vector = [0.0] * self.dimension
        for feature in features:
            digest = hashlib.sha256(feature.encode("utf-8")).digest()
            position = int.from_bytes(digest[:4], "big") % self.dimension
            sign = 1.0 if digest[4] & 1 else -1.0
            vector[position] += sign
        norm = math.sqrt(sum(value * value for value in vector))
        return [value / norm for value in vector] if norm else vector


class OpenAICompatibleEmbeddingBackend:
    """Adapter for any OpenAI-compatible ``/embeddings`` endpoint.

    stdlib urllib only, credentials in a header and never persisted; the
    model name comes from the caller/environment, never from a built-in
    registry. ``dimension`` is 0 until the first call reports it.
    """

    def __init__(self, base_url: str, api_key: str, model_id: str,
                 timeout_seconds: float = 60.0):
        if not base_url or not api_key or not model_id:
            raise ValueError("base_url, api_key, and model_id are required")
        self.base_url = base_url.rstrip("/") + "/embeddings"
        self.api_key = api_key
        self.model_id = model_id
        self.dimension = 0
        self.timeout_seconds = float(timeout_seconds)

    def embed_documents(self, texts: Sequence[str], *,
                        deadline: Optional[float] = None) -> List[List[float]]:
        vectors = self._request(list(texts), deadline=deadline)
        if vectors:
            self.dimension = len(vectors[0])
        return vectors

    def embed_query(self, text: str, *,
                    deadline: Optional[float] = None) -> List[float]:
        vectors = self._request([text], deadline=deadline)
        if vectors:
            self.dimension = len(vectors[0])
        return vectors[0]

    def _request(self, texts: List[str], *,
                 deadline: Optional[float] = None) -> List[List[float]]:
        check_deadline(deadline)
        if not texts:
            return []
        body = json.dumps({"model": self.model_id, "input": texts}).encode("utf-8")
        request = urllib.request.Request(
            self.base_url,
            data=body,
            headers={"Authorization": "Bearer " + self.api_key,
                     "Content-Type": "application/json"},
            method="POST",
        )
        from or_harness.deadline_http import read_url
        raw = read_url(request, timeout=self.timeout_seconds, deadline=deadline)
        payload = json.loads(raw.decode("utf-8"))
        check_deadline(deadline)
        rows = payload.get("data") if isinstance(payload, dict) else None
        if not isinstance(rows, list) or len(rows) != len(texts):
            raise EmbeddingBatchError("embedding response count does not match input count")
        by_index = {}
        for row in rows:
            check_deadline(deadline)
            index = row.get("index") if isinstance(row, dict) else None
            if type(index) is not int or not 0 <= index < len(texts) or index in by_index:
                raise EmbeddingBatchError("embedding response has missing, duplicate or invalid index")
            by_index[index] = row.get("embedding")
        vectors = validate_vectors([by_index[i] for i in range(len(texts))],
                                   len(texts), dimension=self.dimension)
        check_deadline(deadline)
        return vectors

    def describe(self) -> Dict[str, Any]:
        """Non-sensitive description: model + host only, never credentials."""
        host = self.base_url.split("//", 1)[-1].split("/", 1)[0]
        return {"source": "remote", "model_id": self.model_id,
                "endpoint_host": host, "dimension": self.dimension}


class EmbeddingBatchError(ValueError):
    """Reject the complete batch: partial/misaligned vectors cannot be used."""

    kind = "embedding_batch_failed"


def validate_vectors(vectors: Any, count: int, *, dimension: int = 0
                     ) -> List[List[float]]:
    if not isinstance(vectors, (list, tuple)) or len(vectors) != count:
        raise EmbeddingBatchError("embedding vector count does not match query count")
    result = []
    width = dimension
    for vector in vectors:
        if not isinstance(vector, (list, tuple)) or not vector:
            raise EmbeddingBatchError("embedding vector is missing or empty")
        width = width or len(vector)
        if len(vector) != width:
            raise EmbeddingBatchError("embedding vector dimensions do not match")
        if any(type(value) not in (int, float) or not math.isfinite(value) for value in vector):
            raise EmbeddingBatchError("embedding vector must contain finite numbers")
        result.append(list(map(float, vector)))
    return result


@timed_function("embedding")
def embed_queries(backend: EmbeddingBackend, texts: Sequence[str], *,
                  deadline: Optional[float] = None,
                  expected_dimension: int = 0) -> Dict[str, List[float]]:
    """Batch exact, unmodified texts once. No retry or backend substitution.

    Deduplicate only byte-identical queries; the raw recall text and the
    whitespace-collapsed history problem remain distinct when they differ.
    """
    check_deadline(deadline)
    unique = list(dict.fromkeys(text for text in texts if (text or "").strip()))
    if not unique:
        return {}
    try:
        vectors = (backend.embed_documents(unique, deadline=deadline)
                   if isinstance(backend, OpenAICompatibleEmbeddingBackend)
                   else backend.embed_documents(unique))
        check_deadline(deadline)
        vectors = validate_vectors(vectors, len(unique), dimension=expected_dimension or backend.dimension)
    except PlanningDeadlineExceeded:
        raise
    except Exception as exc:
        raise EmbeddingBatchError(f"query batch failed: {type(exc).__name__}: {exc}") from exc
    return dict(zip(unique, vectors))


def embed_query(backend: EmbeddingBackend, text: str, *,
                deadline: Optional[float] = None) -> List[float]:
    check_deadline(deadline)
    vector = (backend.embed_query(text, deadline=deadline)
              if isinstance(backend, OpenAICompatibleEmbeddingBackend)
              else backend.embed_query(text))
    check_deadline(deadline)
    return vector


def create_embedding_backend(backend: Optional[str] = None
                             ) -> Optional[EmbeddingBackend]:
    """Build a backend from an explicit name, else from the environment.

    ``auto`` (the default) means: use the OpenAI-compatible endpoint when
    ``OR_EMBEDDING_BASE_URL`` / ``OR_EMBEDDING_MODEL`` / ``OR_EMBEDDING_API_KEY``
    are ALL present; otherwise return ``None`` so the caller degrades to the
    profile path. It never silently substitutes the hashing backend.

    ``local-hashing`` (or ``OR_EMBEDDING_BACKEND=local-hashing``) selects the
    deterministic hashing backend explicitly — tests and hermetic offline
    runs. ADMISSION NOTE: with the hashing backend the index's ``model_id``
    is ``local-hashing-embedding-v1``, so an index built that way is
    invisible to a real model and vice versa. The vector spaces never mix.
    """
    selected = (backend or os.environ.get("OR_EMBEDDING_BACKEND")
                or "auto").strip().lower()
    if selected in ("none", "off", "disabled"):
        return None
    if selected in ("local", "hashing", "local-hashing"):
        return LocalHashEmbeddingBackend()
    if selected not in ("auto", "openai-compatible", "openai", "remote"):
        raise ValueError(f"unsupported embedding backend {selected!r}")
    base_url = os.environ.get("OR_EMBEDDING_BASE_URL", "").strip()
    model_id = os.environ.get("OR_EMBEDDING_MODEL", "").strip()
    api_key = os.environ.get("OR_EMBEDDING_API_KEY", "").strip()
    if not (base_url and model_id and api_key):
        if selected == "auto":
            return None
        raise ValueError(
            "embedding backend 'openai-compatible' requires "
            "OR_EMBEDDING_BASE_URL, OR_EMBEDDING_MODEL, and "
            "OR_EMBEDDING_API_KEY")
    return OpenAICompatibleEmbeddingBackend(base_url, api_key, model_id)


# ---------------------------------------------------------------------------
# Document builders (already-existing fields only — no extra LLM processing)
# ---------------------------------------------------------------------------

def document_execution(record: ExecutionRecord, task_text: str) -> str:
    """The retrieval document of one execution fact.

    Task text FIRST and dominant (it is what a future similar task is
    matched against), then the strategy that was used and the outcome
    summary (status / feasibility / failure count) so "which strategy was
    tried on comparable problems, and how did it go" lives in the same
    vector space.

    The METHOD the execution reports (its planned and/or actually-performed
    steps) is included when the record carries one: "how was this actually
    done" is the question a future task asks of past evidence, and leaving
    it out made the method unsearchable. Records that report no method add
    nothing here — the absent content stays absent, never paraphrased. Only
    fields already on the record are used; no LLM summarization step.
    """
    status = record.quality.get("status")
    feasible = record.quality.get("feasible")
    parts = [
        (task_text or "").strip(),
        f"strategy {record.strategy_id}",
        f"family {record.profile_snapshot.family}",
        f"outcome {status}" if status else "",
        ("feasible" if feasible else "not feasible") if feasible is not None else "",
        f"failures {len(record.failures)}" if record.failures else "",
    ]
    for label, method in (("planned", record.method_planned),
                          ("performed", record.method_actual)):
        if not isinstance(method, dict):
            continue
        name = str(method.get("name") or "").strip()
        steps = [str(s) for s in (method.get("steps") or []) if str(s).strip()]
        if not name and not steps:
            continue
        text = f"{label} method: "
        text += name
        if steps:
            text += (name and " — " or "") + "; ".join(steps)
        parts.append(text)
    return " ".join(part for part in parts if part)


def document_entry(entry: StrategicEntry) -> str:
    """The retrieval document of one strategic entry (knowledge text).

    Composed ENTIRELY of text that ALREADY EXISTS on the entry: the
    harness-written ``applicability`` notes, the entry's STRUCTURED method
    (its ``name``, every ``step``, the ``why`` and the ``fallback``) and
    ``conditions`` note, its structured relation claims, its own recorded
    actions, and a readable transcription of its predicates. No new
    summarization step is invented — a generated paraphrase would be
    unverifiable content masquerading as the claim — and nothing is pulled
    from a built-in directory: a method's name and description are not
    evidence about what ran.

    r20: the entry's ``claim.method`` STEPS and ``claim.conditions`` were
    stored but never reached this document, so a method's later premise or a
    boundary note sat on the entry and was unsearchable. They are appended
    here verbatim (concatenation, no generation) with a deterministic
    line-level de-duplication, so a repeated step is not charged twice while
    genuinely different content is kept. Editing any of these fields moves
    the digest, so the existing stale-vector rule drops the old vector — the
    index must be rebuilt for the knowledge layer (``orx rebuild-index
    --layer strategic``), never silently treated as fresh.
    """
    if entry.rule:
        body = entry.rule.get("body") or {}
        return "\n".join(str(body.get(k) or "") for k in ("when", "do", "expect"))
    parts: List[str] = []
    parts.extend(str(note) for note in entry.applicability if str(note).strip())
    if entry.risk_conditions:
        parts.append("risks: " + "; ".join(str(r) for r in entry.risk_conditions))
    # The entry's stated CLAIM is part of what the knowledge SAYS: a reader
    # searching by text must be able to find "keep the cross-period state",
    # which lives in the claim. Editing the claim moves the digest, so the
    # existing stale-vector rule drops the old vector.
    claim = entry.claim or {}
    claim_text = str(claim.get("text") or "").strip()
    if claim_text:
        parts.append("claim: " + claim_text)
    # The claim's CONDITIONS note (the stated applicability boundary), when
    # the claim carries one. Read verbatim; never a derived condition.
    conditions = claim.get("conditions") or {}
    cond_note = str(conditions.get("note") or "").strip()
    if cond_note:
        parts.append("conditions: " + cond_note)
    # The claim's STRUCTURED METHOD (name + steps + why + fallback). This is
    # the reusable "how"; leaving it out of the document made a recorded
    # method unsearchable.
    method = claim.get("method")
    if isinstance(method, dict):
        name = str(method.get("name") or "").strip()
        steps = [str(s).strip() for s in (method.get("steps") or [])
                 if str(s).strip()]
        if name:
            parts.append("method: " + name)
        if steps:
            parts.append("steps: " + "; ".join(steps))
        why = str(method.get("why") or "").strip()
        if why:
            parts.append("why: " + why)
        fallback = str(method.get("fallback") or "").strip()
        if fallback:
            parts.append("fallback: " + fallback)
    if entry.actions:
        parts.append("actions: " + " ".join(str(a) for a in entry.actions))
    parts.append(readable_predicates(entry.predicates))
    parts.append(f"strategy {entry.strategy_id}")
    return _join_document_parts(parts)


def _join_document_parts(parts: List[str]) -> str:
    """Join document parts, dropping EXACT duplicate lines deterministically.

    A light guard against the same text being appended twice (e.g. an
    applicability note that repeats a claim sentence): parts that are
    byte-identical are kept ONCE, in first-seen order. This compares the
    literal strings only — it never declares two DIFFERENT strings to be the
    same knowledge, so genuinely distinct content always survives.
    """
    seen: set = set()
    kept: List[str] = []
    for part in parts:
        text = str(part or "").strip()
        if not text or text in seen:
            continue
        seen.add(text)
        kept.append(text)
    return " ".join(kept)


def readable_predicates(predicates: Dict[str, Any]) -> str:
    """Plain-text transcription of an applicability predicate set.

    ``family=vrp resource coupling in [0.25, 0.50] temporal coupling
    unknown`` — the same content as the structured predicates, written so
    it can participate in a text similarity comparison. Transcription only:
    it never changes what the predicates mean (the structured form stays the
    authority for matching).
    """
    parts: List[str] = []
    family = predicates.get("family")
    if family:
        parts.append(f"family {family}")
    for dim in ("resource_coupling", "temporal_coupling", "route_complexity"):
        if dim not in predicates:
            continue
        label = _DIMENSION_LABELS.get(dim, dim)
        value = predicates[dim]
        if isinstance(value, str) or value is None:
            parts.append(f"{label} unknown")
            continue
        try:
            lo, hi = (float(x) for x in value)
        except (TypeError, ValueError):
            continue
        parts.append(f"{label} in [{lo:.2f}, {hi:.2f}]")
    return " ".join(parts)


def document_digest(text: str) -> str:
    """Digest of one document's text (the staleness key of an index item)."""
    return _stable_digest(text)


# ---------------------------------------------------------------------------
# Index
# ---------------------------------------------------------------------------

def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    """Cosine similarity; 0.0 for a length mismatch or a zero vector.

    The length guard matters: ``zip`` would silently compare the first N
    components of two vectors from different spaces and return a plausible
    number for it. An incomparable pair scores 0 instead.
    """
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = 0.0
    na = 0.0
    nb = 0.0
    for x, y in zip(a, b):
        dot += x * y
        na += x * x
        nb += y * y
    if na <= 0.0 or nb <= 0.0:
        return 0.0
    return dot / math.sqrt(na * nb)


def _read_only(*args, **kwargs):
    raise TypeError("index snapshot is read-only; rebuild or upsert the index instead")


class _IndexDict(dict):
    __setitem__ = __delitem__ = clear = pop = popitem = setdefault = update = __ior__ = _read_only

    def __deepcopy__(self, memo):
        import copy
        return {copy.deepcopy(k, memo): copy.deepcopy(v, memo) for k, v in self.items()}


class _IndexList(list):
    __setitem__ = __delitem__ = append = extend = insert = pop = remove = clear = reverse = sort = __iadd__ = __imul__ = _read_only

    def __deepcopy__(self, memo):
        import copy
        return [copy.deepcopy(value, memo) for value in self]


def _immutable(value, check=None):
    if check is not None:
        check("index_freeze")
    if isinstance(value, dict):
        for key, child in value.items():
            value[key] = _immutable(child, check)
        return _IndexDict(value)
    if isinstance(value, list):
        # Vector scalars are immutable already; avoid recursively visiting
        # millions of floats. Non-vector containers still freeze recursively.
        for index, child in enumerate(value):
            if isinstance(child, (dict, list)):
                value[index] = _immutable(child, check)
        return _IndexList(value)
    return value


def _file_version(stat):
    # Unlinking an atomically replaced file can change its ctime while an
    # open descriptor still holds the same complete, frozen contents.
    return [stat.st_dev, stat.st_ino, stat.st_mtime_ns, stat.st_size]


def index_read_scope(method):
    """Share one pinned index view through nested context/recall calls."""
    from functools import wraps
    @wraps(method)
    def wrapped(harness, *args, **kwargs):
        index = getattr(harness, "embedding_index", None)
        if index is None:
            return method(harness, *args, **kwargs)
        with index.read_scope(deadline=kwargs.get("deadline")):
            return method(harness, *args, **kwargs)
    return wrapped


class EmbeddingIndex:
    """Atomic sidecar-JSON index over one embedding backend."""

    def __init__(self, index_dir: os.PathLike[str] | str,
                 backend: EmbeddingBackend, *, read_only: bool = False):
        self.index_dir = Path(index_dir)
        self.backend = backend
        self.read_only = read_only
        self._read_scope = ContextVar("embedding_index_read_scope", default=None)
        self._read_deadline = ContextVar("embedding_index_read_deadline", default=None)

    # -- paths -------------------------------------------------------------------

    def path(self, layer: str) -> Path:
        if layer not in LAYERS:
            raise ValueError(f"layer must be one of {LAYERS}")
        return self.index_dir / f"{layer}.embedding.json"

    # -- reads (never write anything) ----------------------------------------------

    @contextmanager
    def read_scope(self, *, deadline=None):
        if self._read_scope.get() is not None:
            previous = self._read_deadline.get()
            token = self._read_deadline.set(deadline if previous is None else previous if deadline is None else min(previous, deadline))
            try:
                yield self
            finally:
                self._read_deadline.reset(token)
            return
        entries = {}
        token = self._read_scope.set(entries)
        deadline_token = self._read_deadline.set(deadline)
        try:
            yield self
        finally:
            for entry in entries.values():
                if entry.get("handle") is not None:
                    entry["handle"].close()
            entries.clear()
            self._read_scope.reset(token)
            self._read_deadline.reset(deadline_token)

    def _read(self, layer, *, items):
        from or_harness.planning_runtime import stage, check as runtime_check, count, current_run
        def check(name):
            runtime_check(name)
            check_deadline(self._read_deadline.get(), stage=name)
        scope = self._read_scope.get()
        owned = scope is None
        entries = {} if owned else scope
        path = self.path(layer)
        try:
            entry = entries.get(layer)
            if entry is None:
                check("index_load")
                try:
                    handle = path.open("r", encoding="utf-8")
                except FileNotFoundError:
                    entry = {"exists": False, "error": "index missing"}
                except OSError as exc:
                    entry = {"exists": True, "error": f"index unreadable: {exc}"}
                else:
                    version = _file_version(os.fstat(handle.fileno()))
                    entry = {"exists": True, "handle": handle, "version": version}
                    # Optional derived metadata speeds status-only callers.
                    # Legacy indices need no migration: they parse once.
                    try:
                        metadata = json.loads(path.with_suffix(path.suffix + ".meta").read_text())
                        if (metadata.get("index_version") == version
                                and isinstance(metadata.get("model_id"), str)
                                and type(metadata.get("dimension")) is int
                                and metadata["dimension"] >= 0
                                and type(metadata.get("count")) is int
                                and metadata["count"] >= 0):
                            entry["metadata"] = metadata
                    except (OSError, ValueError, AttributeError):
                        pass
                    run = current_run()
                    if run is not None:
                        run.index_versions[layer] = version
                entries[layer] = entry
            else:
                count("index_cache_hits")
            if entry.get("error"):
                return entry
            if "payload" not in entry and (items or "metadata" not in entry):
                with stage("index_load_parse"):
                    handle = entry["handle"]
                    if _file_version(os.fstat(handle.fileno())) != entry["version"]:
                        raise EmbeddingBatchError("index changed in place during the frozen read")
                    handle.seek(0)
                    chunks = []
                    while True:
                        check("index_read")
                        chunk = handle.read(1024 * 1024)
                        if not chunk:
                            break
                        chunks.append(chunk)
                    count("index_full_parses")
                    text = "".join(chunks)
                    chunks.clear()
                    payload = json.loads(text)
                    del text
                    check("index_parse")
                    if _file_version(os.fstat(handle.fileno())) != entry["version"]:
                        raise EmbeddingBatchError("index changed in place during the frozen read")
                    if not isinstance(payload, dict):
                        raise ValueError("index payload must be an object")
                    entry["payload"] = _immutable(payload, check)
                    entry["metadata"] = {k: payload.get(k) for k in ("model_id", "dimension")}
                    entry["metadata"]["count"] = len(payload.get("items") or [])
                    check("index_freeze")
            return entry
        except (OSError, ValueError) as exc:
            # Deadline/batch failures are not an empty index.
            if isinstance(exc, EmbeddingBatchError):
                raise
            entry = entries.get(layer, {})
            entry.update(exists=True, error=f"index unreadable: {exc}")
            entries[layer] = entry
            return entry
        finally:
            if owned:
                for entry in entries.values():
                    if entry.get("handle") is not None:
                        entry["handle"].close()

    def _status(self, layer, entry):
        if entry.get("error"):
            return {"layer": layer, "exists": entry["exists"], "usable": False,
                    "reason": entry["error"], "model_id": None, "dimension": None, "count": 0}
        payload = entry["metadata"]
        model_id, stored = payload.get("model_id"), payload.get("dimension")
        reason = None
        if model_id != self.backend.model_id:
            reason = f"embedding model changed (was {model_id}, now {self.backend.model_id})"
        elif self.backend.dimension and stored and int(self.backend.dimension) != int(stored):
            reason = f"embedding dimension changed (index {stored}, backend {self.backend.dimension})"
        return {"layer": layer, "exists": True, "usable": reason is None,
                "reason": reason, "model_id": model_id, "dimension": stored,
                "count": payload["count"]}

    def status(self, layer: str) -> Dict[str, Any]:
        """Health of one layer WITHOUT building it: existence, model id,
        dimension, item count, and whether it is usable by this backend.

        Read-only by construction (no mkdir, no rebuild) so ``recall`` /
        ``doctor`` can report honestly instead of triggering writes.
        """
        return self._status(layer, self._read(layer, items=False))

    def load(self, layer: str) -> Dict[str, Any]:
        """The usable payload of one layer, or ``{}``.

        ``{}`` means "do not use this index", covering every refusal: absent
        file, unreadable file, or a ``model_id`` that is not this backend's.
        The model check is the vector-space isolation rule — vectors from
        two different models are not comparable, so a stale index is never
        partially used.
        """
        entry = self._read(layer, items=True)
        layer_status = self._status(layer, entry)
        if not layer_status["usable"]:
            return {}
        return entry["payload"]

    def items(self, layer: str) -> List[Dict[str, Any]]:
        """Index items of a usable layer (``[]`` when unusable)."""
        return list(self.load(layer).get("items") or [])

    # -- writes --------------------------------------------------------------------

    def rebuild(self, layer: str, documents: Iterable[Tuple[str, str]],
                *, aux_documents: Optional[
                    Iterable[Tuple[str, str]]] = None
                ) -> Dict[str, Any]:
        """Full rebuild from ``(id, document_text)`` pairs, atomically.

        Derives the whole index from current source documents and publishes
        it by writing a ``.tmp`` file and ``replace()``-ing it: a concurrent
        reader sees the old index or the new one, never a half-written file.
        """
        if self.read_only:
            raise ValueError("embedding index is read-only")
        rows = [(str(doc_id), str(text)) for doc_id, text in documents]
        documents_only = [text for _, text in rows]
        vectors = (self.backend.embed_documents(documents_only)
                   if documents_only else [])
        if len(vectors) != len(rows):
            raise ValueError(
                f"backend returned {len(vectors)} vectors for {len(rows)} "
                "documents")
        aux_rows = [(str(doc_id), str(text))
                    for doc_id, text in (aux_documents or [])]
        aux_vectors = (self.backend.embed_documents(
            [text for _, text in aux_rows]) if aux_rows else [])
        if len(aux_vectors) != len(aux_rows):
            raise ValueError(
                f"backend returned {len(aux_vectors)} vectors for "
                f"{len(aux_rows)} auxiliary documents")
        aux_by_id = {doc_id: vector for (doc_id, _text), vector
                     in zip(aux_rows, aux_vectors)}
        dimension = (len(vectors[0]) if vectors else self.backend.dimension)
        items = []
        for (doc_id, text), vector in zip(rows, vectors):
            item = {"id": doc_id, "doc_digest": document_digest(text),
                    "vector": vector}
            if doc_id in aux_by_id:
                # The TASK-TEXT-only vector. A task-text query compared with
                # the whole execution document loses cosine mass to the
                # method/outcome suffix, so its similarity depends on how much
                # method text the document happens to carry. The auxiliary
                # vector makes the problem view compare like with like.
                item["task_vector"] = aux_by_id[doc_id]
            items.append(item)
        payload = {
            "schema_version": INDEX_SCHEMA_VERSION,
            "model_id": self.backend.model_id,
            "dimension": dimension,
            "layer": layer,
            "built_at": time.time(),
            "auxiliary": {"task_text": bool(aux_by_id),
                          "n_task_vectors": len(aux_by_id)},
            "items": items,
        }
        self._publish(layer, payload)
        return {"layer": layer, "items": len(rows),
                "model_id": self.backend.model_id, "dimension": dimension,
                "task_vectors": len(aux_by_id)}

    def upsert(self, layer: str, documents: Iterable[Tuple[str, str]],
               *, aux_documents: Optional[
                   Iterable[Tuple[str, str]]] = None
               ) -> Dict[str, Any]:
        """Incremental write of ``(id, document_text)`` pairs.

        Best-effort by design: callers treat a failure or a refusal as
        "deferred" and keep the fact they already saved. Refuses to touch an
        index built by a DIFFERENT model — merging vectors from two spaces
        would corrupt every future similarity, so the honest answer is to
        report the mismatch and let ``rebuild-index`` (an explicit write
        operation) settle it.
        """
        if self.read_only:
            return {"layer": layer, "upserted": 0, "items": None, "skipped": "embedding index is read-only"}
        rows = [(str(doc_id), str(text)) for doc_id, text in documents]
        if not rows:
            return {"layer": layer, "upserted": 0, "items": None}
        self.index_dir.mkdir(parents=True, exist_ok=True)
        with _rebuild_lock(self.index_dir):
            path = self.path(layer)
            payload: Dict[str, Any] = {
                "schema_version": INDEX_SCHEMA_VERSION,
                "model_id": self.backend.model_id,
                "dimension": self.backend.dimension,
                "layer": layer,
                "built_at": time.time(),
                "items": [],
            }
            if path.exists():
                try:
                    existing = json.loads(path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError):
                    existing = None
                if existing is not None:
                    if existing.get("model_id") != self.backend.model_id:
                        return {
                            "layer": layer, "upserted": 0, "items": None,
                            "skipped": (
                                "index was built by embedding model "
                                f"{existing.get('model_id')!r}, not "
                                f"{self.backend.model_id!r}; run "
                                "`orx rebuild-index` to rebuild it"),
                        }
                    payload = existing
                    payload["items"] = list(existing.get("items") or [])
            vectors = self.backend.embed_documents([text for _, text in rows])
            aux_rows = [(str(doc_id), str(text))
                        for doc_id, text in (aux_documents or [])]
            aux_vectors = (self.backend.embed_documents(
                [text for _, text in aux_rows]) if aux_rows else [])
            aux_by_id = {doc_id: vector for (doc_id, _text), vector
                         in zip(aux_rows, aux_vectors)}
            by_id = {item.get("id"): item for item in payload["items"]}
            for (doc_id, text), vector in zip(rows, vectors):
                item = {"id": doc_id,
                        "doc_digest": document_digest(text),
                        "vector": vector}
                if doc_id in aux_by_id:
                    item["task_vector"] = aux_by_id[doc_id]
                by_id[doc_id] = item
            if aux_by_id:
                payload["auxiliary"] = {"task_text": True,
                                        "n_task_vectors": len(aux_by_id)}
            payload["items"] = [by_id[k] for k in sorted(by_id)]
            payload["model_id"] = self.backend.model_id
            if vectors:
                payload["dimension"] = len(vectors[0])
            payload["built_at"] = time.time()
            self._publish_locked(layer, payload)
        return {"layer": layer, "upserted": len(rows),
                "items": len(payload["items"]),
                "model_id": self.backend.model_id}

    def remove(self, layer: str, ids: Iterable[str]) -> Dict[str, Any]:
        """Drop items by id (e.g. a retired entry). No-op when the index is
        absent or belongs to another model — an index that cannot be trusted
        is never partially edited."""
        if self.read_only:
            return {"layer": layer, "removed": 0, "skipped": "embedding index is read-only"}
        wanted = {str(i) for i in ids}
        if not wanted:
            return {"layer": layer, "removed": 0}
        path = self.path(layer)
        if not path.exists():
            return {"layer": layer, "removed": 0, "skipped": "index missing"}
        self.index_dir.mkdir(parents=True, exist_ok=True)
        with _rebuild_lock(self.index_dir):
            if not path.exists():  # pragma: no cover - raced delete
                return {"layer": layer, "removed": 0, "skipped": "index missing"}
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                return {"layer": layer, "removed": 0,
                        "skipped": "index unreadable"}
            if payload.get("model_id") != self.backend.model_id:
                return {"layer": layer, "removed": 0,
                        "skipped": "index built by another embedding model"}
            before = list(payload.get("items") or [])
            payload["items"] = [item for item in before
                                if item.get("id") not in wanted]
            removed = len(before) - len(payload["items"])
            if removed:
                payload["built_at"] = time.time()
                self._publish_locked(layer, payload)
        return {"layer": layer, "removed": removed}

    def _publish(self, layer: str, payload: Dict[str, Any]) -> None:
        self.index_dir.mkdir(parents=True, exist_ok=True)
        with _rebuild_lock(self.index_dir):
            self._publish_locked(layer, payload)

    def _publish_locked(self, layer: str, payload: Dict[str, Any]) -> None:
        """Atomic publication. Caller holds the rebuild lock."""
        target = self.path(layer)
        temporary = target.with_suffix(target.suffix + ".tmp")
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
            encoding="utf-8")
        temporary.replace(target)
        metadata = {key: payload.get(key) for key in ("model_id", "dimension")}
        metadata.update(count=len(payload.get("items") or []),
                        index_version=_file_version(target.stat()))
        meta_path = target.with_suffix(target.suffix + ".meta")
        meta_tmp = meta_path.with_suffix(meta_path.suffix + ".tmp")
        meta_tmp.write_text(json.dumps(metadata), encoding="utf-8")
        meta_tmp.replace(meta_path)


def index_dir_for(home: os.PathLike[str] | str) -> Path:
    """The sidecar index directory for one harness home."""
    return Path(home) / INDEX_SUBDIR


def describe_backend(backend: Optional[EmbeddingBackend | EmbeddingIndex]) -> Dict[str, Any]:
    """Describe the actual backend, including when passed its index wrapper.

    Identity comes from the backend description/type and model id, never
    from its vector width. Unknown injected backends stay explicitly injected.
    """
    if isinstance(backend, EmbeddingIndex):
        backend = backend.backend
    if backend is None:
        return {"source": "unavailable", "model_id": None, "dimension": None}
    describe = getattr(backend, "describe", None)
    identity = dict(describe()) if callable(describe) else {}
    source = ("local-hashing"
              if isinstance(backend, LocalHashEmbeddingBackend) else "injected")
    identity.setdefault("source", source)
    # The index and remote request use this model id. Complete a partial
    # description without letting a conflicting display label replace it.
    identity["model_id"] = (getattr(backend, "model_id", None)
                            or identity.get("model_id"))
    identity.setdefault("dimension", getattr(backend, "dimension", None))
    return identity
