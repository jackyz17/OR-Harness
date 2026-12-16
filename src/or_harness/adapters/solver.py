"""Solver adapters: thin availability probes over seven solver bindings.

The harness chooses the concrete solver per situation (strategies only carry a
solver *family* hint); these adapters answer exactly one question: "is this
solver usable in this environment?" Zero-dependency probing — solver packages
are optional extras, discovered at runtime by ``orx doctor``.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import importlib.util
import json
import os
import platform
import sys
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

API_HINTS = {
    "highs": {"entrypoint": "highspy.Highs", "domains": "continuous, integer, binary",
              "constraints": "linear", "time_limit_api": "setOptionValue('time_limit', seconds)",
              "execution_mode": "in-process"},
    "pulp": {"entrypoint": "pulp.LpProblem / LpVariable", "domains": "continuous, integer, binary",
             "constraints": "linear", "time_limit_api": "backend-dependent",
             "execution_mode": "external CBC launch is blocked; use an in-process backend"},
    "ortools": {"entrypoint": "ortools.sat.python.cp_model.CpModel / CpSolver",
                "domains": "integer, boolean", "constraints": "CP-SAT linear, logical, scheduling",
                "time_limit_api": "solver.parameters.max_time_in_seconds", "execution_mode": "in-process"},
    "scip": {"entrypoint": "pyscipopt.Model", "domains": "continuous, integer, binary",
             "constraints": "linear and supported nonlinear", "time_limit_api": "setParam('limits/time', seconds)",
             "execution_mode": "in-process"},
    "copt": {"entrypoint": "coptpy.Envr().createModel()", "domains": "continuous, integer, binary",
             "constraints": "binding-dependent; confirm required type", "time_limit_api": "model.setParam('TimeLimit', seconds)",
             "execution_mode": "in-process; license availability unknown"},
    "pyomo": {"entrypoint": "pyomo.environ.ConcreteModel / SolverFactory",
              "domains": "continuous, integer, binary", "constraints": "backend-dependent",
              "time_limit_api": "backend-dependent", "execution_mode": "external solver launches are blocked"},
    "gurobi": {"entrypoint": "gurobipy.Model", "domains": "continuous, integer, binary",
               "constraints": "binding-dependent; confirm required type", "time_limit_api": "model.Params.TimeLimit",
               "execution_mode": "in-process; remote/license-service networking is blocked"},
}


PACKAGE_DISTRIBUTIONS = {
    "highspy": ("highspy",),
    "pulp": ("PuLP", "pulp"),
    "ortools": ("ortools",),
    "pyscipopt": ("PySCIPOpt", "pyscipopt"),
    "coptpy": ("coptpy",),
    "pyomo": ("Pyomo", "pyomo"),
    "gurobipy": ("gurobipy",),
}


def package_version(api: Optional[str]) -> Optional[str]:
    """Read installed solver package metadata without importing the module."""
    if not api:
        return None
    candidates = PACKAGE_DISTRIBUTIONS.get(str(api), (str(api),))
    for dist in candidates:
        try:
            ver = importlib.metadata.version(dist)
            if ver:
                return str(ver)
        except importlib.metadata.PackageNotFoundError:
            continue
        except Exception:
            continue
    return None


@dataclass
class Availability:
    name: str
    solver_family: str
    api: str
    available: bool
    message: str
    package_version: Optional[str] = None

    def to_dict(self) -> Dict[str, object]:
        return {"name": self.name, "solver_family": self.solver_family,
                "api": self.api, "available": self.available,
                "package_version": self.package_version,
                "message": self.message, "probe_scope": "module_spec_only",
                "runtime_usable": None, "sandbox_usable": None,
                "api_hint": API_HINTS.get(self.name),
                "note": "module discovery does not confirm imports, backend, license or execution in the sandbox"}


class SolverAdapter:
    """Minimal contract: metadata + availability probe."""

    name = "unknown"
    solver_family = "unknown"
    api = "unknown"

    def is_available(self) -> Availability:
        raise NotImplementedError

    def _spec_probe(self, ok_message: str, missing_message: Optional[str] = None
                    ) -> Availability:
        if importlib.util.find_spec(self.api) is None:
            return Availability(self.name, self.solver_family, self.api, False,
                                missing_message or f"{self.api} is not installed")
        return Availability(self.name, self.solver_family, self.api, True,
                            ok_message, package_version=package_version(self.api))


class HiGHSAdapter(SolverAdapter):
    name, solver_family, api = "highs", "milp", "highspy"

    def is_available(self) -> Availability:
        return self._spec_probe("HiGHS (highspy) is available")


class PuLPAdapter(SolverAdapter):
    name, solver_family, api = "pulp", "milp", "pulp"

    def is_available(self) -> Availability:
        return self._spec_probe("PuLP modelling interface discovered; backend usability unconfirmed")


class ORToolsAdapter(SolverAdapter):
    name, solver_family, api = "ortools", "cp_sat", "ortools"

    def is_available(self) -> Availability:
        if importlib.util.find_spec("ortools") is None:
            return Availability(self.name, self.solver_family, self.api, False,
                                "ortools is not installed")
        if importlib.util.find_spec("ortools.sat.python.cp_model") is None:
            return Availability(self.name, self.solver_family, self.api, False,
                                "ortools CP-SAT module is missing")
        return Availability(self.name, self.solver_family, self.api, True,
                            "OR-Tools CP-SAT is available",
                            package_version=package_version(self.api))


class SCIPAdapter(SolverAdapter):
    name, solver_family, api = "scip", "milp", "pyscipopt"

    def is_available(self) -> Availability:
        return self._spec_probe("SCIP (pyscipopt) is available")


class COPTAdapter(SolverAdapter):
    name, solver_family, api = "copt", "milp", "coptpy"

    def is_available(self) -> Availability:
        return self._spec_probe("COPT (coptpy) is available")


class PyomoAdapter(SolverAdapter):
    name, solver_family, api = "pyomo", "milp", "pyomo"

    def is_available(self) -> Availability:
        try:
            found = importlib.util.find_spec("pyomo.environ") is not None
        except ModuleNotFoundError:
            found = False  # parent package itself is missing
        if not found:
            return Availability(self.name, self.solver_family, self.api, False,
                                "pyomo is not installed")
        return Availability(self.name, self.solver_family, self.api, True,
                            "Pyomo is available (a backend solver is also required)",
                            package_version=package_version(self.api))


class GurobiAdapter(SolverAdapter):
    name, solver_family, api = "gurobi", "milp", "gurobipy"

    def is_available(self) -> Availability:
        return self._spec_probe("gurobipy module found; license/runtime not tested")


def canonical_solver_interface(value):
    """Normalize only known adapter/API aliases, never solver families."""
    if not isinstance(value, str) or not value.strip():
        return None
    name = value.strip().lower()
    return {"highspy": "highs", "pyscipopt": "scip", "coptpy": "copt",
            "gurobipy": "gurobi"}.get(name, name)


def default_adapters() -> List[SolverAdapter]:
    return [HiGHSAdapter(), PuLPAdapter(), ORToolsAdapter(), SCIPAdapter(),
            COPTAdapter(), PyomoAdapter(), GurobiAdapter()]


def probe_all(adapters: Optional[List[SolverAdapter]] = None) -> List[Availability]:
    return [a.is_available() for a in (adapters or default_adapters())]


def available_families(adapters: Optional[List[SolverAdapter]] = None) -> Dict[str, List[str]]:
    """family -> [available solver names]; lets the harness map a strategy's
    solver_family hint onto a concrete, usable solver."""
    families: Dict[str, List[str]] = {}
    for avail in probe_all(adapters):
        if avail.available:
            families.setdefault(avail.solver_family, []).append(avail.name)
    return families


MULTI_BACKEND_INTERFACES = ("pyomo", "pulp")

_LICENSE_KEYWORDS = (
    "license", "licence", "gurobi.lic", "copt.lic", "token server",
    "no valid license", "licensing", "academic license",
)


def _norm_opt_text(value: Any) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _extract_backend_info(solver_dict: Dict[str, Any],
                          cap: Dict[str, Any],
                          cfg_vals: Dict[str, Any],
                          canonical_solver: Optional[str]
                          ) -> Tuple[Optional[str], Optional[str]]:
    """Extract factual backend solver & version from recorded evidence only."""
    raw_backend = (
        cap.get("backend_solver")
        or solver_dict.get("backend_solver")
        or solver_dict.get("backend")
        or solver_dict.get("engine")
        or cfg_vals.get("backend_solver")
        or cfg_vals.get("solver_backend")
        or cfg_vals.get("backend")
        or cfg_vals.get("engine")
    )
    backend = _norm_opt_text(raw_backend)
    if backend is not None:
        backend = canonical_solver_interface(backend) or backend.lower()
    raw_bver = (
        cap.get("backend_version")
        or solver_dict.get("backend_version")
        or solver_dict.get("engine_version")
        or cfg_vals.get("backend_version")
        or cfg_vals.get("engine_version")
    )
    bver = _norm_opt_text(raw_bver)
    return backend, bver


def _extract_isolation_fields(executor_caps: Optional[Dict[str, Any]]
                              ) -> Tuple[Optional[str], Optional[bool], Optional[Dict[str, Any]]]:
    """Read real SafePythonExecutor.capabilities() isolation & limits shape."""
    caps = executor_caps if isinstance(executor_caps, dict) else {}
    iso = caps.get("isolation") if isinstance(caps.get("isolation"), dict) else {}
    backend = iso.get("backend")
    available = iso.get("available")
    raw_limits = caps.get("limits") if isinstance(caps.get("limits"), dict) else {}
    limits = {
        k: raw_limits[k]
        for k in ("address_space_bytes", "file_bytes", "blas_omp_threads_default")
        if k in raw_limits and raw_limits[k] is not None
    }
    return backend, available, (limits or None)


def environment_signature(solver_name: Optional[str] = None, *,
                          executor_caps: Optional[Dict[str, Any]] = None,
                          solvers: Optional[Sequence[Availability]] = None,
                          backend_solver: Optional[str] = None,
                          backend_version: Optional[str] = None,
                          python_executable: Optional[str] = None,
                          python_version: Optional[str] = None,
                          ) -> Dict[str, Any]:
    """Deterministic fingerprint of the active Python/solver/isolation runtime.

    Reads real ``SafePythonExecutor.capabilities()`` (nested ``isolation`` and
    ``limits``), actual Python interpreter path/version, zero-import package
    metadata, and optional factual backend solver/version. Never runs live
    solver probes or license checks; unknown fields stay ``None``.
    """
    canonical = canonical_solver_interface(solver_name)
    ver: Optional[str] = None
    if canonical is not None:
        reports = list(solvers) if solvers is not None else probe_all()
        match = next((r for r in reports if r.name == canonical), None)
        if match is not None:
            ver = match.package_version
        elif canonical == "python":
            ver = python_version or platform.python_version()
    py_exec = _norm_opt_text(python_executable) or os.path.realpath(sys.executable)
    py_ver = _norm_opt_text(python_version) or platform.python_version()
    iso_backend, iso_avail, iso_limits = _extract_isolation_fields(executor_caps)
    norm_backend = _norm_opt_text(backend_solver)
    if norm_backend is not None:
        norm_backend = canonical_solver_interface(norm_backend) or norm_backend.lower()
    norm_bver = _norm_opt_text(backend_version)
    payload = {
        "python_executable": py_exec,
        "python_version": py_ver,
        "platform": sys.platform,
        "solver": canonical,
        "package_version": ver,
        "isolation_backend": iso_backend,
        "isolation_available": iso_avail,
        "isolation_limits": iso_limits,
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False)
    env_fp = hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]
    backend_fp = None
    if norm_backend is not None or norm_bver is not None:
        b_blob = json.dumps(
            {"environment_fingerprint": env_fp,
             "backend_solver": norm_backend,
             "backend_version": norm_bver},
            sort_keys=True, separators=(",", ":"), ensure_ascii=False,
        )
        backend_fp = hashlib.sha256(b_blob.encode("utf-8")).hexdigest()[:16]
    return {
        **payload,
        "backend_solver": norm_backend,
        "backend_version": norm_bver,
        "environment_fingerprint": env_fp,
        "backend_fingerprint": backend_fp,
    }


def _iter_capability_evidence(bank: Any) -> List[Dict[str, Any]]:
    """Lightweight read-only projection over executed records (respects memory_freeze).

    Avoids deserializing full ExecutionRecord payloads (e.g. large
    solution_variables / trajectories) on SQLite banks (~20x speedup at scale),
    while falling back cleanly to ``bank.all(memory=True)`` for mock banks.
    """
    if bank is None:
        return []
    store = getattr(bank, "store", None)
    conn = getattr(store, "conn", None)
    if conn is not None:
        try:
            frozen = getattr(store, "memory_freeze", None)
            if frozen:
                sql = (
                    "SELECT e.execution_id, e.created_at, "
                    "json_extract(e.payload, '$.solver'), "
                    "json_extract(e.payload, '$.quality.status'), "
                    "json_extract(e.payload, '$.failures'), "
                    "json_extract(e.payload, '$.execution_features.executed'), "
                    "json_extract(e.payload, '$.execution_features.interface_capability'), "
                    "json_extract(e.payload, '$.execution_features.technical_outcome'), "
                    "json_extract(e.payload, '$.execution_features.execution_config') "
                    "FROM frozen_memory_executions AS f "
                    "CROSS JOIN executions AS e ON e.execution_id = f.execution_id "
                    "WHERE e.source = 'executed' "
                    "ORDER BY e.created_at ASC, e.execution_id ASC"
                )
            else:
                sql = (
                    "SELECT e.execution_id, e.created_at, "
                    "json_extract(e.payload, '$.solver'), "
                    "json_extract(e.payload, '$.quality.status'), "
                    "json_extract(e.payload, '$.failures'), "
                    "json_extract(e.payload, '$.execution_features.executed'), "
                    "json_extract(e.payload, '$.execution_features.interface_capability'), "
                    "json_extract(e.payload, '$.execution_features.technical_outcome'), "
                    "json_extract(e.payload, '$.execution_features.execution_config') "
                    "FROM executions AS e "
                    "WHERE e.source = 'executed' "
                    "ORDER BY e.created_at ASC, e.execution_id ASC"
                )
            rows = []
            for row in conn.execute(sql):
                eid, created_at, raw_solver, status, raw_fails, raw_exec, raw_cap, raw_tech, raw_cfg = row
                solver_dict = json.loads(raw_solver) if isinstance(raw_solver, str) else (raw_solver or {})
                fails = json.loads(raw_fails) if isinstance(raw_fails, str) else (raw_fails or [])
                cap = json.loads(raw_cap) if isinstance(raw_cap, str) else (raw_cap or {})
                tech = json.loads(raw_tech) if isinstance(raw_tech, str) else (raw_tech or {})
                cfg = json.loads(raw_cfg) if isinstance(raw_cfg, str) else (raw_cfg or {})
                executed = bool(raw_exec) if raw_exec is not None else None
                rows.append({
                    "execution_id": str(eid),
                    "created_at": float(created_at or 0.0),
                    "solver": solver_dict if isinstance(solver_dict, dict) else {},
                    "status": status,
                    "failures": fails if isinstance(fails, list) else [],
                    "executed": executed,
                    "interface_capability": cap if isinstance(cap, dict) else {},
                    "technical_outcome": tech if isinstance(tech, dict) else {},
                    "execution_config": cfg if isinstance(cfg, dict) else {},
                })
            return rows
        except Exception:
            pass
    # Fallback for non-SQLite / in-memory test doubles
    rows = []
    for rec in bank.all(memory=True):
        if getattr(rec, "source", None) != "executed":
            continue
        features = getattr(rec, "execution_features", None) or {}
        fails = [
            (f.to_dict() if hasattr(f, "to_dict") else (dict(f) if isinstance(f, dict) else {
                "error_class": getattr(f, "error_class", None),
                "error": getattr(f, "error", None),
            }))
            for f in (getattr(rec, "failures", None) or [])
        ]
        rows.append({
            "execution_id": str(rec.execution_id),
            "created_at": float(getattr(rec, "created_at", 0.0) or 0.0),
            "solver": dict(getattr(rec, "solver", None) or {}),
            "status": (getattr(rec, "quality", None) or {}).get("status"),
            "failures": fails,
            "executed": features.get("executed"),
            "interface_capability": dict(features.get("interface_capability") or {}),
            "technical_outcome": dict(features.get("technical_outcome") or {}),
            "execution_config": dict(features.get("execution_config") or {}),
        })
    rows.sort(key=lambda r: (r["created_at"], r["execution_id"]))
    return rows


def _is_license_failure(receipt: Dict[str, Any], failures: List[Dict[str, Any]]) -> bool:
    texts = [str(receipt.get("normalized_error") or ""), str(receipt.get("failure_cause") or "")]
    for f in failures:
        if isinstance(f, dict):
            texts.append(str(f.get("error") or ""))
    joined = " ".join(texts).lower()
    return any(tok in joined for tok in _LICENSE_KEYWORDS)


def _classify_run_list(runs: List[Dict[str, Any]], *, cur_fp: str, cur_ver: Optional[str],
                       cur_py_exec: Optional[str], cur_iso_backend: Optional[str],
                       expected_backend: Optional[str] = None,
                       expected_backend_version: Optional[str] = None) -> Dict[str, Any]:
    """Classify chronologically sorted capability rows against the active environment."""
    current_clean: List[Tuple[int, Dict[str, Any]]] = []
    current_blocked: List[Tuple[int, Dict[str, Any], bool]] = []
    stale_clean: List[Tuple[int, Dict[str, Any], Optional[str], Optional[str], Optional[str], Optional[str]]] = []
    unconfirmed_clean: List[Tuple[int, Dict[str, Any]]] = []
    observed_config_keys = set()
    observed_statuses = set()

    for idx, row in enumerate(runs):
        cap = row["interface_capability"]
        receipt = row["technical_outcome"]
        status = row["status"]
        failures = row["failures"]
        fail_classes = [f.get("error_class") for f in failures if isinstance(f, dict)]
        is_env_fail = (
            receipt.get("failure_cause") in ("environment_unavailable", "license_unavailable")
            or "environment" in fail_classes
        )
        is_license_fail = is_env_fail and _is_license_failure(receipt, failures)
        is_clean = (
            not is_env_fail
            and (
                receipt.get("label") == 0
                or (
                    row["executed"] is True
                    and status in ("optimal", "feasible", "infeasible", "unbounded")
                    and not failures
                )
            )
        )
        rec_fp = cap.get("environment_fingerprint")
        rec_ver = cap.get("package_version")
        rec_py_exec = cap.get("python_executable")
        rec_iso_backend = cap.get("isolation_backend")
        rec_backend, rec_bver = _extract_backend_info(
            row["solver"], cap, (row["execution_config"].get("values") or {}), cap.get("solver")
        )
        # Old records without complete environment fingerprint (e.g. missing
        # environment_fingerprint or missing python_executable when current env
        # has one) must NEVER be marked verified_current_env.
        has_complete_env = (
            rec_fp is not None
            and (cur_py_exec is None or rec_py_exec is not None)
            and (cur_iso_backend is None or rec_iso_backend is not None)
        )
        same_base_env = (
            has_complete_env
            and rec_fp == cur_fp
            and rec_ver == cur_ver
        )
        backend_matches = True
        backend_changed = False
        if expected_backend is not None:
            if rec_backend is None:
                backend_matches = False
            elif rec_backend != expected_backend:
                backend_matches = False
                backend_changed = True
            elif expected_backend_version is not None:
                if rec_bver is None:
                    backend_matches = False
                elif rec_bver != expected_backend_version:
                    backend_matches = False
                    backend_changed = True
        same_env = same_base_env and backend_matches

        if is_env_fail and same_env:
            current_blocked.append((idx, row, is_license_fail))
        elif is_clean:
            if same_env:
                current_clean.append((idx, row))
                for k in cap.get("observed_config_keys") or []:
                    observed_config_keys.add(str(k))
                cfg_vals = row["execution_config"].get("values") or {}
                for k in cfg_vals:
                    if k != "solver":
                        observed_config_keys.add(str(k))
                if status:
                    observed_statuses.add(str(status))
            elif (has_complete_env and not same_base_env) or (same_base_env and backend_changed):
                stale_clean.append((idx, row, rec_ver, rec_fp, rec_backend, rec_bver))
            else:
                unconfirmed_clean.append((idx, row))

    latest_clean = current_clean[-1] if current_clean else None
    latest_blocked = current_blocked[-1] if current_blocked else None
    # Chronological dominance: a clean run recorded strictly after an env
    # failure restores capability; a newer (or equal-timestamp later) failure
    # invalidates prior reuse.
    blocked_is_latest = (
        latest_blocked is not None
        and (
            latest_clean is None
            or (latest_blocked[1]["created_at"], latest_blocked[0])
            >= (latest_clean[1]["created_at"], latest_clean[0])
        )
    )
    if blocked_is_latest:
        _, row, is_lic = latest_blocked
        status_label = "blocked_current_env"
        reuse_valid = False
        probe_needed = True
        runtime_license_status = "blocked_license" if is_lic else "blocked_environment"
        reason = (
            "recent license failure recorded in the current environment; "
            "re-verify license/runtime availability"
            if is_lic else
            "recent environment failure recorded for this interface in the current environment"
        )
        evidence_id = row["execution_id"]
    elif latest_clean is not None:
        _, row = latest_clean
        status_label = "verified_current_env"
        reuse_valid = True
        probe_needed = False
        runtime_license_status = "confirmed_usable"
        reason = (
            "interface verified in this exact environment; skip routine API probing "
            "unless using an unconfirmed critical API, special constraint, callback, or backend"
        )
        evidence_id = row["execution_id"]
    elif stale_clean:
        _, row, old_ver, old_fp, old_b, old_bv = stale_clean[-1]
        status_label = "stale_env_changed"
        reuse_valid = False
        probe_needed = True
        runtime_license_status = "unknown"
        reason = (
            f"environment or backend changed since {row['execution_id']} "
            f"(package {old_ver!r} -> {cur_ver!r}, fingerprint {old_fp} -> {cur_fp}, "
            f"backend {old_b!r}@{old_bv!r} -> {expected_backend!r}@{expected_backend_version!r}); "
            "re-verify critical interface operations"
        )
        evidence_id = row["execution_id"]
    elif unconfirmed_clean:
        _, row = unconfirmed_clean[-1]
        status_label = "unconfirmed_env"
        reuse_valid = False
        probe_needed = True
        runtime_license_status = "unknown"
        reason = (
            "prior clean execution lacks a complete environment/backend fingerprint "
            "(legacy or partial record); cannot treat as verified_current_env"
        )
        evidence_id = row["execution_id"]
    else:
        status_label = "unverified"
        reuse_valid = False
        probe_needed = True
        runtime_license_status = "unknown"
        reason = "no clean execution recorded for this interface/backend yet; probe only unconfirmed critical APIs"
        evidence_id = None

    return {
        "status": status_label,
        "reuse_valid": reuse_valid,
        "probe_needed": probe_needed,
        "runtime_license_status": runtime_license_status,
        "n_verified_current_env": len(current_clean),
        "last_evidence_execution_id": evidence_id,
        "observed_config_keys": sorted(observed_config_keys),
        "observed_statuses": sorted(observed_statuses),
        "reason": reason,
    }


def verified_solver_capabilities(bank: Any, *,
                                 solvers: Optional[Sequence[Availability]] = None,
                                 executor_caps: Optional[Dict[str, Any]] = None,
                                 backend_solvers: Optional[Dict[str, Tuple[Optional[str], Optional[str]]]] = None,
                                 python_executable: Optional[str] = None,
                                 python_version: Optional[str] = None,
                                 ) -> Dict[str, Dict[str, Any]]:
    """Read-time capability reuse projection over existing Execution Evidence.

    Distinguishes three levels explicitly:
    1. ``module_present`` (module spec discovery only);
    2. ``interface_backend_verified`` (interface + recorded backend ran cleanly
       in this exact Python/package/isolation environment);
    3. ``specific_api_verified`` (always False by default — never inferred from
       ordinary execution or mere appearance of config keys).

    Zero writes; safe in empty and frozen memory homes.
    """
    reports = list(solvers) if solvers is not None else probe_all()
    avail_by_name = {r.name: r for r in reports}
    rows = _iter_capability_evidence(bank)
    by_solver: Dict[str, List[Dict[str, Any]]] = {}
    for row in rows:
        name = canonical_solver_interface(row["solver"].get("name"))
        if name:
            by_solver.setdefault(name, []).append(row)
    names = sorted({r.name for r in reports if r.available} | set(by_solver))
    out: Dict[str, Dict[str, Any]] = {}
    for name in names:
        req_backend, req_bver = (None, None)
        if isinstance(backend_solvers, dict) and name in backend_solvers:
            pair = backend_solvers[name]
            if isinstance(pair, (tuple, list)) and len(pair) == 2:
                req_backend = _norm_opt_text(pair[0])
                if req_backend is not None:
                    req_backend = canonical_solver_interface(req_backend) or req_backend.lower()
                req_bver = _norm_opt_text(pair[1])
            elif isinstance(pair, str):
                req_backend = canonical_solver_interface(pair) or pair.strip().lower()
        current = environment_signature(
            name,
            executor_caps=executor_caps,
            solvers=reports,
            backend_solver=req_backend,
            backend_version=req_bver,
            python_executable=python_executable,
            python_version=python_version,
        )
        cur_fp = current["environment_fingerprint"]
        cur_ver = current["package_version"]
        cur_py_exec = current["python_executable"]
        cur_iso_backend = current["isolation_backend"]
        runs = by_solver.get(name, [])

        # Per-backend breakdown when factual backend evidence exists
        runs_by_backend: Dict[Tuple[Optional[str], Optional[str]], List[Dict[str, Any]]] = {}
        for row in runs:
            b_name, b_ver = _extract_backend_info(
                row["solver"], row["interface_capability"],
                (row["execution_config"].get("values") or {}), name,
            )
            if b_name is not None or b_ver is not None:
                runs_by_backend.setdefault((b_name, b_ver), []).append(row)
        backends_view: Dict[str, Dict[str, Any]] = {}
        for (b_name, b_ver), b_runs in sorted(
            runs_by_backend.items(), key=lambda kv: (kv[0][0] or "", kv[0][1] or "")
        ):
            b_key = f"{b_name or 'unknown'}@{b_ver}" if b_ver else (b_name or "unknown")
            b_cls = _classify_run_list(
                b_runs, cur_fp=cur_fp, cur_ver=cur_ver,
                cur_py_exec=cur_py_exec, cur_iso_backend=cur_iso_backend,
                expected_backend=b_name, expected_backend_version=b_ver,
            )
            backends_view[b_key] = {
                "backend_solver": b_name,
                "backend_version": b_ver,
                **b_cls,
            }

        summary = _classify_run_list(
            runs, cur_fp=cur_fp, cur_ver=cur_ver,
            cur_py_exec=cur_py_exec, cur_iso_backend=cur_iso_backend,
            expected_backend=req_backend, expected_backend_version=req_bver,
        )
        backend_dependent = name in MULTI_BACKEND_INTERFACES
        verified_backends = sorted(
            k for k, v in backends_view.items() if v["status"] == "verified_current_env"
        )
        reason = summary["reason"]
        if backend_dependent and summary["status"] == "verified_current_env" and req_backend is None:
            if verified_backends:
                reason = (
                    f"interface verified in this environment ONLY for recorded backend(s) "
                    f"{verified_backends}; other backends or backend versions remain unverified"
                )
            else:
                reason = (
                    "interface ran cleanly in this environment, but no backend solver identity "
                    "was recorded; do not assume arbitrary backends are usable"
                )
        avail = avail_by_name.get(name)
        out[name] = {
            "solver": name,
            "python_executable": cur_py_exec,
            "python_version": current["python_version"],
            "package_version": cur_ver,
            "backend_solver": req_backend,
            "backend_version": req_bver,
            "backend_dependent": backend_dependent,
            "isolation_backend": cur_iso_backend,
            "isolation_available": current["isolation_available"],
            "isolation_limits": current["isolation_limits"],
            "environment_fingerprint": cur_fp,
            "backend_fingerprint": current["backend_fingerprint"],
            "status": summary["status"],
            "reuse_valid": summary["reuse_valid"],
            "probe_needed": summary["probe_needed"],
            "runtime_license_status": summary["runtime_license_status"],
            "n_verified_current_env": summary["n_verified_current_env"],
            "last_evidence_execution_id": summary["last_evidence_execution_id"],
            "verified_backends": verified_backends,
            "backends": backends_view,
            "observed_config_keys": summary["observed_config_keys"],
            "observed_config_keys_note": (
                "observed config keys indicate presence in prior records only, "
                "never proof that the solver honored them or produced the intended effect"
            ),
            "observed_statuses": summary["observed_statuses"],
            "capability_levels": {
                "module_present": (bool(avail.available) if avail is not None else None),
                "interface_backend_verified": summary["status"] == "verified_current_env",
                "specific_api_verified": False,
                "note": (
                    "1=module_present (discovery only); 2=interface_backend_verified "
                    "(interface and recorded backend ran cleanly in this exact environment); "
                    "3=specific_api_verified (never inferred from ordinary solves: special "
                    "APIs, constraints, callbacks, and config effects remain unverified until evidenced)"
                ),
            },
            "reason": reason,
        }
    return out
