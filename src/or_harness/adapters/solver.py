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
import platform
import sys
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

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


def environment_signature(solver_name: Optional[str] = None, *,
                          executor_caps: Optional[Dict[str, Any]] = None,
                          solvers: Optional[Sequence[Availability]] = None
                          ) -> Dict[str, Any]:
    """Deterministic fingerprint of the active Python/solver/isolation runtime.

    Used to decide whether prior verified interface capability evidence still
    applies to the current environment without re-probing on every task.
    """
    canonical = canonical_solver_interface(solver_name)
    ver: Optional[str] = None
    if canonical is not None:
        reports = list(solvers) if solvers is not None else probe_all()
        match = next((r for r in reports if r.name == canonical), None)
        if match is not None:
            ver = match.package_version
        elif canonical == "python":
            ver = platform.python_version()
    isolation = (executor_caps or {}).get("isolation") or {}
    payload = {
        "python_version": platform.python_version(),
        "platform": sys.platform,
        "solver": canonical,
        "package_version": ver,
        "isolation_backend": isolation.get("backend"),
        "isolation_available": isolation.get("available"),
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False)
    return {**payload,
            "environment_fingerprint": hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]}


def verified_solver_capabilities(bank: Any, *,
                                 solvers: Optional[Sequence[Availability]] = None,
                                 executor_caps: Optional[Dict[str, Any]] = None
                                 ) -> Dict[str, Dict[str, Any]]:
    """Read-time capability reuse projection over existing Execution Evidence.

    Associates verified interface usability with (solver, package_version,
    environment_fingerprint, observed_config_keys). When the solver version or
    execution environment changes, prior evidence is marked stale so the Agent
    knows to re-verify only the changed interface. Zero writes; safe in empty
    and frozen memory homes.
    """
    reports = list(solvers) if solvers is not None else probe_all()
    records = list(bank.all(memory=True)) if bank is not None else []
    by_solver: Dict[str, List[Any]] = {}
    for rec in records:
        if getattr(rec, "source", None) != "executed":
            continue
        name = canonical_solver_interface((getattr(rec, "solver", None) or {}).get("name"))
        if name:
            by_solver.setdefault(name, []).append(rec)
    names = sorted({r.name for r in reports if r.available} | set(by_solver))
    out: Dict[str, Dict[str, Any]] = {}
    for name in names:
        current = environment_signature(name, executor_caps=executor_caps, solvers=reports)
        cur_fp = current["environment_fingerprint"]
        cur_ver = current["package_version"]
        runs = sorted(by_solver.get(name, []), key=lambda r: (float(getattr(r, "created_at", 0.0)), str(r.execution_id)))
        current_clean = []
        current_env_blocked = []
        stale_clean = []
        unconfirmed_clean = []
        observed_config_keys = set()
        observed_statuses = set()
        for rec in runs:
            features = getattr(rec, "execution_features", None) or {}
            cap = features.get("interface_capability") or {}
            receipt = features.get("technical_outcome") or {}
            status = (getattr(rec, "quality", None) or {}).get("status")
            fail_classes = [getattr(f, "error_class", None) for f in (getattr(rec, "failures", None) or [])]
            is_env_fail = (receipt.get("failure_cause") == "environment_unavailable"
                           or "environment" in fail_classes)
            is_clean = (not is_env_fail and (
                receipt.get("label") == 0
                or (features.get("executed") is True and status in ("optimal", "feasible", "infeasible", "unbounded")
                    and not getattr(rec, "failures", None))))
            rec_fp = cap.get("environment_fingerprint")
            rec_ver = cap.get("package_version")
            same_env = (rec_fp is not None and rec_fp == cur_fp and rec_ver == cur_ver)
            if is_env_fail and same_env:
                current_env_blocked.append(rec)
            elif is_clean:
                if same_env:
                    current_clean.append(rec)
                    for k in cap.get("observed_config_keys") or []:
                        observed_config_keys.add(str(k))
                    cfg_vals = (features.get("execution_config") or {}).get("values") or {}
                    for k in cfg_vals:
                        if k != "solver":
                            observed_config_keys.add(str(k))
                    if status:
                        observed_statuses.add(str(status))
                elif rec_fp is not None:
                    stale_clean.append((rec, rec_ver, rec_fp))
                else:
                    unconfirmed_clean.append(rec)
        latest_clean = current_clean[-1] if current_clean else None
        latest_blocked = current_env_blocked[-1] if current_env_blocked else None
        if latest_blocked is not None and (
                latest_clean is None or float(latest_blocked.created_at) >= float(latest_clean.created_at)):
            status_label = "blocked_current_env"
            reuse_valid = False
            probe_needed = True
            reason = "recent environment failure recorded for this interface in the current environment"
            evidence_id = latest_blocked.execution_id
        elif latest_clean is not None:
            status_label = "verified_current_env"
            reuse_valid = True
            probe_needed = False
            reason = ("interface verified in this exact environment; skip routine API probing "
                      "unless using an unconfirmed critical API feature")
            evidence_id = latest_clean.execution_id
        elif stale_clean:
            rec, old_ver, old_fp = stale_clean[-1]
            status_label = "stale_env_changed"
            reuse_valid = False
            probe_needed = True
            reason = (f"environment changed since {rec.execution_id} "
                      f"(version {old_ver!r} -> {cur_ver!r}, fingerprint {old_fp} -> {cur_fp}); "
                      "re-verify critical interface operations")
            evidence_id = rec.execution_id
        elif unconfirmed_clean:
            rec = unconfirmed_clean[-1]
            status_label = "unconfirmed_env"
            reuse_valid = False
            probe_needed = True
            reason = "prior clean execution has no recorded environment fingerprint; verify only unconfirmed critical APIs"
            evidence_id = rec.execution_id
        else:
            status_label = "unverified"
            reuse_valid = False
            probe_needed = True
            reason = "no clean execution recorded for this interface yet; probe only unconfirmed critical APIs"
            evidence_id = None
        out[name] = {
            "solver": name,
            "package_version": cur_ver,
            "environment_fingerprint": cur_fp,
            "status": status_label,
            "reuse_valid": reuse_valid,
            "probe_needed": probe_needed,
            "n_verified_current_env": len(current_clean),
            "last_evidence_execution_id": evidence_id,
            "observed_config_keys": sorted(observed_config_keys),
            "observed_statuses": sorted(observed_statuses),
            "reason": reason,
        }
    return out
