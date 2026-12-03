"""Translation from public declarations to the private native facade."""

from __future__ import annotations

import os
from typing import Any

try:
    from .. import _native
except ImportError:
    _native = None


def available() -> bool:
    """Return whether the compiled native planning facade is importable."""

    return _native is not None


def local_cpu_budget() -> int:
    """Return the CPU allowance visible to this process."""

    limits = [os.cpu_count() or 1]
    affinity = getattr(os, "sched_getaffinity", None)
    if affinity is not None:
        try:
            allowed = len(affinity(0))
            if allowed:
                limits.append(allowed)
        except OSError:
            pass
    for name in ("SLURM_CPUS_PER_TASK", "SLURM_CPUS_ON_NODE"):
        try:
            limit = int(os.environ.get(name, ""))
        except ValueError:
            continue
        if limit > 0:
            limits.append(limit)
    return min(limits)


def model_thread_budgets(
    longship: Any, names: tuple[str, ...], host_cpus: int
) -> dict[str, int]:
    """Resolve per-program thread limits from the workload's scheduler."""

    scheduler = longship._slurm_scheduler
    if scheduler is None:
        return dict.fromkeys(names, host_cpus)
    limits = scheduler.model_resources.threads
    unknown = limits.keys() - set(names)
    if unknown:
        invalid = ", ".join(sorted(unknown))
        raise ValueError(f"threads names must identify resident programs: {invalid}")
    unspecified = len(names) - len(limits)
    if not unspecified:
        return {name: limits[name] for name in names}
    remaining = max(unspecified, host_cpus - sum(limits.values()))
    quotient, remainder = divmod(remaining, unspecified)
    budgets = iter(quotient + (index < remainder) for index in range(unspecified))
    return {name: limits[name] if name in limits else next(budgets) for name in names}


def compile_runtime_plan(longship: Any) -> dict[str, object]:
    """Resolve resource arithmetic and lifecycle invariants in native C++."""

    if _native is None:
        raise RuntimeError(
            "FoamNordic's native extension is unavailable. Install a binary "
            "wheel or build the package before compiling a Longship plan."
        )

    scheduler = longship._slurm_scheduler
    solver_nodes = 1 if scheduler is None else scheduler.nodes
    solver_tasks = longship.case.ranks if scheduler is None else scheduler.ntasks
    solver_cpus_per_task = (
        1 if scheduler is None else scheduler.cpus_per_task
    )

    placement = _native.PlacementRequest()
    placement.placement = _native.HostPlacement.ATTACHED
    placement.device = _native.InferenceDevice.CPU
    placement.solver_nodes = solver_nodes
    data_path = longship.data_path
    placement.data_path = {
        "auto": _native.DataPathPreference.AUTOMATIC,
        "shm": _native.DataPathPreference.SHARED_MEMORY,
        "uds": _native.DataPathPreference.UNIX_SOCKET,
        "ucx": _native.DataPathPreference.UCX,
        "tcp": _native.DataPathPreference.TCP,
    }[data_path]
    # Availability is verified against the selected build/launch profile later.
    # These flags tell the native planner which explicit declaration is legal.
    placement.shared_memory_available = data_path in {"auto", "shm"}
    placement.unix_socket_available = data_path in {"auto", "uds"}
    placement.ucx_available = data_path == "ucx"

    request = _native.LongshipRequest()
    request.name = longship.name
    request.solver_nodes = solver_nodes
    request.solver_tasks = solver_tasks
    request.solver_cpus_per_task = solver_cpus_per_task
    programs = longship.field_programs
    resident_programs = tuple(
        program
        for program in programs
        if getattr(program, "native_program", None) is None
    )
    program_count = len(resident_programs)
    if not program_count:
        request.host_cpus_per_node = 1
    elif scheduler is not None and scheduler.has_model_resources:
        request.host_cpus_per_node = scheduler.model_resources.cpus_per_task
    elif scheduler is None:
        budget = local_cpu_budget()
        declared_host_cpus = (
            longship.scheduler.model_cpus if longship.scheduler is not None else None
        )
        request.host_cpus_per_node = (
            min(declared_host_cpus, budget)
            if declared_host_cpus is not None
            else max(1, budget - solver_tasks * solver_cpus_per_task)
        )
    else:
        request.host_cpus_per_node = max(1, program_count)
    request.use_model_host = bool(resident_programs)
    request.placement = placement

    plan = _native.plan_longship(request)
    placement_names = {
        _native.HostPlacement.ATTACHED: "attached",
        _native.HostPlacement.CENTRAL: "central",
    }
    data_path_names = {
        _native.DataPath.SHARED_MEMORY: "shm",
        _native.DataPath.UNIX_SOCKET: "uds",
        _native.DataPath.UCX: "ucx",
        _native.DataPath.TCP: "tcp",
    }
    has_program = bool(resident_programs)
    names = tuple(program.name for program in resident_programs)
    budgets = model_thread_budgets(longship, names, plan.host_cpus_per_task)
    return {
        "allocation_nodes": plan.allocation_nodes,
        "allocation_cpus_per_node": plan.allocation_cpus_per_node,
        "solver_tasks": plan.solver_tasks,
        "solver_tasks_per_node": plan.solver_tasks_per_node,
        "solver_cpus_per_task": plan.solver_cpus_per_task,
        "host_tasks": plan.host_tasks,
        "host_cpus_per_task": plan.host_cpus_per_task,
        "model_threads": budgets,
        "placement": {
            "kind": placement_names[plan.placement.placement] if has_program else "none",
            "data_path": data_path_names[plan.placement.data_path] if has_program else "none",
            "host_instances": plan.placement.host_instances,
            "same_allocation": plan.placement.same_allocation,
            "same_node": plan.placement.same_node,
            "coupled_lifetime": plan.placement.coupled_lifetime,
            "reason": plan.placement.reason,
        },
        "lifecycle": {
            "host_starts_first": plan.host_starts_first,
            "fail_together": plan.fail_together,
        },
    }
