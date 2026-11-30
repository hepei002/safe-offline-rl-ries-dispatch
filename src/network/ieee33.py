from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping

import numpy as np


# Baran--Wu 33-bus radial distribution test feeder. Line impedances are in ohm
# and nodal demands are the standard nominal kW/kvar values. Buses use the
# conventional one-based numbering in publications and configuration files.
_BRANCH_DATA = np.asarray(
    [
        (1, 2, 0.0922, 0.0470), (2, 3, 0.4930, 0.2511),
        (3, 4, 0.3660, 0.1864), (4, 5, 0.3811, 0.1941),
        (5, 6, 0.8190, 0.7070), (6, 7, 0.1872, 0.6188),
        (7, 8, 1.7114, 1.2351), (8, 9, 1.0300, 0.7400),
        (9, 10, 0.1044, 0.0740), (10, 11, 0.1966, 0.0650),
        (11, 12, 0.3744, 0.1238), (12, 13, 1.4680, 1.1550),
        (13, 14, 0.5416, 0.7129), (14, 15, 0.5910, 0.5260),
        (15, 16, 0.7463, 0.5450), (16, 17, 1.2890, 1.7210),
        (17, 18, 0.7320, 0.5740), (2, 19, 0.1640, 0.1565),
        (19, 20, 1.5042, 1.3554), (20, 21, 0.4095, 0.4784),
        (21, 22, 0.7089, 0.9373), (3, 23, 0.4512, 0.3083),
        (23, 24, 0.8980, 0.7091), (24, 25, 0.8960, 0.7011),
        (6, 26, 0.2030, 0.1034), (26, 27, 0.2842, 0.1447),
        (27, 28, 1.0590, 0.9337), (28, 29, 0.8042, 0.7006),
        (29, 30, 0.5075, 0.2585), (30, 31, 0.9744, 0.9630),
        (31, 32, 0.3105, 0.3619), (32, 33, 0.3410, 0.5302),
    ],
    dtype=float,
)

_LOAD_DATA = np.asarray(
    [
        (2, 100, 60), (3, 90, 40), (4, 120, 80), (5, 60, 30),
        (6, 60, 20), (7, 200, 100), (8, 200, 100), (9, 60, 20),
        (10, 60, 20), (11, 45, 30), (12, 60, 35), (13, 60, 35),
        (14, 120, 80), (15, 60, 10), (16, 60, 20), (17, 60, 20),
        (18, 90, 40), (19, 90, 40), (20, 90, 40), (21, 90, 40),
        (22, 90, 40), (23, 90, 50), (24, 420, 200), (25, 420, 200),
        (26, 60, 25), (27, 60, 25), (28, 60, 20), (29, 120, 70),
        (30, 200, 600), (31, 150, 70), (32, 210, 100), (33, 60, 40),
    ],
    dtype=float,
)


@dataclass(frozen=True)
class PowerFlowResult:
    converged: bool
    iterations: int
    voltage_pu: np.ndarray
    branch_current_pu: np.ndarray
    branch_apparent_power_mva: np.ndarray
    slack_power_mva: complex
    active_loss_mw: float
    reactive_loss_mvar: float
    min_voltage_pu: float
    max_voltage_pu: float
    max_branch_loading_pu: float
    voltage_violation_count: int
    branch_overload_count: int

    @property
    def feasible(self) -> bool:
        return bool(
            self.converged
            and self.voltage_violation_count == 0
            and self.branch_overload_count == 0
        )


class IEEE33Network:
    """AC backward/forward-sweep model of the IEEE 33-bus radial feeder."""

    def __init__(
        self,
        *,
        base_voltage_kv: float = 12.66,
        base_power_mva: float = 10.0,
        voltage_min_pu: float = 0.95,
        voltage_max_pu: float = 1.05,
        branch_current_limit_pu: float | np.ndarray = 1.0,
        tolerance: float = 1e-9,
        max_iterations: int = 100,
    ) -> None:
        self.n_buses = 33
        self.n_branches = 32
        self.base_voltage_kv = float(base_voltage_kv)
        self.base_power_mva = float(base_power_mva)
        self.voltage_min_pu = float(voltage_min_pu)
        self.voltage_max_pu = float(voltage_max_pu)
        self.tolerance = float(tolerance)
        self.max_iterations = int(max_iterations)

        self.parent = _BRANCH_DATA[:, 0].astype(int) - 1
        self.child = _BRANCH_DATA[:, 1].astype(int) - 1
        z_base_ohm = self.base_voltage_kv**2 / self.base_power_mva
        self.impedance_pu = (
            _BRANCH_DATA[:, 2] + 1j * _BRANCH_DATA[:, 3]
        ) / z_base_ohm
        limits = np.asarray(branch_current_limit_pu, dtype=float)
        self.branch_current_limit_pu = np.broadcast_to(
            limits, (self.n_branches,)
        ).copy()

        self.branch_for_child = np.full(self.n_buses, -1, dtype=int)
        self.children: list[list[int]] = [[] for _ in range(self.n_buses)]
        for branch, (parent, child) in enumerate(zip(self.parent, self.child)):
            self.branch_for_child[child] = branch
            self.children[parent].append(child)

    @staticmethod
    def nominal_load_mw_mvar() -> tuple[np.ndarray, np.ndarray]:
        p = np.zeros(33, dtype=float)
        q = np.zeros(33, dtype=float)
        buses = _LOAD_DATA[:, 0].astype(int) - 1
        p[buses] = _LOAD_DATA[:, 1] / 1000.0
        q[buses] = _LOAD_DATA[:, 2] / 1000.0
        return p, q

    def solve(
        self,
        active_demand_mw: np.ndarray,
        reactive_demand_mvar: np.ndarray,
    ) -> PowerFlowResult:
        """Solve a radial AC power flow; negative demand denotes generation."""

        p = np.asarray(active_demand_mw, dtype=float)
        q = np.asarray(reactive_demand_mvar, dtype=float)
        if p.shape != (self.n_buses,) or q.shape != (self.n_buses,):
            raise ValueError("active and reactive demand must each have shape (33,)")
        if not np.isfinite(p).all() or not np.isfinite(q).all():
            raise ValueError("bus powers must be finite")

        specified_power_pu = (p + 1j * q) / self.base_power_mva
        specified_power_pu[0] = 0.0
        voltage = np.ones(self.n_buses, dtype=complex)
        branch_current = np.zeros(self.n_branches, dtype=complex)
        converged = False
        iterations = 0

        for iterations in range(1, self.max_iterations + 1):
            safe_voltage = np.where(np.abs(voltage) > 1e-8, voltage, 1.0 + 0.0j)
            bus_current = np.conj(specified_power_pu / safe_voltage)
            bus_current[0] = 0.0
            accumulated = bus_current.copy()
            for branch in range(self.n_branches - 1, -1, -1):
                parent = self.parent[branch]
                child = self.child[branch]
                branch_current[branch] = accumulated[child]
                accumulated[parent] += branch_current[branch]

            updated = np.ones(self.n_buses, dtype=complex)
            for branch in range(self.n_branches):
                parent = self.parent[branch]
                child = self.child[branch]
                updated[child] = (
                    updated[parent]
                    - self.impedance_pu[branch] * branch_current[branch]
                )
            if float(np.max(np.abs(updated - voltage))) <= self.tolerance:
                voltage = updated
                converged = True
                break
            voltage = updated

        magnitudes = np.abs(voltage)
        sending_voltage = voltage[self.parent]
        branch_power_mva = (
            sending_voltage * np.conj(branch_current) * self.base_power_mva
        )
        current_loading = np.abs(branch_current) / self.branch_current_limit_pu
        losses_pu = self.impedance_pu * np.abs(branch_current) ** 2
        voltage_violation = (
            (magnitudes < self.voltage_min_pu - 1e-9)
            | (magnitudes > self.voltage_max_pu + 1e-9)
        )
        voltage_violation[0] = False
        branch_overload = current_loading > 1.0 + 1e-9
        slack_power = branch_power_mva[self.parent == 0].sum()

        return PowerFlowResult(
            converged=converged,
            iterations=iterations,
            voltage_pu=magnitudes,
            branch_current_pu=np.abs(branch_current),
            branch_apparent_power_mva=np.abs(branch_power_mva),
            slack_power_mva=complex(slack_power),
            active_loss_mw=float(losses_pu.real.sum() * self.base_power_mva),
            reactive_loss_mvar=float(losses_pu.imag.sum() * self.base_power_mva),
            min_voltage_pu=float(magnitudes.min()),
            max_voltage_pu=float(magnitudes.max()),
            max_branch_loading_pu=float(current_loading.max()),
            voltage_violation_count=int(voltage_violation.sum()),
            branch_overload_count=int(branch_overload.sum()),
        )


def dispatch_to_bus_power(
    dispatch: Mapping[str, float],
    *,
    device_buses: Mapping[str, int] | None = None,
    load_power_factor: float = 0.95,
    heat_pump_power_factor: float = 0.98,
) -> tuple[np.ndarray, np.ndarray]:
    """Map one electricity--heat dispatch decision to IEEE-33 bus demands."""

    buses = {
        "chp": 6,
        "heat_pump": 18,
        "pv": 25,
        "wind": 33,
        "battery": 30,
    }
    if device_buses:
        buses.update({key: int(value) for key, value in device_buses.items()})
    if any(value < 1 or value > 33 for value in buses.values()):
        raise ValueError("device bus numbers must lie in [1, 33]")

    nominal_p, _ = IEEE33Network.nominal_load_mw_mvar()
    base_load = max(float(dispatch.get("electric_load_mw", 0.0)), 0.0)
    weights = nominal_p / max(float(nominal_p.sum()), 1e-12)
    active = weights * base_load
    pf = float(np.clip(load_power_factor, 1e-6, 1.0))
    reactive = active * np.tan(np.arccos(pf))

    hp_electric = float(
        dispatch.get(
            "heat_pump_electric_mw",
            float(dispatch.get("heat_pump_heat_mw_th", 0.0))
            / max(float(dispatch.get("cop_ashp_radiator", 1.0)), 1.0),
        )
    )
    hp_bus = buses["heat_pump"] - 1
    active[hp_bus] += hp_electric
    hp_pf = float(np.clip(heat_pump_power_factor, 1e-6, 1.0))
    reactive[hp_bus] += hp_electric * np.tan(np.arccos(hp_pf))

    active[buses["chp"] - 1] -= float(dispatch.get("chp_electric_mw", 0.0))
    active[buses["pv"] - 1] -= float(
        dispatch.get("pv_used_mw", dispatch.get("pv_available_mw", 0.0))
    )
    active[buses["wind"] - 1] -= float(
        dispatch.get("wind_used_mw", dispatch.get("wind_available_mw", 0.0))
    )
    active[buses["battery"] - 1] += float(dispatch.get("battery_charge_mw", 0.0))
    active[buses["battery"] - 1] -= float(dispatch.get("battery_discharge_mw", 0.0))
    return active, reactive

