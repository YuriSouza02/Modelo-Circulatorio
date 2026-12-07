from __future__ import annotations

import copy
import logging
import math
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Literal

import numpy as np
import numpy.typing as npt

from .time_varying_elastance import HAS_NUMBA, njit

logger = logging.getLogger(__name__)

_HALF_PI = 0.5 * math.pi
_INV_PI = 1.0 / math.pi


def pack_valve_params(Rmin: float, Rmax: float, slope: float = 200.0) -> npt.NDArray[np.float64]:
    """Empacotar parâmetros da válvula: [ln(Rmin), ln(Rmax/Rmin), -pi/2 * slope]."""
    ln_rmin = math.log(Rmin)
    return np.array([ln_rmin, math.log(Rmax) - ln_rmin, -_HALF_PI * slope], dtype=np.float64)


@njit(cache=True)
def valve_flux_nb(
    p1: float, p2: float, ln_rmin: float, delta_ln_r: float, neg_k: float
) -> float:
    """Calcular fluxo valvular Q = (p1 - p2) / R(p1, p2) via exp()."""
    dp = p1 - p2
    h = math.atan(neg_k * dp) * _INV_PI + 0.5
    return dp * math.exp(-(ln_rmin + delta_ln_r * h))


def deep_update(base: dict[str, Any], updates: dict[str, Any]) -> dict[str, Any]:
    """Mesclar dicionários recursivamente sem mutar o original."""
    result = copy.deepcopy(base)
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_update(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


class CirculationModel(ABC):
    """Classe base abstrata para modelos 0D de circulação cardiovascular."""

    def __init__(
        self,
        parameters: dict[str, Any] | None = None,
        outdir: str | Path = Path("results"),
        verbose: bool = False,
        initial_state: dict[str, float] | None = None,
        **kwargs: Any,
    ) -> None:
        self.verbose = verbose
        self.outdir = Path(outdir)
        self.parameters = deep_update(type(self).default_parameters(), parameters or {})

        base_init = type(self).default_initial_conditions()
        if initial_state:
            invalid = set(initial_state) - set(base_init)
            if invalid:
                raise KeyError(f"Estados iniciais desconhecidos: {sorted(invalid)}.")
            base_init.update(initial_state)

        self._initial_state = base_init
        self.state = np.array(list(base_init.values()), dtype=np.float64)
        self.dy = np.zeros_like(self.state)
        self.var = np.zeros(self.num_vars, dtype=np.float64)

    def reset(self) -> None:
        """Restaurar o estado para as condições iniciais."""
        self.state[:] = list(self._initial_state.values())
        self.dy.fill(0.0)
        self.var.fill(0.0)

    @property
    @abstractmethod
    def HR(self) -> float: ...

    @staticmethod
    @abstractmethod
    def default_parameters() -> dict[str, Any]: ...

    @staticmethod
    @abstractmethod
    def default_initial_conditions() -> dict[str, float]: ...

    @staticmethod
    @abstractmethod
    def var_names() -> list[str]: ...

    @abstractmethod
    def rhs(self, t: float, y: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]: ...

    @property
    def states_names(self) -> list[str]:
        return list(self._initial_state.keys())

    @property
    def num_states(self) -> int:
        return len(self.state)

    @property
    def num_vars(self) -> int:
        return len(type(self).var_names())

    @property
    def history(self) -> dict[str, npt.NDArray[np.float64]]:
        out: dict[str, npt.NDArray[np.float64]] = {
            name: self.results_state[i] for i, name in enumerate(self.states_names)
        }
        for i, name in enumerate(type(self).var_names()):
            out[name] = self.results_var[i]
        out["time"] = self.times_eval
        return out

    def solve(
        self,
        num_beats: int | None = None,
        dt: float = 1e-4,
        dt_eval: float | None = None,
        method: Literal["rk4", "euler"] = "rk4",
        use_numba: bool = True,
        reset_state: bool = False,
        **kwargs: Any,
    ) -> dict[str, npt.NDArray[np.float64]]:
        if not num_beats or num_beats <= 0:
            raise ValueError("num_beats precisa ser um inteiro positivo.")
        if dt <= 0.0:
            raise ValueError("dt precisa ser estritamente positivo.")
        if method not in ("rk4", "euler"):
            raise ValueError(f"Método inválido: {method!r}. Use 'rk4' ou 'euler'.")

        if dt_eval is None or dt_eval < dt:
            if dt_eval is not None and dt_eval < dt:
                logger.warning("dt_eval (%g) < dt (%g); ajustando dt_eval = dt.", dt_eval, dt)
            dt_eval = dt

        if reset_state:
            self.reset()

        every_n = max(1, int(round(dt_eval / dt)))
        total_steps = int(round((1.0 / self.HR) / dt)) * num_beats
        total_samples = (total_steps // every_n) + 1

        self.times_eval = np.empty(total_samples, dtype=np.float64)
        self._buf_state = np.empty((total_samples, self.num_states), dtype=np.float64)
        self._buf_var = np.empty((total_samples, self.num_vars), dtype=np.float64)

        self.rhs(0.0, self.state)
        self.times_eval[0] = 0.0
        self._buf_state[0] = self.state
        self._buf_var[0] = self.var

        t0 = time.perf_counter()
        solve_nb = getattr(self, "_solve_numba", None)

        if use_numba and HAS_NUMBA and solve_nb is not None:
            backend = "Numba"
            self._index = solve_nb(
                total_steps=total_steps,
                dt=dt,
                output_every_n_steps=every_n,
                method=method,
                times_eval=self.times_eval,
                buf_state=self._buf_state,
                buf_var=self._buf_var,
            )
        else:
            if use_numba and not HAS_NUMBA:
                logger.warning("Numba indisponível; usando fallback em Python.")
            backend = "Python"
            self._solve_python(total_steps, dt, every_n, method)

        self.results_state = np.ascontiguousarray(self._buf_state.T)
        self.results_var = np.ascontiguousarray(self._buf_var.T)
        logger.info("Modelo resolvido (%s | %s) em %.4f s", method.upper(), backend, time.perf_counter() - t0)
        return self.history

    def _solve_python(
        self, total_steps: int, dt: float, every_n: int, method: Literal["rk4", "euler"]
    ) -> None:
        """Fallback em Python puro reutilizando self.rhs."""
        half_dt, dt_6 = 0.5 * dt, dt / 6.0
        idx = 1

        for step in range(total_steps):
            t = step * dt
            y = self.state
            k1 = self.rhs(t, y).copy()

            if method == "rk4":
                k2 = self.rhs(t + half_dt, y + half_dt * k1).copy()
                k3 = self.rhs(t + half_dt, y + half_dt * k2).copy()
                k4 = self.rhs(t + dt, y + dt * k3).copy()
                y += dt_6 * (k1 + 2.0 * k2 + 2.0 * k3 + k4)
            else:
                y += dt * k1

            next_step = step + 1
            if next_step % every_n == 0:
                t_next = next_step * dt
                self.rhs(t_next, y)
                self.times_eval[idx] = t_next
                self._buf_state[idx] = y
                self._buf_var[idx] = self.var
                idx += 1

        self._index = idx