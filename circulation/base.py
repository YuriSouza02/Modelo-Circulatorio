from __future__ import annotations

import copy
import math
from abc import ABC, abstractmethod
from collections.abc import Callable
from typing import Any, Literal

import numpy as np
import numpy.typing as npt

from .time_varying_elastance import njit

_HALF_PI = 0.5 * math.pi
_INV_PI = 1.0 / math.pi


# Pré-calcula constantes logarítmicas e de inclinação da válvula cardíaca para uso no Numba.
def pack_valve_params(
    Rmin: float, Rmax: float, slope: float = 200.0
) -> npt.NDArray[np.float64]:
    ln_rmin = math.log(Rmin)
    return np.array(
        [ln_rmin, math.log(Rmax) - ln_rmin, -_HALF_PI * slope],
        dtype=np.float64,
    )


# Calcula o fluxo sanguíneo instantâneo Q = (p1 - p2) / R usando transição suave via atan.
@njit(cache=True)
def valve_flux_nb(
    p1: float, p2: float, ln_rmin: float, delta_ln_r: float, neg_k: float
) -> float:
    dp = p1 - p2
    h = math.atan(neg_k * dp) * _INV_PI + 0.5
    return dp * math.exp(-(ln_rmin + delta_ln_r * h))


# Gera um integrador RK4/Euler compilado com Numba a partir de uma função rhs_nb.
def build_numba_solver(rhs_nb: Callable[..., None]) -> Callable[..., None]:
    # Executa o laço de integração temporal (RK4 ou Euler) compilado em código nativo.
    @njit
    def _integrate(
        state: npt.NDArray[np.float64],
        dy: npt.NDArray[np.float64],
        var: npt.NDArray[np.float64],
        total_steps: int,
        dt: float,
        every_n: int,
        is_rk4: bool,
        times_eval: npt.NDArray[np.float64],
        buf_state: npt.NDArray[np.float64],
        buf_var: npt.NDArray[np.float64],
        params: tuple[Any, ...],
    ) -> None:
        n = len(state)
        k1 = np.empty(n, dtype=np.float64)
        k2 = np.empty(n, dtype=np.float64)
        k3 = np.empty(n, dtype=np.float64)
        k4 = np.empty(n, dtype=np.float64)
        y_tmp = np.empty(n, dtype=np.float64)

        half_dt = 0.5 * dt
        dt_6 = dt / 6.0
        idx = 1

        for step in range(1, total_steps + 1):
            t = (step - 1) * dt
            rhs_nb(t, state, k1, var, *params)

            if is_rk4:
                for i in range(n):
                    y_tmp[i] = state[i] + half_dt * k1[i]
                rhs_nb(t + half_dt, y_tmp, k2, var, *params)

                for i in range(n):
                    y_tmp[i] = state[i] + half_dt * k2[i]
                rhs_nb(t + half_dt, y_tmp, k3, var, *params)

                for i in range(n):
                    y_tmp[i] = state[i] + dt * k3[i]
                rhs_nb(t + dt, y_tmp, k4, var, *params)

                for i in range(n):
                    state[i] += dt_6 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i])
            else:
                for i in range(n):
                    state[i] += dt * k1[i]

            if step % every_n == 0:
                t_next = step * dt
                rhs_nb(t_next, state, dy, var, *params)
                times_eval[idx] = t_next
                buf_state[idx] = state
                buf_var[idx] = var
                idx += 1

    return _integrate


# Mescla recursivamente dicionários de configuração sem alterar o dicionário base original.
def deep_update(base: dict[str, Any], updates: dict[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(base)
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_update(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


# Interface base e motor de integração temporal para modelos hemodinâmicos 0D.
class CirculationModel(ABC):
    _numba_solver: Callable[..., None]

    # Compila automaticamente o integrador Numba ao registrar uma subclasse concreta.
    def __init_subclass__(cls, **kwargs: Any) -> None:
        super().__init_subclass__(**kwargs)
        if not getattr(cls.rhs_nb, "__isabstractmethod__", False):
            cls._numba_solver = staticmethod(build_numba_solver(cls.rhs_nb))

    # Inicializa parâmetros fisiológicos, condições iniciais e arrays de trabalho (state, dy, var).
    def __init__(
        self,
        parameters: dict[str, Any] | None = None,
        initial_state: dict[str, float] | None = None,
    ) -> None:
        cls = type(self)
        self.parameters = deep_update(cls.default_parameters(), parameters or {})

        base_init = cls.default_initial_conditions()
        if initial_state:
            invalid = set(initial_state) - set(base_init)
            if invalid:
                raise KeyError(f"Estados iniciais desconhecidos: {sorted(invalid)}.")
            base_init.update(initial_state)

        self._initial_state = base_init
        self.state = np.array(list(base_init.values()), dtype=np.float64)
        self.dy = np.zeros_like(self.state)
        self.var = np.zeros(self.num_vars, dtype=np.float64)

    # Restaura os vetores de estado, derivadas e variáveis auxiliares para t = 0.
    def reset(self) -> None:
        self.state[:] = list(self._initial_state.values())
        self.dy.fill(0.0)
        self.var.fill(0.0)

    # Retorna a frequência cardíaca em Hertz (batimentos por segundo).
    @property
    @abstractmethod
    def HR(self) -> float: ...

    # Retorna o dicionário hierárquico com os parâmetros fisiológicos padrão do modelo.
    @staticmethod
    @abstractmethod
    def default_parameters() -> dict[str, Any]: ...

    # Retorna o dicionário ordenado {nome_estado: valor_inicial} em t = 0.
    @staticmethod
    @abstractmethod
    def default_initial_conditions() -> dict[str, float]: ...

    # Retorna os nomes das variáveis algébricas auxiliares armazenadas em self.var.
    @staticmethod
    @abstractmethod
    def var_names() -> list[str]: ...

    # Avalia as derivadas do sistema e atualiza var em código compatível com Numba.
    @staticmethod
    @abstractmethod
    def rhs_nb(
        t: float,
        y: npt.NDArray[np.float64],
        dy: npt.NDArray[np.float64],
        var: npt.NDArray[np.float64],
        *params: Any,
    ) -> None: ...

    # Retorna a tupla de parâmetros numéricos repassados ao kernel rhs_nb.
    def _numba_params(self) -> tuple[Any, ...]:
        return ()

    # Avalia o sistema de EDOs dy/dt = f(t, y) no instante t delegando para rhs_nb.
    def rhs(self, t: float, y: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        type(self).rhs_nb(t, y, self.dy, self.var, *self._numba_params())
        return self.dy

    # Retorna a lista ordenada com os nomes das variáveis de estado.
    @property
    def states_names(self) -> list[str]:
        return list(self._initial_state)

    # Retorna o número de variáveis de estado (dimensão do sistema de EDOs).
    @property
    def num_states(self) -> int:
        return len(self.state)

    # Retorna a quantidade de variáveis auxiliares monitoradas além dos estados.
    @property
    def num_vars(self) -> int:
        return len(type(self).var_names())

    # Consolida estados, variáveis auxiliares e vetor de tempo em um único dicionário.
    @property
    def history(self) -> dict[str, npt.NDArray[np.float64]]:
        return {
            **dict(zip(self.states_names, self.results_state)),
            **dict(zip(type(self).var_names(), self.results_var)),
            "time": self.times_eval,
        }

    # Executa a simulação por num_beats ciclos cardíacos usando o solver compilado.
    def solve(
        self,
        num_beats: int,
        dt: float = 1e-4,
        dt_eval: float | None = None,
        method: Literal["rk4", "euler"] = "rk4",
        reset_state: bool = False,
    ) -> dict[str, npt.NDArray[np.float64]]:
        if num_beats <= 0:
            raise ValueError("num_beats precisa ser um inteiro positivo.")
        if dt <= 0.0:
            raise ValueError("dt precisa ser estritamente positivo.")
        if method not in ("rk4", "euler"):
            raise ValueError(f"Método inválido: {method!r}. Use 'rk4' ou 'euler'.")

        if dt_eval is None or dt_eval < dt:
            dt_eval = dt

        if reset_state:
            self.reset()

        every_n = round(dt_eval / dt)
        total_steps = round(1.0 / (self.HR * dt)) * num_beats
        total_samples = (total_steps // every_n) + 1

        self.times_eval = np.empty(total_samples, dtype=np.float64)
        buf_state = np.empty((total_samples, self.num_states), dtype=np.float64)
        buf_var = np.empty((total_samples, self.num_vars), dtype=np.float64)

        self.rhs(0.0, self.state)
        self.times_eval[0] = 0.0
        buf_state[0] = self.state
        buf_var[0] = self.var

        type(self)._numba_solver(
            state=self.state,
            dy=self.dy,
            var=self.var,
            total_steps=total_steps,
            dt=dt,
            every_n=every_n,
            is_rk4=(method == "rk4"),
            times_eval=self.times_eval,
            buf_state=buf_state,
            buf_var=buf_var,
            params=self._numba_params(),
        )

        self.results_state = np.ascontiguousarray(buf_state.T)
        self.results_var = np.ascontiguousarray(buf_var.T)
        return self.history