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


# ==============================================================================
# 1. UTILITÁRIOS DE MÓDULO E KERNELS COMPILADOS
# ==============================================================================


def pack_valve_params(
    Rmin: float, Rmax: float, slope: float = 200.0
) -> npt.NDArray[np.float64]:
    """Pré-calcular e empacotar constantes logarítmicas de uma válvula cardíaca.

    Definição:
        Converte as resistências mínima (aberta) e máxima (fechada) e a inclinação
        da transição suave no vetor `[ln(Rmin), ln(Rmax / Rmin), -pi/2 * slope]`.

    Utilidade:
        Evita chamadas repetidas a `math.log` e multiplicações constantes dentro
        do laço de integração temporal, entregando dados contíguos para o Numba.
    """
    ln_rmin = math.log(Rmin)
    return np.array(
        [ln_rmin, math.log(Rmax) - ln_rmin, -_HALF_PI * slope],
        dtype=np.float64,
    )


@njit(cache=True)
def valve_flux_nb(
    p1: float, p2: float, ln_rmin: float, delta_ln_r: float, neg_k: float
) -> float:
    """Calcular o fluxo sanguíneo instantâneo através de uma válvula unidirecional.

    Definição:
        Avalia Q = (p1 - p2) / R(p1, p2) usando uma função degrau suave baseada
        em `atan` para interpolar exponencialmente entre Rmin (p1 > p2) e Rmax (p1 < p2).

    Utilidade:
        Substitui válvulas ideais descontínuas por uma curva diferenciável em
        código nativo compilado, prevenindo instabilidades numéricas no RK4/Euler.
    """
    dp = p1 - p2
    h = math.atan(neg_k * dp) * _INV_PI + 0.5
    return dp * math.exp(-(ln_rmin + delta_ln_r * h))


def deep_update(base: dict[str, Any], updates: dict[str, Any]) -> dict[str, Any]:
    """Mesclar dicionários aninhados de configuração sem mutar o dicionário base.

    Definição:
        Percorre recursivamente `updates` e sobrescreve apenas as chaves
        correspondentes em uma cópia profunda de `base`.

    Utilidade:
        Permite sobrescrever um único parâmetro fisiológico (ex.: `chambers.LV.EA`)
        ao instanciar um modelo sem apagar os demais valores padrão do sub-dicionário.
    """
    result = copy.deepcopy(base)
    for key, value in updates.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_update(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


# ==============================================================================
# 2. CLASSE BASE ABSTRATA PARA MODELOS CARDIOVASCULARES 0D
# ==============================================================================


class CirculationModel(ABC):
    """Interface base e motor de integração para modelos hemodinâmicos 0D.

    Definição:
        Gerencia parâmetros, vetor de estados (`y`), derivadas (`dy`), variáveis
        auxiliares (`var`) e o armazenamento da série temporal da simulação.

    Utilidade:
        Centraliza toda a infraestrutura numérica (validação, alocação de buffers,
        despacho Numba/Python e exportação de histórico) para que subclasses
        precisem implementar apenas as equações diferenciais do sistema.
    """

    # --------------------------------------------------------------------------
    # 2.1 Ciclo de Vida e Gerenciamento de Estado
    # --------------------------------------------------------------------------

    def __init__(
        self,
        parameters: dict[str, Any] | None = None,
        outdir: str | Path = Path("results"),
        verbose: bool = False,
        initial_state: dict[str, float] | None = None,
        **kwargs: Any,
    ) -> None:
        """Inicializar parâmetros fisiológicos, condições iniciais e vetores de trabalho.

        Definição:
            Carrega `default_parameters()` e `default_initial_conditions()`, aplica
            eventuais customizações e pré-aloca os arrays `state`, `dy` e `var`.

        Utilidade:
            Garante que qualquer subclasse inicie com dimensões consistentes e
            valida imediatamente se chaves passadas em `initial_state` existem.
        """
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
        """Restaurar o modelo para a condição inicial original (`t = 0`).

        Definição:
            Copia `_initial_state` de volta para `self.state` e zera `dy` e `var`.

        Utilidade:
            Permite reexecutar simulações sequenciais na mesma instância do modelo
            (ex.: varreduras de parâmetros) sem precisar realocar memória.
        """
        self.state[:] = list(self._initial_state.values())
        self.dy.fill(0.0)
        self.var.fill(0.0)

    # --------------------------------------------------------------------------
    # 2.2 Contrato Abstrato (Implementação Obrigatória nas Subclasses)
    # --------------------------------------------------------------------------

    @property
    @abstractmethod
    def HR(self) -> float:
        """Frequência cardíaca em Hertz (batimentos por segundo; período RR = 1 / HR)."""

    @staticmethod
    @abstractmethod
    def default_parameters() -> dict[str, Any]:
        """Fornecer o dicionário hierárquico com todos os parâmetros padrão do modelo."""

    @staticmethod
    @abstractmethod
    def default_initial_conditions() -> dict[str, float]:
        """Fornecer o mapeamento ordenado `{nome_estado: valor_inicial}` em `t = 0`."""

    @staticmethod
    @abstractmethod
    def var_names() -> list[str]:
        """Listar os nomes das variáveis algébricas auxiliares registradas em `self.var`."""

    @abstractmethod
    def rhs(self, t: float, y: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Avaliar o sistema de EDOs dy/dt = f(t, y) no instante `t`.

        Definição:
            Recebe o tempo `t` e o vetor de estado `y`, atualiza in-place `self.dy`
            e `self.var`, e retorna `self.dy`.

        Utilidade:
            Define a física do sistema cardiovascular para o integrador fallback em Python.
        """

    # --------------------------------------------------------------------------
    # 2.3 Metadados e Formatação dos Resultados
    # --------------------------------------------------------------------------

    @property
    def states_names(self) -> list[str]:
        """Retornar a lista ordenada com os nomes das variáveis de estado."""
        return list(self._initial_state.keys())

    @property
    def num_states(self) -> int:
        """Retornar a dimensão do vetor de estado (número de EDOs acopladas)."""
        return len(self.state)

    @property
    def num_vars(self) -> int:
        """Retornar a quantidade de variáveis auxiliares monitoradas além dos estados."""
        return len(type(self).var_names())

    @property
    def history(self) -> dict[str, npt.NDArray[np.float64]]:
        """Consolidar todos os resultados da última simulação em um único dicionário.

        Definição:
            Mapeia cada nome de estado, cada variável auxiliar e a chave `"time"`
            para suas respectivas séries temporais 1D em NumPy.

        Utilidade:
            Oferece acesso direto por nome (ex.: `history["V_LV"]`, `history["p_LV"]`)
            para plotagem, pós-processamento e cálculo de métricas fisiológicas.
        """
        out: dict[str, npt.NDArray[np.float64]] = {
            name: self.results_state[i] for i, name in enumerate(self.states_names)
        }
        for i, name in enumerate(type(self).var_names()):
            out[name] = self.results_var[i]
        out["time"] = self.times_eval
        return out

    # --------------------------------------------------------------------------
    # 2.4 Motor de Integração Temporal
    # --------------------------------------------------------------------------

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
        """Executar a simulação temporal por `num_beats` ciclos cardíacos.

        Definição:
            Valida os parâmetros numéricos, pré-aloca os buffers de saída conforme
            `dt_eval`, despacha a integração para o kernel Numba (se disponível) ou
            para `_solve_python`, e transpõe os resultados para memória contígua.

        Utilidade:
            Ponto de entrada principal para rodar o modelo; desacopla o passo de
            integração numérica (`dt`) da resolução de armazenamento (`dt_eval`).
        """
        if not num_beats or num_beats <= 0:
            raise ValueError("num_beats precisa ser um inteiro positivo.")
        if dt <= 0.0:
            raise ValueError("dt precisa ser estritamente positivo.")
        if method not in ("rk4", "euler"):
            raise ValueError(f"Método inválido: {method!r}. Use 'rk4' ou 'euler'.")

        if dt_eval is None or dt_eval < dt:
            if dt_eval is not None and dt_eval < dt:
                logger.warning(
                    "dt_eval (%g) < dt (%g); ajustando dt_eval = dt.", dt_eval, dt
                )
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
        logger.info(
            "Modelo resolvido (%s | %s) em %.4f s",
            method.upper(),
            backend,
            time.perf_counter() - t0,
        )
        return self.history

    def _solve_python(
        self,
        total_steps: int,
        dt: float,
        every_n: int,
        method: Literal["rk4", "euler"],
    ) -> None:
        """Executar o laço de integração temporal (RK4 ou Euler) em Python puro.

        Definição:
            Avança `self.state` passo a passo usando `self.rhs` e grava estados e
            variáveis auxiliares nos buffers a cada `every_n` passos.

        Utilidade:
            Garante portabilidade e facilita depuração passo a passo quando o Numba
            está desativado (`use_numba=False`) ou não instalado no ambiente.
        """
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
