from __future__ import annotations

import logging
import time
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Callable

import numpy as np
import numpy.typing as npt

from . import time_varying_elastance

logger = logging.getLogger(__name__)


# ==============================================================================
# FUNÇÕES AUXILIARES DO MÓDULO
# ==============================================================================


def smooth_heavyside(x: float) -> float:
    """
    Propósito: Calcular uma aproximação suave e diferenciável da função degrau
    de Heaviside (transição contínua de 0 para 1 em torno de x = 0), usada na
    abertura e no fechamento suave das válvulas cardíacas.
    """
    return np.arctan(np.pi / 2 * x * 200) / np.pi + 0.5


def deep_update(d: dict, u: dict) -> dict:
    """
    Propósito: Mesclar recursivamente um dicionário de configurações (`u`)
    sobre um dicionário base (`d`), preservando subchaves não sobrescritas.
    """
    for k, v in u.items():
        if isinstance(v, dict):
            d[k] = deep_update(d.get(k, {}), v)
        else:
            d[k] = v
    return d


# ==============================================================================
# CLASSE BASE ABSTRATA DO MODELO CARDIOVASCULAR
# ==============================================================================


class CirculationModel(ABC):
    """Classe base abstrata para modelos 0D de circulação cardiovascular."""

    # --------------------------------------------------------------------------
    # 1. INICIALIZAÇÃO E ALOCAÇÃO DE MEMÓRIA
    # --------------------------------------------------------------------------

    def __init__(
        self,
        parameters: dict[str, Any] | None = None,
        outdir: Path = Path("results"),
        verbose: bool = False,
        initial_state: dict[str, float] | None = None,
        **kwargs,
    ):
        """
        Propósito: Inicializar o modelo mesclando parâmetros e condições iniciais
        padrão com eventuais customizações do usuário, além de alocar os vetores
        de estado e derivadas usados na integração.
        """
        self.parameters = type(self).default_parameters()
        if parameters is not None:
            self.parameters = deep_update(self.parameters, parameters)

        self._initial_state = type(self).default_initial_conditions()
        if initial_state is not None:
            self._initial_state.update(initial_state)

        self.state = np.array(list(self._initial_state.values()), dtype=np.float64)
        self.state_old = np.copy(self.state)
        self.dy = np.zeros_like(self.state)
        self.outdir = outdir

    def _initialize(self) -> None:
        """
        Propósito: Alocar os vetores de trabalho das variáveis auxiliares
        (`var` e `var_old`) após a subclasse concluir sua configuração.
        """
        self.var = np.zeros(self.num_vars, dtype=np.float64)
        self.var_old = np.copy(self.var)

    # --------------------------------------------------------------------------
    # 2. CONTRATO ABSTRATO (MÉTODOS OBRIGATÓRIOS NAS SUBCLASSES)
    # --------------------------------------------------------------------------

    @property
    @abstractmethod
    def HR(self) -> float:
        """
        Propósito: Retornar a frequência cardíaca (Heart Rate, em Hz) do modelo.
        """
        ...

    @staticmethod
    @abstractmethod
    def default_parameters() -> dict[str, Any]:
        """
        Propósito: Fornecer o dicionário de parâmetros fisiológicos e estruturais
        padrão da subclasse.
        """
        ...

    @staticmethod
    @abstractmethod
    def default_initial_conditions() -> dict[str, float]:
        """
        Propósito: Fornecer os valores iniciais padrão das variáveis de estado
        em t = 0.
        """
        ...

    @staticmethod
    @abstractmethod
    def var_names() -> list[str]:
        """
        Propósito: Declarar os nomes das variáveis auxiliares calculadas e
        registradas durante a integração.
        """
        return []

    @abstractmethod
    def rhs(self, t: float, y: npt.NDArray) -> npt.NDArray:
        """
        Propósito: Avaliar o lado direito do sistema de EDOs (dy/dt = f(t, y))
        para o instante `t` e estado `y`.
        """
        ...

    # --------------------------------------------------------------------------
    # 3. PROPRIEDADES E METADADOS DO MODELO
    # --------------------------------------------------------------------------

    @property
    def states_names(self) -> list[str]:
        """
        Propósito: Retornar a lista ordenada com os nomes das variáveis de estado.
        """
        return list(self._initial_state.keys())

    @property
    def num_states(self) -> int:
        """
        Propósito: Retornar a quantidade total de variáveis de estado (dimensão de `y`).
        """
        return len(self.state)

    @property
    def num_vars(self) -> int:
        """
        Propósito: Retornar a quantidade total de variáveis auxiliares registradas.
        """
        return len(type(self).var_names())

    @property
    def history(self) -> dict[str, np.ndarray]:
        """
        Propósito: Consolidar e retornar um dicionário mapeando cada nome de
        estado, variável auxiliar e o vetor `"time"` para suas séries temporais.
        """
        history = {
            name: self.results_state[i, :]
            for i, name in enumerate(self.states_names)
        }
        for i, name in enumerate(type(self).var_names()):
            history[name] = self.results_var[i, :]
        history["time"] = self.times_eval
        return history

    # --------------------------------------------------------------------------
    # 4. COMPONENTES FISIOLÓGICOS E GRADE TEMPORAL
    # --------------------------------------------------------------------------

    def time_varying_elastance(self, EA, EB, tC, TC, TR, **kwargs):
        """
        Propósito: Construir a função de elastância variante no tempo E(t) de
        uma câmara cardíaca segundo o modelo de Blanco, ajustada ao período RR.
        """
        return time_varying_elastance.blanco_ventricle(
            EA=EA, EB=EB, tC=tC, TC=TC, TR=TR, RR=1 / self.HR
        )

    def _R(self, Rmin: float, Rmax: float) -> Callable[[float, float], float]:
        """
        Propósito: Gerar uma função de resistência valvular dinâmica que varia
        suavemente entre `Rmin` (válvula aberta) e `Rmax` (válvula fechada)
        conforme o gradiente de pressão.
        """
        log_Rmin = np.log10(Rmin)
        delta_log_R = np.log10(Rmax) - log_Rmin
        return lambda w, v: 10.0 ** (log_Rmin + delta_log_R * smooth_heavyside(v - w))

    def flux_through_valve(
        self, p1: float, p2: float, R: Callable[[float, float], float]
    ) -> float:
        """
        Propósito: Calcular o fluxo sanguíneo através de uma válvula pela lei
        de Ohm hidráulica: Q = (p1 - p2) / R(p1, p2).
        """
        return (p1 - p2) / R(p1, p2)

    def times_n_beats(self, dt: float, n: int = 1) -> np.ndarray:
        """
        Propósito: Gerar o vetor de instantes de tempo com passo `dt` cobrindo
        `n` ciclos cardíacos completos (duração total n / HR).
        """
        return np.arange(0, n / self.HR, dt)

    # --------------------------------------------------------------------------
    # 5. INTEGRAÇÃO NUMÉRICA E ARMAZENAMENTO DE RESULTADOS
    # --------------------------------------------------------------------------

    def initialize_results(self) -> None:
        """
        Propósito: Pré-alocar as matrizes de histórico (`results_state` e
        `results_var`) e registrar a condição inicial em t = 0.
        """
        n_pontos = len(self.times_eval)
        self.results_state = np.zeros((self.num_states, n_pontos))
        self.results_state[:, 0] = self.state

        # Avalia o sistema em t = 0 para preencher o valor inicial de self.var
        self.rhs(0.0, self.state)

        self.results_var = np.zeros((self.num_vars, n_pontos))
        self.results_var[:, 0] = self.var
        self._index = 1

    def store(self) -> None:
        """
        Propósito: Gravar o vetor de estado e as variáveis auxiliares da iteração
        atual na próxima coluna das matrizes de resultado.
        """
        try:
            self.results_state[:, self._index] = self.state[:]
            self.results_var[:, self._index] = self.var[:]
        except IndexError:
            pass
        finally:
            self._index += 1

    def solve(
        self,
        num_beats: int | None = None,
        dt: float = 1e-4,
        dt_eval: float | None = None,
        **kwargs,
    ) -> dict[str, np.ndarray]:
        """
        Propósito: Integrar o sistema de EDOs pelo método de Euler explícito ao
        longo de `num_beats` batimentos, amostrando a cada `dt_eval` e retornando
        o histórico completo da simulação.
        """
        if num_beats is None:
            raise ValueError("num_beats precisa ser especificado.")

        if dt_eval is None:
            dt_eval = dt
        output_every_n_steps = max(1, int(np.round(dt_eval / dt)))

        times_one_beat = self.times_n_beats(dt, n=1)
        duracao_total = (times_one_beat[-1] + dt) * num_beats
        amostras_por_batimento = len(range(0, len(times_one_beat), output_every_n_steps))
        total_amostras = amostras_por_batimento * num_beats + 1

        self.times_eval = np.linspace(0, duracao_total, total_amostras)
        self.initialize_results()

        time_start = time.time()

        for _ in range(num_beats):
            for i, t in enumerate(times_one_beat):
                self.state_old[:] = self.state

                dy = self.rhs(t, self.state)
                self.state += dt * dy

                if i % output_every_n_steps == 0:
                    self.store()

        duration = time.time() - time_start
        logger.info(f"Modelo resolvido em {duration:.2f} s")

        return self.history