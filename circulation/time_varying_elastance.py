from __future__ import annotations

import logging
import math
from typing import Any, Callable

import numpy as np
import numpy.typing as npt

logger = logging.getLogger(__name__)


# ==============================================================================
# 1. CONFIGURAÇÃO DE BACKEND E FALLBACK DO NUMBA
# ==============================================================================

try:
    from numba import njit

    HAS_NUMBA = True
except ImportError:  # pragma: no cover
    HAS_NUMBA = False

    def njit(
        *args: Any, **kwargs: Any
    ) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        """Decorador substituto transparente quando o Numba não está instalado.

        Definição:
            Aceita os mesmos argumentos de `@numba.njit` (ex.: `cache=True`) e
            retorna a própria função Python original sem compilação JIT.

        Utilidade:
            Garante que todo o código científico continue executando em Python puro
            em ambientes sem Numba, eliminando a necessidade de duplicar equações.
        """
        return lambda func: func


# ==============================================================================
# 2. PRÉ-PROCESSAMENTO E EMPACOTAMENTO DE PARÂMETROS
# ==============================================================================


def pack_blanco_params(
    EA: float = 1.0,
    EB: float = 0.1,
    tC: float = 0.0,
    TC: float = 0.4,
    TR: float = 0.2,
    RR: float = 1.0,
    wrap_around: bool = False,
) -> npt.NDArray[np.float64]:
    """Validar parâmetros fisiológicos e pré-calcular constantes do modelo de Blanco.

    Definição:
        Verifica a positividade dos tempos característicos e constrói um vetor
        `float64` de 8 posições com constantes pré-calculadas:
        `[0] 0.5 * EA`, `[1] EB`, `[2] tC`, `[3] TC`, `[4] TC + TR`,
        `[5] pi / TC`, `[6] pi / TR`, `[7] flag wrap_around (1.0 ou 0.0)`.

    Utilidade:
        Evita divisões por `TC`/`TR`, multiplicações e validações repetitivas
        dentro do laço de integração temporal, entregando um array contíguo
        pronto para consumo direto pelos kernels `@njit`.
    """
    if TC <= 0.0 or TR <= 0.0 or RR <= 0.0:
        raise ValueError(
            f"TC, TR e RR devem ser positivos (recebido: {TC}, {TR}, {RR})."
        )

    fim_ativo = TC + TR
    if wrap_around and fim_ativo > RR:
        raise ValueError(
            f"TC + TR ({fim_ativo:.4f} s) excede o período RR ({RR:.4f} s)."
        )
    if not wrap_around and tC >= RR:
        logger.warning(
            "tC (%.4f s) >= RR (%.4f s): câmara permanecerá passiva (EB = %.4f).",
            tC,
            RR,
            EB,
        )
    elif not wrap_around and tC + fim_ativo > RR:
        logger.warning(
            "tC + TC + TR (%.4f s) > RR (%.4f s): elastância será truncada.",
            tC + fim_ativo,
            RR,
        )

    return np.array(
        [
            0.5 * EA,
            EB,
            tC,
            TC,
            fim_ativo,
            math.pi / TC,
            math.pi / TR,
            1.0 if wrap_around else 0.0,
        ],
        dtype=np.float64,
    )


# ==============================================================================
# 3. AVALIAÇÃO DA ELASTÂNCIA VARIANTE NO TEMPO E(t)
# ==============================================================================


@njit(cache=True)
def eval_blanco_packed(t: float, RR: float, p: npt.NDArray[np.float64]) -> float:
    """Calcular a elastância instantânea E(t) de uma câmara cardíaca em código nativo.

    Definição:
        Implementa a função de ativação de duplo cosseno de Blanco et al. no tempo
        relativo `t_rel` dentro do ciclo cardíaco de período `RR`:
        - Contração (`0 <= t_rel < TC`): `0.5 * EA * (1 - cos(pi * t_rel / TC)) + EB`
        - Relaxamento (`TC <= t_rel < TC + TR`): `0.5 * EA * (1 + cos(pi * (t_rel - TC) / TR)) + EB`
        - Diástole passiva (demais instantes): `EB`

    Utilidade:
        Fornece o núcleo matemático de alta velocidade chamado a cada passo das
        EDOs para converter volume instantâneo em pressão: `p(t) = E(t) * (V - V0)`.
    """
    t_rel = ((t - p[2]) % RR) if p[7] > 0.5 else ((t % RR) - p[2])
    if t_rel < 0.0 or t_rel >= p[4]:
        return p[1]
    if t_rel < p[3]:
        return p[0] * (1.0 - math.cos(p[5] * t_rel)) + p[1]
    return p[0] * (1.0 + math.cos(p[6] * (t_rel - p[3]))) + p[1]


def blanco_ventricle(
    EA: float = 1.0,
    EB: float = 0.1,
    tC: float = 0.0,
    TC: float = 0.4,
    TR: float = 0.2,
    RR: float = 1.0,
    wrap_around: bool = False,
) -> Callable[[float], float]:
    """Criar uma função escalar `E(t)` autônoma para uso fora dos kernels vetorizados.

    Definição:
        Empacota os parâmetros via `pack_blanco_params` e retorna uma closure
        Python que avalia `eval_blanco_packed(t, RR, packed)` para um tempo `t`.

    Utilidade:
        Mantém retrocompatibilidade com chamadas orientadas a objetos e facilita
        testes unitários ou plotagens isoladas da curva de elastância de uma câmara.
    """
    packed = pack_blanco_params(
        EA=EA, EB=EB, tC=tC, TC=TC, TR=TR, RR=RR, wrap_around=wrap_around
    )
    return lambda t: float(eval_blanco_packed(t, RR, packed))
