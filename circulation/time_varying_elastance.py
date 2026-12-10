from collections.abc import Callable
import logging
import math

from numba import njit
import numpy as np
import numpy.typing as npt

logger = logging.getLogger(__name__)


# Valida os parâmetros fisiológicos e pré-calcula constantes do modelo de Blanco para o Numba.
def pack_blanco_params(
    EA: float = 1.0,
    EB: float = 0.1,
    tC: float = 0.0,
    TC: float = 0.4,
    TR: float = 0.2,
    RR: float = 1.0,
    wrap_around: bool = False,
) -> npt.NDArray[np.float64]:
    if TC <= 0.0 or TR <= 0.0 or RR <= 0.0:
        raise ValueError(
            f"TC, TR e RR devem ser positivos (recebido: {TC}, {TR}, {RR})."
        )

    fim_ativo = TC + TR
    if wrap_around:
        if fim_ativo > RR:
            raise ValueError(
                f"TC + TR ({fim_ativo:.4f} s) excede o período RR ({RR:.4f} s)."
            )
    elif tC >= RR:
        logger.warning(
            "tC (%.4f s) >= RR (%.4f s): câmara permanecerá passiva (EB = %.4f).",
            tC,
            RR,
            EB,
        )
    elif tC + fim_ativo > RR:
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


# Calcula a elastância instantânea E(t) de uma câmara cardíaca via duplo cosseno de Blanco.
@njit(cache=True)
def eval_blanco_packed(t: float, RR: float, p: npt.NDArray[np.float64]) -> float:
    t_rel = ((t - p[2]) % RR) if p[7] > 0.5 else ((t % RR) - p[2])
    if t_rel < 0.0 or t_rel >= p[4]:
        return p[1]
    if t_rel < p[3]:
        return p[0] * (1.0 - math.cos(p[5] * t_rel)) + p[1]
    return p[0] * (1.0 + math.cos(p[6] * (t_rel - p[3]))) + p[1]


# Cria uma função escalar E(t) autónoma para avaliação fora dos kernels Numba.
def blanco_ventricle(
    EA: float = 1.0,
    EB: float = 0.1,
    tC: float = 0.0,
    TC: float = 0.4,
    TR: float = 0.2,
    RR: float = 1.0,
    wrap_around: bool = False,
) -> Callable[[float], float]:
    packed = pack_blanco_params(EA, EB, tC, TC, TR, RR, wrap_around)
    return lambda t: float(eval_blanco_packed(t, RR, packed))