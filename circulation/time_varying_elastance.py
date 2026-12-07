from __future__ import annotations

import logging
import math
from typing import Any, Callable

import numpy as np
import numpy.typing as npt

try:
    from numba import njit

    HAS_NUMBA = True
except ImportError:  # pragma: no cover
    HAS_NUMBA = False

    def njit(*args: Any, **kwargs: Any) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        return lambda func: func


logger = logging.getLogger(__name__)


def pack_blanco_params(
    EA: float = 1.0,
    EB: float = 0.1,
    tC: float = 0.0,
    TC: float = 0.4,
    TR: float = 0.2,
    RR: float = 1.0,
    wrap_around: bool = False,
) -> npt.NDArray[np.float64]:
    """Validar e empacotar constantes de Blanco: [half_EA, EB, tC, TC, TC+TR, pi/TC, pi/TR, wrap]."""
    if TC <= 0.0 or TR <= 0.0 or RR <= 0.0:
        raise ValueError(f"TC, TR e RR devem ser positivos (recebido: {TC}, {TR}, {RR}).")

    fim_ativo = TC + TR
    if wrap_around and fim_ativo > RR:
        raise ValueError(f"TC + TR ({fim_ativo:.4f} s) excede o período RR ({RR:.4f} s).")
    if not wrap_around and tC >= RR:
        logger.warning("tC (%.4f s) >= RR (%.4f s): câmara permanecerá passiva (EB = %.4f).", tC, RR, EB)
    elif not wrap_around and tC + fim_ativo > RR:
        logger.warning("tC + TC + TR (%.4f s) > RR (%.4f s): elastância será truncada.", tC + fim_ativo, RR)

    return np.array(
        [0.5 * EA, EB, tC, TC, fim_ativo, math.pi / TC, math.pi / TR, 1.0 if wrap_around else 0.0],
        dtype=np.float64,
    )


@njit(cache=True)
def eval_blanco_packed(t: float, RR: float, p: npt.NDArray[np.float64]) -> float:
    """Avaliar a elastância E(t) em código nativo a partir do vetor empacotado."""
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
    """Wrapper escalar mantido apenas para retrocompatibilidade."""
    packed = pack_blanco_params(EA=EA, EB=EB, tC=tC, TC=TC, TR=TR, RR=RR, wrap_around=wrap_around)
    return lambda t: float(eval_blanco_packed(t, RR, packed))