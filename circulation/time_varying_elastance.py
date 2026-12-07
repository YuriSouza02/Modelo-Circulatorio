import math
from typing import Callable

# ==============================================================================
# MODELO DE ELASTÂNCIA VARIANTE NO TEMPO (BLANCO)
# ==============================================================================


def blanco_ventricle(
    EA: float = 1.0,
    EB: float = 0.1,
    tC: float = 0.0,
    TC: float = 0.4,
    TR: float = 0.2,
    RR: float = 1.0,
) -> Callable[[float], float]:
    """
    Propósito: Criar e retornar uma função (closure) que calcula a elastância
    cardíaca variante no tempo E(t) segundo o modelo de Blanco, pré-calculando
    as constantes de fase para otimizar a avaliação durante a integração numérica.

    Parâmetros:
        EA: Amplitude da elastância ativa (sístole).
        EB: Elastância basal/passiva (diástole).
        tC: Instante de início da contração dentro do ciclo cardíaco (s).
        TC: Duração da fase de contração (s).
        TR: Duração da fase de relaxamento (s).
        RR: Duração total de um ciclo cardíaco, equivalente a 1 / HR (s).
    """
    # Pré-cálculo das fronteiras temporais e frequências angulares do ciclo
    inicio_relaxamento = tC + TC
    fim_relaxamento = inicio_relaxamento + TR
    pi_TC = math.pi / TC
    pi_TR = math.pi / TR

    def elastance(t: float) -> float:
        """
        Propósito: Calcular o valor escalar da elastância E(t) no instante `t`,
        mapeando o tempo para o ciclo cardíaco atual e aplicando a curva
        cossenoidal correspondente à fase (contração, relaxamento ou repouso).
        """
        # Posição relativa do tempo dentro do batimento atual [0, RR)
        t_mod = t % RR

        # 1. Fase de contração (ativação sistólica: 0 -> 1)
        if tC <= t_mod < inicio_relaxamento:
            e = 0.5 * (1.0 - math.cos(pi_TC * (t_mod - tC)))

        # 2. Fase de relaxamento (desativação: 1 -> 0)
        elif inicio_relaxamento <= t_mod < fim_relaxamento:
            e = 0.5 * (1.0 + math.cos(pi_TR * (t_mod - inicio_relaxamento)))

        # 3. Fase de diástole / repouso passivo
        else:
            e = 0.0

        # Garante limitação numérica da função de ativação no intervalo [0, 1]
        if e > 1.0:
            e = 1.0
        elif e < 0.0:
            e = 0.0

        return EA * e + EB

    return elastance