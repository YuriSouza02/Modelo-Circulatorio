from __future__ import annotations

import math
import numpy as np
from numba import njit, prange

_INV_PI = 1.0 / math.pi
_HEAVYSIDE_K = 100.0 * math.pi  # (pi / 2) * 200


# ==============================================================================
# 1. FÍSICA ELEMENTAR E PRÉ-CÁLCULO DE CONSTANTES
# ==============================================================================


@njit(cache=True)
def elastancia_blanco(
    t: float, EA: float, EB: float, TC: float, TR: float, tC: float, RR: float
) -> float:
    """Calcular a elastância instantânea E(t) de uma câmara pelo modelo de Blanco.

    Utilidade geral:
        Fornece a curva de contratilidade cardíaca ao longo do ciclo (período RR)
        para converter o volume de cada câmara em pressão: p(t) = E(t) * (V - V0).
    """
    t_mod = t % RR
    inicio_relax = tC + TC
    fim_relax = inicio_relax + TR

    if tC <= t_mod < inicio_relax:
        e = 0.5 * (1.0 - math.cos((math.pi / TC) * (t_mod - tC)))
    elif inicio_relax <= t_mod < fim_relax:
        e = 0.5 * (1.0 + math.cos((math.pi / TR) * (t_mod - inicio_relax)))
    else:
        e = 0.0

    return EA * e + EB


@njit(cache=True)
def fluxo_valvula(p1: float, p2: float, ln_Rmin: float, delta_ln_R: float) -> float:
    """Calcular o fluxo sanguíneo unidirecional suave através de uma válvula.

    Utilidade geral:
        Substitui o chaveamento brusco (abre/fecha) das válvulas cardíacas por uma
        transição diferenciável via `atan` e `exp`, evitando instabilidades no RK4.
    """
    dp = p1 - p2
    h = math.atan(-_HEAVYSIDE_K * dp) * _INV_PI + 0.5
    return dp * math.exp(-(ln_Rmin + delta_ln_R * h))


@njit(cache=True)
def _precalcular_log_valvulas(p: np.ndarray) -> np.ndarray:
    """Pré-calcular `[ln(Rmin), ln(Rmax/Rmin)]` das 4 válvulas (MV, AV, TV, PV).

    Utilidade geral:
        Executa os cálculos de logaritmo uma única vez antes da integração temporal,
        reduzindo o custo computacional dentro de `rhs_numba`.
    """
    v_log = np.empty(8, dtype=np.float64)
    for k in range(4):
        ln_min = math.log(p[24 + 2 * k])
        v_log[2 * k] = ln_min
        v_log[2 * k + 1] = math.log(p[25 + 2 * k]) - ln_min
    return v_log


# ==============================================================================
# 2. SISTEMA DINÂMICO DE EDOs (CIRCUITO CARDIOVASCULAR 0D)
# ==============================================================================


@njit(cache=True)
def rhs_numba(
    t: float, y: np.ndarray, p: np.ndarray, v_log: np.ndarray, RR: float, dy: np.ndarray
) -> None:
    """Avaliar in-place as derivadas dy/dt = f(t, y) das 12 variáveis de estado.

    Utilidade geral:
        Representa o núcleo matemático completo da hemodinâmica fechada (4 câmaras,
        4 válvulas e leitos sistêmico/pulmonar), sendo chamado 4 vezes por passo RK4.
    """
    V_LA, V_LV, V_RA, V_RV = y[0], y[1], y[2], y[3]
    p_AR_SYS, p_VEN_SYS, p_AR_PUL, p_VEN_PUL = y[4], y[5], y[6], y[7]
    Q_AR_SYS, Q_VEN_SYS, Q_AR_PUL, Q_VEN_PUL = y[8], y[9], y[10], y[11]

    # Pressões instantâneas nas 4 câmaras
    p_LA = elastancia_blanco(t, p[0], p[1], p[2], p[3], p[4], RR) * (V_LA - p[5])
    p_LV = elastancia_blanco(t, p[6], p[7], p[8], p[9], p[10], RR) * (V_LV - p[11])
    p_RA = elastancia_blanco(t, p[12], p[13], p[14], p[15], p[16], RR) * (V_RA - p[17])
    p_RV = elastancia_blanco(t, p[18], p[19], p[20], p[21], p[22], RR) * (V_RV - p[23])

    # Fluxos valvulares (Mitral, Aórtica, Tricúspide, Pulmonar)
    Q_MV = fluxo_valvula(p_LA, p_LV, v_log[0], v_log[1])
    Q_AV = fluxo_valvula(p_LV, p_AR_SYS, v_log[2], v_log[3])
    Q_TV = fluxo_valvula(p_RA, p_RV, v_log[4], v_log[5])
    Q_PV = fluxo_valvula(p_RV, p_AR_PUL, v_log[6], v_log[7])

    # Conservação de massa nas câmaras (dV/dt)
    dy[0] = Q_VEN_PUL - Q_MV
    dy[1] = Q_MV - Q_AV
    dy[2] = Q_VEN_SYS - Q_TV
    dy[3] = Q_TV - Q_PV

    # Complacência dos compartimentos vasculares (dp/dt)
    dy[4] = (Q_AV - Q_AR_SYS) / p[33]
    dy[5] = (Q_AR_SYS - Q_VEN_SYS) / p[35]
    dy[6] = (Q_PV - Q_AR_PUL) / p[39]
    dy[7] = (Q_AR_PUL - Q_VEN_PUL) / p[41]

    # Inércia e resistência dos vasos (dQ/dt)
    dy[8] = -(p[32] * Q_AR_SYS + p_VEN_SYS - p_AR_SYS) / p[36]
    dy[9] = -(p[34] * Q_VEN_SYS + p_RA - p_VEN_SYS) / p[37]
    dy[10] = -(p[38] * Q_AR_PUL + p_VEN_PUL - p_AR_PUL) / p[42]
    dy[11] = -(p[40] * Q_VEN_PUL + p_LA - p_VEN_PUL) / p[43]


# ==============================================================================
# 3. MOTOR DE INTEGRAÇÃO TEMPORAL (RUNGE-KUTTA DE 4ª ORDEM)
# ==============================================================================


@njit(cache=True)
def _passo_rk4(
    t: float,
    dt: float,
    y: np.ndarray,
    p: np.ndarray,
    v_log: np.ndarray,
    RR: float,
    k1: np.ndarray,
    k2: np.ndarray,
    k3: np.ndarray,
    k4: np.ndarray,
    y_tmp: np.ndarray,
) -> None:
    """Avançar o vetor de estado `y` em um incremento `dt` via RK4 in-place.

    Utilidade geral:
        Isola a regra numérica de Runge-Kutta reutilizando buffers pré-alocados
        (`k1..k4`, `y_tmp`) para evitar alocação dinâmica de memória a cada passo.
    """
    half_dt = 0.5 * dt
    sixth_dt = dt / 6.0

    rhs_numba(t, y, p, v_log, RR, k1)
    for i in range(12):
        y_tmp[i] = y[i] + half_dt * k1[i]

    rhs_numba(t + half_dt, y_tmp, p, v_log, RR, k2)
    for i in range(12):
        y_tmp[i] = y[i] + half_dt * k2[i]

    rhs_numba(t + half_dt, y_tmp, p, v_log, RR, k3)
    for i in range(12):
        y_tmp[i] = y[i] + dt * k3[i]

    rhs_numba(t + dt, y_tmp, p, v_log, RR, k4)
    for i in range(12):
        y[i] += sixth_dt * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i])


@njit(cache=True)
def _integrar_rk4(
    y0: np.ndarray,
    p: np.ndarray,
    hr: float,
    num_beats: int,
    dt: float,
    apenas_ultimo: bool,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Simular `num_beats` ciclos cardíacos e extrair a trajetória de volume `V_LV`.

    Utilidade geral:
        Executa a integração completa detectando divergências numéricas em tempo
        real (`NaN` ou |V_LV| > 1e5) e grava ou toda a série ou apenas o último ciclo.
    """
    RR = 1.0 / hr
    t_inicio = (num_beats - 1) * RR if apenas_ultimo else 0.0
    n_passos = int(math.ceil((num_beats * RR) / dt))
    cap = (int(math.ceil(RR / dt)) + 2) if apenas_ultimo else (n_passos + 1)

    y = y0.copy()
    v_log = _precalcular_log_valvulas(p)
    k1 = np.empty(12, dtype=np.float64)
    k2 = np.empty(12, dtype=np.float64)
    k3 = np.empty(12, dtype=np.float64)
    k4 = np.empty(12, dtype=np.float64)
    y_tmp = np.empty(12, dtype=np.float64)

    t_out = np.empty(cap, dtype=np.float64)
    V_out = np.empty(cap, dtype=np.float64)
    idx = 0

    for step in range(n_passos):
        t = step * dt
        if (not apenas_ultimo or (0.0 <= t - t_inicio < RR)) and idx < cap:
            t_out[idx] = t - t_inicio
            V_out[idx] = y[1]
            idx += 1

        _passo_rk4(t, dt, y, p, v_log, RR, k1, k2, k3, k4, y_tmp)
        if not math.isfinite(y[1]) or abs(y[1]) > 1e5:
            return t_out[:0], V_out[:0], False

    if not apenas_ultimo and idx < cap:
        t_out[idx] = n_passos * dt
        V_out[idx] = y[1]
        idx += 1

    return t_out[:idx], V_out[:idx], True


@njit(cache=True)
def integrar_ultimo_batimento_rk4(
    y0: np.ndarray, p: np.ndarray, hr: float, num_beats: int, dt: float
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Retornar `(t_rel, V_LV, ok)` apenas do último ciclo cardíaco simulado.

    Utilidade geral:
        Fornece o ciclo já em regime estacionário (`0 <= t_rel < RR`) para comparação
        direta com a curva clínica do paciente durante otimização e Sobol.
    """
    return _integrar_rk4(y0, p, hr, num_beats, dt, True)


@njit(cache=True)
def integrar_completo_rk4(
    y0: np.ndarray, p: np.ndarray, hr: float, num_beats: int, dt: float
) -> tuple[np.ndarray, np.ndarray]:
    """Retornar `(time, V_LV)` de todos os batimentos simulados.

    Utilidade geral:
        Usada após a calibração para gerar a curva completa (transitório inicial +
        regime estacionário) exibida nos gráficos de diagnóstico do paciente.
    """
    t_out, V_out, _ = _integrar_rk4(y0, p, hr, num_beats, dt, False)
    return t_out, V_out


# ==============================================================================
# 4. MÉTRICAS DE AJUSTE E RESÍDUOS CLÍNICOS
# ==============================================================================


@njit(cache=True)
def calcular_residuos_rk4(
    x_full: np.ndarray,
    ic_base: np.ndarray,
    tp: np.ndarray,
    vp: np.ndarray,
    hr: float,
    t_shift: float,
    vol_scale: float,
    num_beats: int,
    dt: float,
) -> tuple[np.ndarray, bool]:
    """Calcular o vetor de diferenças ponto a ponto `(V_modelo - V_paciente)`.

    Utilidade geral:
        Alinha periodicamente os tempos clínicos `tp` usando `t_shift`, interpola
        o último batimento simulado e alimenta o refinamento local (`least_squares`).
    """
    tb, Vb, ok = integrar_ultimo_batimento_rk4(
        ic_base * vol_scale, x_full, hr, num_beats, dt
    )
    residuos = np.full(len(vp), 1e4, dtype=np.float64)

    if not ok or len(tb) < 2:
        return residuos, False

    beat = 1.0 / hr
    n = len(tb)
    tb_c = np.empty(n + 1, dtype=np.float64)
    Vb_c = np.empty(n + 1, dtype=np.float64)
    tb_c[:n], tb_c[n] = tb, beat
    Vb_c[:n], Vb_c[n] = Vb, Vb[0]

    Vm = np.interp(np.mod(tp + t_shift * beat, beat), tb_c, Vb_c)
    diff = Vm - vp
    if not np.all(np.isfinite(diff)):
        return residuos, False

    return diff, True


@njit(cache=True)
def avaliar_erro_l2_rk4(
    x_full: np.ndarray,
    ic_base: np.ndarray,
    tp: np.ndarray,
    vp: np.ndarray,
    hr: float,
    t_shift: float,
    vol_scale: float,
    num_beats: int,
    dt: float,
) -> float:
    """Calcular a norma euclidiana (L2) do erro entre modelo e paciente.

    Utilidade geral:
        Resume o ajuste de toda a curva em uma única função objetivo escalar para
        a Evolução Diferencial e para a análise de sensibilidade de Sobol.
    """
    res, ok = calcular_residuos_rk4(
        x_full, ic_base, tp, vp, hr, t_shift, vol_scale, num_beats, dt
    )
    return float(np.sqrt(np.sum(res * res))) if ok else math.nan


# ==============================================================================
# 5. AVALIADORES PARALELOS EM LOTE (OTIMIZAÇÃO GLOBAL E SOBOL)
# ==============================================================================


@njit(parallel=True, cache=True)
def avaliar_lote_de_rk4(
    pop_matrix: np.ndarray,
    vals_default: np.ndarray,
    idx_ativos: np.ndarray,
    ic_base: np.ndarray,
    tp: np.ndarray,
    vp: np.ndarray,
    hr: float,
    num_beats: int,
    dt: float,
) -> np.ndarray:
    """Avaliar em paralelo toda uma geração da Evolução Diferencial (`prange`).

    Utilidade geral:
        Acelera a busca global (SciPy `vectorized=True`) distribuindo os candidatos
        da população entre todos os núcleos da CPU e penalizando divergências (`1e6`).
    """
    n_ind = pop_matrix.shape[1]
    n_ativos = len(idx_ativos)
    erros = np.empty(n_ind, dtype=np.float64)

    for k in prange(n_ind):
        x_full = vals_default.copy()
        for j in range(n_ativos):
            x_full[idx_ativos[j]] = pop_matrix[j, k]
        erro = avaliar_erro_l2_rk4(
            x_full,
            ic_base,
            tp,
            vp,
            hr,
            pop_matrix[n_ativos, k],
            pop_matrix[n_ativos + 1, k],
            num_beats,
            dt,
        )
        erros[k] = 1e6 if not math.isfinite(erro) else erro

    return erros


@njit(parallel=True, cache=True)
def avaliar_lote_sobol_rk4(
    param_matrix: np.ndarray,
    ic_base: np.ndarray,
    tp: np.ndarray,
    vp: np.ndarray,
    hr: float,
    t_shift: float,
    vol_scale: float,
    num_beats: int,
    dt: float,
) -> np.ndarray:
    """Avaliar em paralelo milhares de amostras da análise de Sobol (`prange`).

    Utilidade geral:
        Executa simultaneamente todas as combinações de parâmetros geradas pelo
        SALib para medir o impacto de cada variável sobre o erro de ajuste.
    """
    n_amostras = param_matrix.shape[0]
    saidas = np.empty(n_amostras, dtype=np.float64)

    for k in prange(n_amostras):
        saidas[k] = avaliar_erro_l2_rk4(
            param_matrix[k], ic_base, tp, vp, hr, t_shift, vol_scale, num_beats, dt
        )

    return saidas
