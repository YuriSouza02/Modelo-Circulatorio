import math
import numpy as np
from numba import njit, prange

# ==============================================================================
# CONSTANTES E FUNÇÕES ELEMENTARES COMPILADAS
# ==============================================================================

_INV_PI = 1.0 / math.pi
_HEAVYSIDE_K = 100.0 * math.pi  # (pi / 2) * 200


@njit(cache=True)
def smooth_heavyside_numba(x: float) -> float:
    """Equivalente compilado exato de base.smooth_heavyside."""
    return math.atan(_HEAVYSIDE_K * x) * _INV_PI + 0.5


@njit(cache=True)
def elastancia_blanco(
    t: float,
    EA: float,
    EB: float,
    TC: float,
    TR: float,
    tC: float,
    RR: float,
) -> float:
    """Equivalente compilado exato de time_varying_elastance.blanco_ventricle."""
    t_mod = t % RR
    inicio_relaxamento = tC + TC
    fim_relaxamento = inicio_relaxamento + TR

    if tC <= t_mod < inicio_relaxamento:
        e = 0.5 * (1.0 - math.cos((math.pi / TC) * (t_mod - tC)))
    elif inicio_relaxamento <= t_mod < fim_relaxamento:
        e = 0.5 * (1.0 + math.cos((math.pi / TR) * (t_mod - inicio_relaxamento)))
    else:
        e = 0.0

    if e > 1.0:
        e = 1.0
    elif e < 0.0:
        e = 0.0

    return EA * e + EB


@njit(cache=True)
def fluxo_valvula(
    p1: float,
    p2: float,
    ln_Rmin: float,
    delta_ln_R: float,
) -> float:
    """
    Equivalente compilado de base.flux_through_valve + base._R.
    Usa exp(ln(Rmin) + delta_ln_R * H(p2 - p1)) para evitar potências de base 10.
    """
    h = smooth_heavyside_numba(p2 - p1)
    R = math.exp(ln_Rmin + delta_ln_R * h)
    return (p1 - p2) / R


@njit(cache=True)
def _precalcular_log_valvulas(p: np.ndarray) -> np.ndarray:
    """Pré-calcula [ln(Rmin), ln(Rmax) - ln(Rmin)] para MV, AV, TV e PV."""
    v_log = np.empty(8, dtype=np.float64)
    for k in range(4):
        ln_min = math.log(p[24 + 2 * k])
        ln_max = math.log(p[25 + 2 * k])
        v_log[2 * k] = ln_min
        v_log[2 * k + 1] = ln_max - ln_min
    return v_log


# ==============================================================================
# SISTEMA DE EDOs COMPILADO (rhs)
# ==============================================================================


@njit(cache=True)
def rhs_numba(
    t: float,
    y: np.ndarray,
    p: np.ndarray,
    v_log: np.ndarray,
    RR: float,
    dy: np.ndarray,
) -> None:
    """Calcula in-place dy/dt = f(t, y) a partir do vetor plano `p` (44 parâmetros)."""
    # 1. Estados
    V_LA, V_LV, V_RA, V_RV = y[0], y[1], y[2], y[3]
    p_AR_SYS, p_VEN_SYS, p_AR_PUL, p_VEN_PUL = y[4], y[5], y[6], y[7]
    Q_AR_SYS, Q_VEN_SYS, Q_AR_PUL, Q_VEN_PUL = y[8], y[9], y[10], y[11]

    # 2. Elastâncias e pressões das 4 câmaras (EA, EB, TC, TR, tC, V0)
    E_LA = elastancia_blanco(t, p[0], p[1], p[2], p[3], p[4], RR)
    E_LV = elastancia_blanco(t, p[6], p[7], p[8], p[9], p[10], RR)
    E_RA = elastancia_blanco(t, p[12], p[13], p[14], p[15], p[16], RR)
    E_RV = elastancia_blanco(t, p[18], p[19], p[20], p[21], p[22], RR)

    p_LA = E_LA * (V_LA - p[5])
    p_LV = E_LV * (V_LV - p[11])
    p_RA = E_RA * (V_RA - p[17])
    p_RV = E_RV * (V_RV - p[23])

    # 3. Fluxos valvulares suaves (MV, AV, TV, PV)
    Q_MV = fluxo_valvula(p_LA, p_LV, v_log[0], v_log[1])
    Q_AV = fluxo_valvula(p_LV, p_AR_SYS, v_log[2], v_log[3])
    Q_TV = fluxo_valvula(p_RA, p_RV, v_log[4], v_log[5])
    Q_PV = fluxo_valvula(p_RV, p_AR_PUL, v_log[6], v_log[7])

    # 4. Parâmetros vasculares (SYS=32..37, PUL=38..43)
    R_AR_SYS, C_AR_SYS, R_VEN_SYS, C_VEN_SYS, L_AR_SYS, L_VEN_SYS = (
        p[32], p[33], p[34], p[35], p[36], p[37],
    )
    R_AR_PUL, C_AR_PUL, R_VEN_PUL, C_VEN_PUL, L_AR_PUL, L_VEN_PUL = (
        p[38], p[39], p[40], p[41], p[42], p[43],
    )

    # 5. Derivadas dos volumes (dV/dt)
    dy[0] = Q_VEN_PUL - Q_MV
    dy[1] = Q_MV - Q_AV
    dy[2] = Q_VEN_SYS - Q_TV
    dy[3] = Q_TV - Q_PV

    # 6. Derivadas das pressões (dp/dt)
    dy[4] = (Q_AV - Q_AR_SYS) / C_AR_SYS
    dy[5] = (Q_AR_SYS - Q_VEN_SYS) / C_VEN_SYS
    dy[6] = (Q_PV - Q_AR_PUL) / C_AR_PUL
    dy[7] = (Q_AR_PUL - Q_VEN_PUL) / C_VEN_PUL

    # 7. Derivadas dos fluxos (dQ/dt)
    dy[8] = -((R_AR_SYS * Q_AR_SYS + p_VEN_SYS - p_AR_SYS) / L_AR_SYS)
    dy[9] = -((R_VEN_SYS * Q_VEN_SYS + p_RA - p_VEN_SYS) / L_VEN_SYS)
    dy[10] = -((R_AR_PUL * Q_AR_PUL + p_VEN_PUL - p_AR_PUL) / L_AR_PUL)
    dy[11] = -((R_VEN_PUL * Q_VEN_PUL + p_LA - p_VEN_PUL) / L_VEN_PUL)


# ==============================================================================
# INTEGRADORES COMPILADOS (RK4 PARA PRODUÇÃO + EULER PARA VALIDAÇÃO)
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
    """Avança o vetor de estado `y` em um passo `dt` via RK4 (in-place)."""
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
def integrar_ultimo_batimento_rk4(
    y0: np.ndarray,
    p: np.ndarray,
    hr: float,
    num_beats: int,
    dt: float,
) -> tuple[np.ndarray, np.ndarray, bool]:
    """
    Integra por `num_beats` ciclos com RK4 e retorna (t_rel, V_LV, ok) do último
    batimento com t_rel estritamente dentro de [0, RR).
    """
    RR = 1.0 / hr
    t_total = num_beats * RR
    t_inicio_ultimo = (num_beats - 1) * RR

    n_passos = int(math.ceil(t_total / dt))
    n_ultimo = int(math.ceil(RR / dt)) + 2

    y = y0.copy()
    v_log = _precalcular_log_valvulas(p)
    k1 = np.empty(12, dtype=np.float64)
    k2 = np.empty(12, dtype=np.float64)
    k3 = np.empty(12, dtype=np.float64)
    k4 = np.empty(12, dtype=np.float64)
    y_tmp = np.empty(12, dtype=np.float64)

    t_out = np.empty(n_ultimo, dtype=np.float64)
    V_out = np.empty(n_ultimo, dtype=np.float64)
    idx = 0

    for step in range(n_passos):
        t = step * dt
        t_rel = t - t_inicio_ultimo
        if 0.0 <= t_rel < RR and idx < n_ultimo:
            t_out[idx] = t_rel
            V_out[idx] = y[1]
            idx += 1

        _passo_rk4(t, dt, y, p, v_log, RR, k1, k2, k3, k4, y_tmp)

        if not math.isfinite(y[1]) or abs(y[1]) > 1e5:
            return t_out[:0], V_out[:0], False

    return t_out[:idx], V_out[:idx], True


@njit(cache=True)
def integrar_completo_rk4(
    y0: np.ndarray,
    p: np.ndarray,
    hr: float,
    num_beats: int,
    dt: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Integra todos os batimentos com RK4 e retorna (time, V_LV) completos."""
    RR = 1.0 / hr
    n_passos = int(math.ceil((num_beats * RR) / dt))

    y = y0.copy()
    v_log = _precalcular_log_valvulas(p)
    k1 = np.empty(12, dtype=np.float64)
    k2 = np.empty(12, dtype=np.float64)
    k3 = np.empty(12, dtype=np.float64)
    k4 = np.empty(12, dtype=np.float64)
    y_tmp = np.empty(12, dtype=np.float64)

    t_out = np.empty(n_passos + 1, dtype=np.float64)
    V_out = np.empty(n_passos + 1, dtype=np.float64)

    for step in range(n_passos):
        t = step * dt
        t_out[step] = t
        V_out[step] = y[1]
        _passo_rk4(t, dt, y, p, v_log, RR, k1, k2, k3, k4, y_tmp)

    t_out[n_passos] = n_passos * dt
    V_out[n_passos] = y[1]
    return t_out, V_out


@njit(cache=True)
def integrar_completo_euler(
    y0: np.ndarray,
    p: np.ndarray,
    hr: float,
    num_beats: int,
    dt: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Replica o esquema de Euler explícito de base.CirculationModel.solve para validação."""
    RR = 1.0 / hr
    times_one_beat = np.arange(0.0, RR, dt)
    n_beat = len(times_one_beat)
    duracao_total = (times_one_beat[n_beat - 1] + dt) * num_beats
    total_amostras = n_beat * num_beats + 1

    t_out = np.linspace(0.0, duracao_total, total_amostras)
    V_out = np.empty(total_amostras, dtype=np.float64)

    y = y0.copy()
    dy = np.empty(12, dtype=np.float64)
    v_log = _precalcular_log_valvulas(p)

    V_out[0] = y[1]
    idx = 1

    for _ in range(num_beats):
        for i in range(n_beat):
            rhs_numba(times_one_beat[i], y, p, v_log, RR, dy)
            for j in range(12):
                y[j] += dt * dy[j]
            if idx < total_amostras:
                V_out[idx] = y[1]
                idx += 1

    return t_out, V_out


# ==============================================================================
# AVALIADORES DE ERRO E LOTES PARALELOS (DE E SOBOL)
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
    """
    Calcula o vetor de resíduos (Vm - vp) usando RK4 compilado.
    Garante retorno 100% finito (preenche com 1e4 em caso de divergência).
    """
    y0 = ic_base * vol_scale
    tb, Vb, ok = integrar_ultimo_batimento_rk4(y0, x_full, hr, num_beats, dt)
    n_pts = len(vp)
    residuos = np.empty(n_pts, dtype=np.float64)

    if not ok or len(tb) < 2:
        residuos[:] = 1e4
        return residuos, False

    beat = 1.0 / hr
    n = len(tb)
    tb_c = np.empty(n + 1, dtype=np.float64)
    Vb_c = np.empty(n + 1, dtype=np.float64)
    for i in range(n):
        tb_c[i] = tb[i]
        Vb_c[i] = Vb[i]
    tb_c[n] = beat
    Vb_c[n] = Vb[0]

    tp_alinhado = np.mod(tp + t_shift * beat, beat)
    Vm = np.interp(tp_alinhado, tb_c, Vb_c)

    for j in range(n_pts):
        diff = Vm[j] - vp[j]
        if not math.isfinite(diff):
            residuos[:] = 1e4
            return residuos, False
        residuos[j] = diff

    return residuos, True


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
    """Retorna a norma L2 do erro ou NaN em caso de divergência numérica."""
    res, ok = calcular_residuos_rk4(
        x_full, ic_base, tp, vp, hr, t_shift, vol_scale, num_beats, dt
    )
    if not ok:
        return math.nan

    soma = 0.0
    for j in range(len(res)):
        soma += res[j] * res[j]
    return math.sqrt(soma)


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
    """
    Avalia toda uma geração da Evolução Diferencial em paralelo (threads nativas).
    `pop_matrix` tem formato (n_vars, pop_size), padrão `vectorized=True` do SciPy.
    """
    n_ind = pop_matrix.shape[1]
    n_ativos = len(idx_ativos)
    erros = np.empty(n_ind, dtype=np.float64)

    for k in prange(n_ind):
        x_full = vals_default.copy()
        for j in range(n_ativos):
            x_full[idx_ativos[j]] = pop_matrix[j, k]
        t_shift = pop_matrix[n_ativos, k]
        vol_scale = pop_matrix[n_ativos + 1, k]

        erro = avaliar_erro_l2_rk4(
            x_full, ic_base, tp, vp, hr, t_shift, vol_scale, num_beats, dt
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
    """Avalia todas as amostras do Sobol em paralelo via threads nativas (prange)."""
    n_amostras = param_matrix.shape[0]
    saidas = np.empty(n_amostras, dtype=np.float64)

    for k in prange(n_amostras):
        saidas[k] = avaliar_erro_l2_rk4(
            param_matrix[k], ic_base, tp, vp, hr, t_shift, vol_scale, num_beats, dt
        )

    return saidas