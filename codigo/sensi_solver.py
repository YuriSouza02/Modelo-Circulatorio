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
def elastancia_blanco(t: float, EA: float, EB: float, TC: float, TR: float, tC: float, RR: float) -> float:
    """Calcular elastância instantânea E(t) pelo modelo de Blanco para gerar p(t) = E(t)*(V - V0)."""
    t_mod = t % RR
    t_relax = tC + TC
    if tC <= t_mod < t_relax:
        e = 0.5 * (1.0 - math.cos((math.pi / TC) * (t_mod - tC)))
    elif t_relax <= t_mod < t_relax + TR:
        e = 0.5 * (1.0 + math.cos((math.pi / TR) * (t_mod - t_relax)))
    else:
        e = 0.0
    return EA * e + EB


@njit(cache=True)
def fluxo_valvula(p1: float, p2: float, ln_Rmin: float, delta_ln_R: float) -> float:
    """Calcular fluxo valvular unidirecional suavizado via atan/exp para estabilidade no RK4."""
    dp = p1 - p2
    h = math.atan(-_HEAVYSIDE_K * dp) * _INV_PI + 0.5
    return dp * math.exp(-(ln_Rmin + delta_ln_R * h))


@njit(cache=True)
def _precalcular_log_valvulas(p: np.ndarray) -> np.ndarray:
    """Pré-calcular `[ln(Rmin), ln(Rmax/Rmin)]` das 4 válvulas (MV, AV, TV, PV) fora do loop RK4."""
    v_log = np.empty(8, dtype=np.float64)
    for k in range(4):
        ln_min = math.log(p[24 + 2 * k])
        v_log[2 * k], v_log[2 * k + 1] = ln_min, math.log(p[25 + 2 * k]) - ln_min
    return v_log


# ==============================================================================
# 2. SISTEMA DINÂMICO DE EDOs (CIRCUITO CARDIOVASCULAR 0D)
# ==============================================================================
@njit(cache=True)
def rhs_numba(t: float, y: np.ndarray, p: np.ndarray, v_log: np.ndarray, RR: float, dy: np.ndarray) -> None:
    """Avaliar in-place as derivadas dy/dt = f(t, y) das 12 variáveis de estado hemodinâmico."""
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
    dy[0], dy[1], dy[2], dy[3] = Q_VEN_PUL - Q_MV, Q_MV - Q_AV, Q_VEN_SYS - Q_TV, Q_TV - Q_PV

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
    t: float, dt: float, y: np.ndarray, p: np.ndarray, v_log: np.ndarray, RR: float, buf: np.ndarray
) -> None:
    """Avançar `y` em `dt` via RK4 in-place reutilizando `buf` (5x12: k1..k4 e y_tmp)."""
    half_dt, sixth_dt = 0.5 * dt, dt / 6.0
    k1, k2, k3, k4, y_tmp = buf[0], buf[1], buf[2], buf[3], buf[4]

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
    y0: np.ndarray, p: np.ndarray, hr: float, num_beats: int, dt: float, apenas_ultimo: bool
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Simular `num_beats` ciclos detectando divergências e extraindo `V_LV` (total ou último ciclo)."""
    RR = 1.0 / hr
    t_inicio = (num_beats - 1) * RR if apenas_ultimo else 0.0
    n_passos = int(math.ceil((num_beats * RR) / dt))
    cap = (int(math.ceil(RR / dt)) + 2) if apenas_ultimo else (n_passos + 1)

    y, v_log = y0.copy(), _precalcular_log_valvulas(p)
    buf = np.empty((5, 12), dtype=np.float64)
    t_out, V_out = np.empty(cap, dtype=np.float64), np.empty(cap, dtype=np.float64)
    idx = 0

    for step in range(n_passos):
        t = step * dt
        if (not apenas_ultimo or (0.0 <= t - t_inicio < RR)) and idx < cap:
            t_out[idx], V_out[idx] = t - t_inicio, y[1]
            idx += 1
        _passo_rk4(t, dt, y, p, v_log, RR, buf)
        if not math.isfinite(y[1]) or abs(y[1]) > 1e5:
            return t_out[:0], V_out[:0], False

    if not apenas_ultimo and idx < cap:
        t_out[idx], V_out[idx] = n_passos * dt, y[1]
        idx += 1
    return t_out[:idx], V_out[:idx], True


@njit(cache=True)
def integrar_ultimo_batimento_rk4(
    y0: np.ndarray, p: np.ndarray, hr: float, num_beats: int, dt: float
) -> tuple[np.ndarray, np.ndarray, bool]:
    """Retornar `(t_rel, V_LV, ok)` apenas do último ciclo em regime estacionário (`0 <= t_rel < RR`)."""
    return _integrar_rk4(y0, p, hr, num_beats, dt, True)


@njit(cache=True)
def integrar_completo_rk4(
    y0: np.ndarray, p: np.ndarray, hr: float, num_beats: int, dt: float
) -> tuple[np.ndarray, np.ndarray]:
    """Retornar `(time, V_LV)` de todos os ciclos simulados (transitório + regime estacionário)."""
    t_out, V_out, _ = _integrar_rk4(y0, p, hr, num_beats, dt, False)
    return t_out, V_out


# ==============================================================================
# 4. MÉTRICAS DE AJUSTE E RESÍDUOS CLÍNICOS
# ==============================================================================
@njit(cache=True)
def calcular_residuos_rk4(
    x_full: np.ndarray, ic_base: np.ndarray, tp: np.ndarray, vp: np.ndarray,
    hr: float, t_shift: float, vol_scale: float, num_beats: int, dt: float,
    pesos_vp: np.ndarray, peso_extremos: float,
) -> tuple[np.ndarray, bool]:
    """Alinhar `tp`, aplicar pesos nos platôs e anexar penalidades de topo, fundo e amplitude (SV)."""
    tb, Vb, ok = integrar_ultimo_batimento_rk4(ic_base * vol_scale, x_full, hr, num_beats, dt)
    n_vp = len(vp)
    residuos = np.full(n_vp + 3, 1e4, dtype=np.float64)
    if not ok or len(tb) < 2:
        return residuos, False

    beat, n = 1.0 / hr, len(tb)
    tb_c, Vb_c = np.empty(n + 1, dtype=np.float64), np.empty(n + 1, dtype=np.float64)
    tb_c[:n], tb_c[n] = tb, beat
    Vb_c[:n], Vb_c[n] = Vb, Vb[0]

    diff = (np.interp(np.mod(tp + t_shift * beat, beat), tb_c, Vb_c) - vp) * pesos_vp
    if not np.all(np.isfinite(diff)):
        return residuos, False

    out = np.empty(n_vp + 3, dtype=np.float64)
    out[:n_vp] = diff
    if peso_extremos > 0.0:
        v_max_m, v_min_m = np.max(Vb), np.min(Vb)
        v_max_p, v_min_p = np.max(vp), np.min(vp)
        out[n_vp] = peso_extremos * (v_max_m - v_max_p)
        out[n_vp + 1] = peso_extremos * (v_min_m - v_min_p)
        out[n_vp + 2] = peso_extremos * ((v_max_m - v_min_m) - (v_max_p - v_min_p))
    else:
        out[n_vp], out[n_vp + 1], out[n_vp + 2] = 0.0, 0.0, 0.0
    return out, True


@njit(cache=True)
def avaliar_erro_l2_rk4(
    x_full: np.ndarray, ic_base: np.ndarray, tp: np.ndarray, vp: np.ndarray,
    hr: float, t_shift: float, vol_scale: float, num_beats: int, dt: float,
    pesos_vp: np.ndarray, peso_extremos: float,
) -> float:
    """Calcular norma euclidiana (L2) ponderada do erro como função objetivo para DE e Sobol."""
    res, ok = calcular_residuos_rk4(
        x_full, ic_base, tp, vp, hr, t_shift, vol_scale, num_beats, dt, pesos_vp, peso_extremos
    )
    return float(np.sqrt(np.sum(res * res))) if ok else math.nan


# ==============================================================================
# 5. AVALIADORES PARALELOS EM LOTE (OTIMIZAÇÃO GLOBAL E SOBOL)
# ==============================================================================
@njit(parallel=True, cache=True)
def avaliar_lote_de_rk4(
    pop_matrix: np.ndarray, vals_default: np.ndarray, idx_ativos: np.ndarray,
    ic_base: np.ndarray, tp: np.ndarray, vp: np.ndarray, hr: float, num_beats: int, dt: float,
    pesos_vp: np.ndarray, peso_extremos: float,
) -> np.ndarray:
    """Avaliar em paralelo (`prange`) uma geração da Evolução Diferencial penalizando divergências (`1e6`)."""
    n_ind, n_ativos = pop_matrix.shape[1], len(idx_ativos)
    erros = np.empty(n_ind, dtype=np.float64)

    for k in prange(n_ind):
        x_full = vals_default.copy()
        for j in range(n_ativos):
            x_full[idx_ativos[j]] = pop_matrix[j, k]
        erro = avaliar_erro_l2_rk4(
            x_full, ic_base, tp, vp, hr, pop_matrix[n_ativos, k], pop_matrix[n_ativos + 1, k],
            num_beats, dt, pesos_vp, peso_extremos,
        )
        erros[k] = 1e6 if not math.isfinite(erro) else erro
    return erros


@njit(parallel=True, cache=True)
def avaliar_lote_sobol_rk4(
    param_matrix: np.ndarray, ic_base: np.ndarray, tp: np.ndarray, vp: np.ndarray,
    hr: float, t_shift: float, vol_scale: float, num_beats: int, dt: float,
    pesos_vp: np.ndarray, peso_extremos: float,
) -> np.ndarray:
    """Avaliar em paralelo (`prange`) todas as amostras da análise de sensibilidade de Sobol."""
    n_amostras = param_matrix.shape[0]
    saidas = np.empty(n_amostras, dtype=np.float64)
    for k in prange(n_amostras):
        saidas[k] = avaliar_erro_l2_rk4(
            param_matrix[k], ic_base, tp, vp, hr, t_shift, vol_scale, num_beats, dt, pesos_vp, peso_extremos
        )
    return saidas   