from __future__ import annotations

import copy
import logging
import sys
import time
from pathlib import Path
from typing import Any, Literal

RAIZ_PROJETO = Path(__file__).resolve().parent.parent
if str(RAIZ_PROJETO) not in sys.path:
    sys.path.insert(0, str(RAIZ_PROJETO))

# ==============================================================================
# 1. PAINEL DE CONFIGURAÇÃO GERAL (SIMULAÇÃO, SAÍDA E PARÂMETROS FISIOLÓGICOS)
# ==============================================================================

# --- 1.1 Diretórios de Saída ---
PASTA_RESULTADOS = RAIZ_PROJETO / "resultados_Meu_Modelo"
PASTA_GRAFICOS = RAIZ_PROJETO / "graficos" / "Meu_Modelo"

# --- 1.2 Parâmetros da Integração Numérica ---
NUM_BATIMENTOS = 10  # Ciclos cardíacos simulados (regime estacionário ~6+)
DT = 1e-4  # Passo de integração interna [s]
DT_EVAL = 1e-3  # Passo de amostragem salva [s] (use DT para resolução total)
METODO_INTEGRACAO: Literal["rk4", "euler"] = "rk4"
USAR_NUMBA = True  # True: aceleração JIT | False: fallback em Python puro

# --- 1.3 Parâmetros de Visualização e Exportação ---
EXIBIR_GRAFICOS = True  # True: salva PNGs e abre janelas | False: apenas salva PNGs
DPI_SALVAMENTO = 300  # Resolução das imagens exportadas [DPI]

# --- 1.4 Parâmetros Fisiológicos Padrão do Circuito 0D ---
# Unidades: HR [Hz] | E [mmHg/mL] | t, TC, TR [s] | V0 [mL]
#           R [mmHg·s/mL] | C [mL/mmHg] | L [mmHg·s²/mL]
PARAMETROS_PADRAO: dict[str, Any] = {
    "HR": 1.25,  # Frequência cardíaca: 1.25 Hz = 75 bpm (período RR = 0.80 s)
    "chambers": {
        # Para ativar contração atrial: definir "wrap_around": True e "tC": 0.70
        "LA": {"EA": 0.070, "EB": 0.180, "TC": 0.17, "TR": 0.17, "tC": 0.90, "V0": 4.0},
        "LV": {
            "EA": 4.482,
            "EB": 0.170,
            "TC": 0.25,
            "TR": 0.40,
            "tC": 0.10,
            "V0": 42.0,
        },
        "RA": {"EA": 0.060, "EB": 0.070, "TC": 0.17, "TR": 0.17, "tC": 0.90, "V0": 4.0},
        "RV": {
            "EA": 0.200,
            "EB": 0.029,
            "TC": 0.25,
            "TR": 0.40,
            "tC": 0.10,
            "V0": 16.0,
        },
    },
    "valves": {
        "MV": {"Rmin": 0.0075, "Rmax": 75006.2},  # Mitral
        "AV": {"Rmin": 0.0075, "Rmax": 75006.2},  # Aórtica
        "TV": {"Rmin": 0.0075, "Rmax": 75006.2},  # Tricúspide
        "PV": {"Rmin": 0.0075, "Rmax": 75006.2},  # Pulmonar
    },
    "circulation": {
        "SYS": {  # Leito Sistêmico
            "R_AR": 0.733,
            "C_AR": 1.372,
            "L_AR": 0.0050,
            "R_VEN": 0.320,
            "C_VEN": 11.363,
            "L_VEN": 0.0005,
        },
        "PUL": {  # Leito Pulmonar
            "R_AR": 0.046,
            "C_AR": 20.000,
            "L_AR": 0.0005,
            "R_VEN": 0.0015,
            "C_VEN": 16.000,
            "L_VEN": 0.0005,
        },
    },
}

# --- 1.5 Condições Iniciais Padrão em t = 0 ---
# Unidades: Volumes [mL] | Pressões [mmHg] | Fluxos [mL/s]
CONDICOES_INICIAIS_PADRAO: dict[str, float] = {
    "V_LA": 87.183,
    "V_LV": 118.520,
    "V_RA": 86.833,
    "V_RV": 166.177,
    "p_AR_SYS": 87.675,
    "p_VEN_SYS": 35.898,
    "p_AR_PUL": 19.545,
    "p_VEN_PUL": 15.004,
    "Q_AR_SYS": 71.104,
    "Q_VEN_SYS": 94.039,
    "Q_AR_PUL": 94.084,
    "Q_VEN_PUL": 473.279,
}

# ==============================================================================
# 2. IMPORTAÇÃO DE BIBLIOTECAS E MÓDULOS DO PROJETO
# ==============================================================================

import matplotlib

if not EXIBIR_GRAFICOS:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt

from circulation_Meu.base import CirculationModel, pack_valve_params, valve_flux_nb
from circulation_Meu.log import setup_logging
from circulation_Meu.time_varying_elastance import (
    eval_blanco_packed,
    njit,
    pack_blanco_params,
)

logger = logging.getLogger(__name__)


# ==============================================================================
# 3. KERNELS COMPILADOS COM NUMBA
# ==============================================================================


@njit(cache=True)
def _rhs_cardio_nb(
    t: float,
    y: npt.NDArray[np.float64],
    out_dy: npt.NDArray[np.float64],
    out_var: npt.NDArray[np.float64],
    store_var: bool,
    rr: float,
    ch_params: npt.NDArray[np.float64],
    v0: npt.NDArray[np.float64],
    valve_params: npt.NDArray[np.float64],
    circ_params: npt.NDArray[np.float64],
) -> None:
    """Calcular as derivadas das 12 variáveis de estado e pressões/fluxos auxiliares."""
    V_LA, V_LV, V_RA, V_RV = y[0], y[1], y[2], y[3]
    p_AR_SYS, p_VEN_SYS, p_AR_PUL, p_VEN_PUL = y[4], y[5], y[6], y[7]
    Q_AR_SYS, Q_VEN_SYS, Q_AR_PUL, Q_VEN_PUL = y[8], y[9], y[10], y[11]

    p_LA = eval_blanco_packed(t, rr, ch_params[0]) * (V_LA - v0[0])
    p_LV = eval_blanco_packed(t, rr, ch_params[1]) * (V_LV - v0[1])
    p_RA = eval_blanco_packed(t, rr, ch_params[2]) * (V_RA - v0[2])
    p_RV = eval_blanco_packed(t, rr, ch_params[3]) * (V_RV - v0[3])

    Q_MV = valve_flux_nb(
        p_LA, p_LV, valve_params[0, 0], valve_params[0, 1], valve_params[0, 2]
    )
    Q_AV = valve_flux_nb(
        p_LV, p_AR_SYS, valve_params[1, 0], valve_params[1, 1], valve_params[1, 2]
    )
    Q_TV = valve_flux_nb(
        p_RA, p_RV, valve_params[2, 0], valve_params[2, 1], valve_params[2, 2]
    )
    Q_PV = valve_flux_nb(
        p_RV, p_AR_PUL, valve_params[3, 0], valve_params[3, 1], valve_params[3, 2]
    )

    if store_var:
        out_var[0], out_var[1], out_var[2], out_var[3] = p_LA, p_LV, p_RA, p_RV
        out_var[4], out_var[5], out_var[6], out_var[7] = Q_MV, Q_AV, Q_TV, Q_PV
        out_var[8] = 0.0

    out_dy[0] = Q_VEN_PUL - Q_MV
    out_dy[1] = Q_MV - Q_AV
    out_dy[2] = Q_VEN_SYS - Q_TV
    out_dy[3] = Q_TV - Q_PV

    out_dy[4] = (Q_AV - Q_AR_SYS) * circ_params[0]
    out_dy[5] = (Q_AR_SYS - Q_VEN_SYS) * circ_params[1]
    out_dy[6] = (Q_PV - Q_AR_PUL) * circ_params[2]
    out_dy[7] = (Q_AR_PUL - Q_VEN_PUL) * circ_params[3]

    out_dy[8] = -(circ_params[4] * Q_AR_SYS + p_VEN_SYS - p_AR_SYS) * circ_params[8]
    out_dy[9] = -(circ_params[5] * Q_VEN_SYS + p_RA - p_VEN_SYS) * circ_params[9]
    out_dy[10] = -(circ_params[6] * Q_AR_PUL + p_VEN_PUL - p_AR_PUL) * circ_params[10]
    out_dy[11] = -(circ_params[7] * Q_VEN_PUL + p_LA - p_VEN_PUL) * circ_params[11]


@njit(cache=True)
def _integrate_cardio_nb(
    y: npt.NDArray[np.float64],
    dy: npt.NDArray[np.float64],
    var: npt.NDArray[np.float64],
    total_steps: int,
    dt: float,
    output_every_n_steps: int,
    use_rk4: bool,
    rr: float,
    ch_params: npt.NDArray[np.float64],
    v0: npt.NDArray[np.float64],
    valve_params: npt.NDArray[np.float64],
    circ_params: npt.NDArray[np.float64],
    times_eval: npt.NDArray[np.float64],
    buf_state: npt.NDArray[np.float64],
    buf_var: npt.NDArray[np.float64],
) -> int:
    """Avançar a simulação no tempo via RK4 ou Euler em código compilado."""
    n_states = y.shape[0]
    k1 = dy.copy()
    k2 = np.empty(n_states, dtype=np.float64)
    k3 = np.empty(n_states, dtype=np.float64)
    k4 = np.empty(n_states, dtype=np.float64)
    y_tmp = np.empty(n_states, dtype=np.float64)

    half_dt = 0.5 * dt
    dt_6 = dt / 6.0
    idx = 1
    k1_synced = True

    for step in range(total_steps):
        t = step * dt
        t_next = (step + 1) * dt

        if not k1_synced:
            _rhs_cardio_nb(
                t, y, k1, var, False, rr, ch_params, v0, valve_params, circ_params
            )

        if use_rk4:
            t_half = t + half_dt
            for i in range(n_states):
                y_tmp[i] = y[i] + half_dt * k1[i]
            _rhs_cardio_nb(
                t_half,
                y_tmp,
                k2,
                var,
                False,
                rr,
                ch_params,
                v0,
                valve_params,
                circ_params,
            )

            for i in range(n_states):
                y_tmp[i] = y[i] + half_dt * k2[i]
            _rhs_cardio_nb(
                t_half,
                y_tmp,
                k3,
                var,
                False,
                rr,
                ch_params,
                v0,
                valve_params,
                circ_params,
            )

            for i in range(n_states):
                y_tmp[i] = y[i] + dt * k3[i]
            _rhs_cardio_nb(
                t_next,
                y_tmp,
                k4,
                var,
                False,
                rr,
                ch_params,
                v0,
                valve_params,
                circ_params,
            )

            for i in range(n_states):
                y[i] += dt_6 * (k1[i] + 2.0 * k2[i] + 2.0 * k3[i] + k4[i])
        else:
            for i in range(n_states):
                y[i] += dt * k1[i]

        if (step + 1) % output_every_n_steps == 0:
            _rhs_cardio_nb(
                t_next, y, k1, var, True, rr, ch_params, v0, valve_params, circ_params
            )
            k1_synced = True
            times_eval[idx] = t_next
            buf_state[idx, :] = y
            buf_var[idx, :] = var
            idx += 1
        else:
            k1_synced = False

    dy[:] = k1
    return idx


# ==============================================================================
# 4. DEFINIÇÃO DO MODELO CARDIOVASCULAR
# ==============================================================================


class MeuModeloCardiovascular(CirculationModel):
    """Modelo 0D de circulação fechada com 4 câmaras, 4 válvulas e leitos sistêmico/pulmonar."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """Inicializar o modelo e empacotar seus parâmetros para execução."""
        super().__init__(*args, **kwargs)
        self.sincronizar_parametros()

    def sincronizar_parametros(self) -> None:
        """Converter o dicionário de parâmetros em vetores contíguos para os kernels."""
        rr = 1.0 / self.HR
        ch = self.parameters["chambers"]
        valves = self.parameters["valves"]
        sys_p = self.parameters["circulation"]["SYS"]
        pul_p = self.parameters["circulation"]["PUL"]

        self._nb_rr = rr
        self._nb_ch_params = np.ascontiguousarray(
            [
                pack_blanco_params(
                    EA=ch[k]["EA"],
                    EB=ch[k]["EB"],
                    tC=ch[k]["tC"],
                    TC=ch[k]["TC"],
                    TR=ch[k]["TR"],
                    RR=rr,
                    wrap_around=ch[k].get("wrap_around", False),
                )
                for k in ("LA", "LV", "RA", "RV")
            ],
            dtype=np.float64,
        )
        self._nb_v0 = np.array(
            [ch[k]["V0"] for k in ("LA", "LV", "RA", "RV")], dtype=np.float64
        )
        self._nb_valve_params = np.ascontiguousarray(
            [
                pack_valve_params(valves[k]["Rmin"], valves[k]["Rmax"])
                for k in ("MV", "AV", "TV", "PV")
            ],
            dtype=np.float64,
        )
        self._nb_circ_params = np.array(
            [
                1.0 / sys_p["C_AR"],
                1.0 / sys_p["C_VEN"],
                1.0 / pul_p["C_AR"],
                1.0 / pul_p["C_VEN"],
                sys_p["R_AR"],
                sys_p["R_VEN"],
                pul_p["R_AR"],
                pul_p["R_VEN"],
                1.0 / sys_p["L_AR"],
                1.0 / sys_p["L_VEN"],
                1.0 / pul_p["L_AR"],
                1.0 / pul_p["L_VEN"],
            ],
            dtype=np.float64,
        )

    def _solve_numba(
        self,
        total_steps: int,
        dt: float,
        output_every_n_steps: int,
        method: Literal["rk4", "euler"],
        times_eval: npt.NDArray[np.float64],
        buf_state: npt.NDArray[np.float64],
        buf_var: npt.NDArray[np.float64],
    ) -> int:
        """Despachar a integração temporal para o kernel Numba."""
        return _integrate_cardio_nb(
            y=self.state,
            dy=self.dy,
            var=self.var,
            total_steps=total_steps,
            dt=dt,
            output_every_n_steps=output_every_n_steps,
            use_rk4=(method == "rk4"),
            rr=self._nb_rr,
            ch_params=self._nb_ch_params,
            v0=self._nb_v0,
            valve_params=self._nb_valve_params,
            circ_params=self._nb_circ_params,
            times_eval=times_eval,
            buf_state=buf_state,
            buf_var=buf_var,
        )

    def rhs(self, t: float, y: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
        """Avaliar as derivadas do sistema em um instante `t`."""
        _rhs_cardio_nb(
            t,
            y,
            self.dy,
            self.var,
            True,
            self._nb_rr,
            self._nb_ch_params,
            self._nb_v0,
            self._nb_valve_params,
            self._nb_circ_params,
        )
        return self.dy

    def verificar_conservacao_volume(
        self, history: dict[str, npt.NDArray[np.float64]]
    ) -> float:
        """Medir o desvio absoluto máximo do volume sanguíneo total ao longo da simulação."""
        sys_p = self.parameters["circulation"]["SYS"]
        pul_p = self.parameters["circulation"]["PUL"]
        v_total = (
            history["V_LA"]
            + history["V_LV"]
            + history["V_RA"]
            + history["V_RV"]
            + sys_p["C_AR"] * history["p_AR_SYS"]
            + sys_p["C_VEN"] * history["p_VEN_SYS"]
            + pul_p["C_AR"] * history["p_AR_PUL"]
            + pul_p["C_VEN"] * history["p_VEN_PUL"]
        )
        return float(np.max(np.abs(v_total - v_total[0])))

    @property
    def HR(self) -> float:
        """Retornar a frequência cardíaca configurada em Hz."""
        return self.parameters["HR"]

    @staticmethod
    def default_parameters() -> dict[str, Any]:
        """Retornar uma cópia dos parâmetros fisiológicos padrão."""
        return copy.deepcopy(PARAMETROS_PADRAO)

    @staticmethod
    def default_initial_conditions() -> dict[str, float]:
        """Retornar uma cópia das condições iniciais padrão."""
        return copy.deepcopy(CONDICOES_INICIAIS_PADRAO)

    @staticmethod
    def var_names() -> list[str]:
        """Listar os nomes das variáveis algébricas auxiliares."""
        return ["p_LA", "p_LV", "p_RA", "p_RV", "Q_MV", "Q_AV", "Q_TV", "Q_PV", "I_ext"]


# ==============================================================================
# 5. FUNÇÕES AUXILIARES DE PLOTAGEM
# ==============================================================================


def _finalizar_figura(
    fig: plt.Figure, pasta_saida: Path, nome: str, fechar: bool
) -> Path:
    """Ajustar layout, salvar a figura em PNG e liberar memória se necessário."""
    caminho = pasta_saida / nome
    fig.tight_layout()
    fig.savefig(caminho, dpi=DPI_SALVAMENTO, bbox_inches="tight")
    if fechar:
        plt.close(fig)
    return caminho


def plotar_pv_loops(
    history: dict[str, npt.NDArray[np.float64]],
    passos_batimento: int,
    pasta_saida: Path,
    fechar: bool,
) -> Path:
    """Plotar os diagramas Pressão-Volume (PV loops) das 4 câmaras cardíacas."""
    fig, axes = plt.subplots(2, 2, figsize=(12, 9))
    camaras = [
        (axes[0, 0], "V_LA", "p_LA", "Átrio Esquerdo (LA)", "purple"),
        (axes[0, 1], "V_LV", "p_LV", "Ventrículo Esquerdo (LV)", "blue"),
        (axes[1, 0], "V_RA", "p_RA", "Átrio Direito (RA)", "darkorange"),
        (axes[1, 1], "V_RV", "p_RV", "Ventrículo Direito (RV)", "green"),
    ]
    for ax, kv, kp, titulo, cor in camaras:
        ax.plot(
            history[kv], history[kp], color=cor, alpha=0.25, label="Todos os batimentos"
        )
        ax.plot(
            history[kv][-passos_batimento:],
            history[kp][-passos_batimento:],
            color=cor,
            lw=2,
            label="Último batimento",
        )
        ax.set(
            title=f"PV Loop - {titulo}", xlabel="Volume (mL)", ylabel="Pressão (mmHg)"
        )
        ax.legend(loc="best", fontsize=8)
        ax.grid(True, linestyle=":", alpha=0.7)
    return _finalizar_figura(fig, pasta_saida, "figura1_pv_loops.png", fechar)


def plotar_sinais_tempo(
    history: dict[str, npt.NDArray[np.float64]], pasta_saida: Path, fechar: bool
) -> Path:
    """Plotar séries temporais comparativas das pressões e dos volumes das câmaras."""
    tempo = history["time"]
    fig, (ax_p, ax_v) = plt.subplots(2, 1, sharex=True, figsize=(12, 9))

    for k, cor, ls in [
        ("p_LV", "blue", "-"),
        ("p_LA", "purple", "-"),
        ("p_RV", "green", "-"),
        ("p_RA", "darkorange", "-"),
        ("p_AR_SYS", "red", "--"),
        ("p_AR_PUL", "teal", "--"),
    ]:
        ax_p.plot(tempo, history[k], label=k, color=cor, ls=ls)
    ax_p.set(title="Pressões ao Longo do Tempo", ylabel="Pressão (mmHg)")
    ax_p.legend(loc="upper right", ncol=3)
    ax_p.grid(True, linestyle=":", alpha=0.7)

    for k, cor in [
        ("V_LV", "blue"),
        ("V_LA", "purple"),
        ("V_RV", "green"),
        ("V_RA", "darkorange"),
    ]:
        ax_v.plot(tempo, history[k], label=k, color=cor, lw=1.8)
    ax_v.set(
        title="Volumes das 4 Câmaras ao Longo do Tempo",
        xlabel="Tempo (s)",
        ylabel="Volume (mL)",
    )
    ax_v.legend(loc="upper right", ncol=4)
    ax_v.grid(True, linestyle=":", alpha=0.7)

    return _finalizar_figura(fig, pasta_saida, "figura2_sinais_tempo.png", fechar)


def plotar_volumes_individuais(
    history: dict[str, npt.NDArray[np.float64]], pasta_saida: Path, fechar: bool
) -> Path:
    """Plotar o volume de cada câmara cardíaca em subgráficos individuais."""
    tempo = history["time"]
    fig, axes = plt.subplots(2, 2, sharex=True, figsize=(12, 8))
    camaras = [
        (axes[0, 0], "V_LA", "Volume Átrio Esquerdo (V_LA)", "purple"),
        (axes[0, 1], "V_LV", "Volume Ventrículo Esquerdo (V_LV)", "blue"),
        (axes[1, 0], "V_RA", "Volume Átrio Direito (V_RA)", "darkorange"),
        (axes[1, 1], "V_RV", "Volume Ventrículo Direito (V_RV)", "green"),
    ]
    for ax, kv, titulo, cor in camaras:
        ax.plot(tempo, history[kv], color=cor, lw=1.6)
        ax.set(title=titulo, ylabel="Volume (mL)")
        ax.grid(True, linestyle=":", alpha=0.7)
    axes[1, 0].set_xlabel("Tempo (s)")
    axes[1, 1].set_xlabel("Tempo (s)")
    return _finalizar_figura(
        fig, pasta_saida, "figura3_volumes_individuais.png", fechar
    )


# ==============================================================================
# 6. EXECUÇÃO PRINCIPAL
# ==============================================================================


def main() -> None:
    """Executar a simulação completa, registrar métricas e gerar os gráficos."""
    setup_logging()
    t0 = time.perf_counter()
    PASTA_GRAFICOS.mkdir(parents=True, exist_ok=True)

    modelo = MeuModeloCardiovascular(outdir=PASTA_RESULTADOS, verbose=False)
    history = modelo.solve(
        num_beats=NUM_BATIMENTOS,
        dt=DT,
        dt_eval=DT_EVAL,
        method=METODO_INTEGRACAO,
        use_numba=USAR_NUMBA,
    )
    passos_batimento = int(round((1.0 / modelo.HR) / max(DT, DT_EVAL)))

    logger.info(
        "Modelo: %s | HR: %.2f Hz (%.0f bpm) | Estados: %d | Vars: %d | Desvio vol.: %.3e mL",
        type(modelo).__name__,
        modelo.HR,
        modelo.HR * 60.0,
        modelo.num_states,
        modelo.num_vars,
        modelo.verificar_conservacao_volume(history),
    )

    fechar = not EXIBIR_GRAFICOS
    plotar_pv_loops(history, passos_batimento, PASTA_GRAFICOS, fechar)
    plotar_sinais_tempo(history, PASTA_GRAFICOS, fechar)
    plotar_volumes_individuais(history, PASTA_GRAFICOS, fechar)

    logger.info(
        "Gráficos salvos em: %s | Tempo total: %.2f s.",
        PASTA_GRAFICOS.resolve(),
        time.perf_counter() - t0,
    )

    if EXIBIR_GRAFICOS:
        plt.show()
        plt.close("all")


if __name__ == "__main__":
    main()
