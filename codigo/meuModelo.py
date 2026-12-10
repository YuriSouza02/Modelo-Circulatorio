from typing import Any

from numba import njit
import numpy as np
import numpy.typing as npt

from circulation.base import CirculationModel, pack_valve_params, valve_flux_nb
from circulation.time_varying_elastance import eval_blanco_packed, pack_blanco_params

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


# Modelo 0D de circulação fechada com 4 câmaras, 4 válvulas e leitos sistêmico e pulmonar.
class MeuModeloCardiovascular(CirculationModel):

    # Inicializa o modelo e pré-empacota os parâmetros numéricos para o kernel Numba.
    def __init__(
        self,
        parameters: dict[str, Any] | None = None,
        initial_state: dict[str, float] | None = None,
    ) -> None:
        super().__init__(parameters=parameters, initial_state=initial_state)
        self.sincronizar_parametros()

    # Converte o dicionário de parâmetros em vetores contíguos para os kernels Numba.
    def sincronizar_parametros(self) -> None:
        rr = 1.0 / self.HR
        ch = self.parameters["chambers"]
        valves = self.parameters["valves"]
        sys_p = self.parameters["circulation"]["SYS"]
        pul_p = self.parameters["circulation"]["PUL"]

        self._nb_rr = rr
        self._nb_ch_params = np.array(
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
            ]
        )
        self._nb_v0 = np.array(
            [ch[k]["V0"] for k in ("LA", "LV", "RA", "RV")], dtype=np.float64
        )
        self._nb_valve_params = np.array(
            [
                pack_valve_params(valves[k]["Rmin"], valves[k]["Rmax"])
                for k in ("MV", "AV", "TV", "PV")
            ]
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

    # Retorna a tupla de parâmetros empacotados repassados ao kernel rhs_nb.
    def _numba_params(self) -> tuple[Any, ...]:
        return (
            self._nb_rr,
            self._nb_ch_params,
            self._nb_v0,
            self._nb_valve_params,
            self._nb_circ_params,
        )

    # Calcula as derivadas das 12 variáveis de estado e pressões/fluxos auxiliares em Numba.
    @staticmethod
    @njit(cache=True)
    def rhs_nb(
        t: float,
        y: npt.NDArray[np.float64],
        dy: npt.NDArray[np.float64],
        var: npt.NDArray[np.float64],
        rr: float,
        ch_params: npt.NDArray[np.float64],
        v0: npt.NDArray[np.float64],
        valve_params: npt.NDArray[np.float64],
        circ_params: npt.NDArray[np.float64],
    ) -> None:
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

        var[0], var[1], var[2], var[3] = p_LA, p_LV, p_RA, p_RV
        var[4], var[5], var[6], var[7] = Q_MV, Q_AV, Q_TV, Q_PV

        dy[0] = Q_VEN_PUL - Q_MV
        dy[1] = Q_MV - Q_AV
        dy[2] = Q_VEN_SYS - Q_TV
        dy[3] = Q_TV - Q_PV

        dy[4] = (Q_AV - Q_AR_SYS) * circ_params[0]
        dy[5] = (Q_AR_SYS - Q_VEN_SYS) * circ_params[1]
        dy[6] = (Q_PV - Q_AR_PUL) * circ_params[2]
        dy[7] = (Q_AR_PUL - Q_VEN_PUL) * circ_params[3]

        dy[8] = -(circ_params[4] * Q_AR_SYS + p_VEN_SYS - p_AR_SYS) * circ_params[8]
        dy[9] = -(circ_params[5] * Q_VEN_SYS + p_RA - p_VEN_SYS) * circ_params[9]
        dy[10] = -(circ_params[6] * Q_AR_PUL + p_VEN_PUL - p_AR_PUL) * circ_params[10]
        dy[11] = -(circ_params[7] * Q_VEN_PUL + p_LA - p_VEN_PUL) * circ_params[11]

    # Retorna a frequência cardíaca configurada em Hz.
    @property
    def HR(self) -> float:
        return self.parameters["HR"]

    # Retorna o dicionário de parâmetros fisiológicos padrão.
    @staticmethod
    def default_parameters() -> dict[str, Any]:
        return PARAMETROS_PADRAO

    # Retorna uma cópia das condições iniciais padrão.
    @staticmethod
    def default_initial_conditions() -> dict[str, float]:
        return CONDICOES_INICIAIS_PADRAO.copy()

    # Lista os nomes das variáveis algébricas auxiliares.
    @staticmethod
    def var_names() -> list[str]:
        return ["p_LA", "p_LV", "p_RA", "p_RV", "Q_MV", "Q_AV", "Q_TV", "Q_PV"]