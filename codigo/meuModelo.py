import sys
import time
from pathlib import Path

# Permite encontrar a pasta "circulation" no diretório pai (Modelo Circulatorio)
RAIZ_PROJETO = Path(__file__).resolve().parent.parent
if str(RAIZ_PROJETO) not in sys.path:
    sys.path.insert(0, str(RAIZ_PROJETO))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from circulation.base import CirculationModel

# ==============================================================================
# CONFIGURAÇÕES GERAIS DA SIMULAÇÃO E SAÍDA
# ==============================================================================
PASTA_RESULTADOS = Path("../resultados_Meu_Modelo")
PASTA_GRAFICOS = Path("../graficos/Meu_Modelo")

NUM_BATIMENTOS = 10
DT = 1e-4
METODO_INTEGRACAO = "forward_euler"
DPI_SALVAMENTO = 300


# ==============================================================================
# DEFINIÇÃO DO MODELO CARDIOVASCULAR
# ==============================================================================


class MeuModeloCardiovascular(CirculationModel):
    """Modelo 0D de circulação fechada com 4 câmaras cardíacas, 4 válvulas e leitos sistêmico/pulmonar."""

    # --------------------------------------------------------------------------
    # 1. INICIALIZAÇÃO E CONFIGURAÇÃO DOS COMPONENTES
    # --------------------------------------------------------------------------

    def __init__(self, *args, **kwargs):
        """
        Propósito: Inicializar o modelo cardiovascular carregando parâmetros
        de válvulas, câmaras cardíacas e circuitos sistêmico/pulmonar.
        """
        super().__init__(*args, **kwargs)

        self._configurar_valvulas()
        self._configurar_camaras()
        self._configurar_circulacao()
        self._initialize()

    def _configurar_valvulas(self):
        """
        Propósito: Criar as funções de resistência variável (aberta/fechada)
        para as 4 válvulas cardíacas (MV, AV, TV e PV).
        """
        valves = self.parameters["valves"]
        self.R_MV = self._R(valves["MV"]["Rmin"], valves["MV"]["Rmax"])  # Mitral
        self.R_AV = self._R(valves["AV"]["Rmin"], valves["AV"]["Rmax"])  # Aórtica
        self.R_TV = self._R(valves["TV"]["Rmin"], valves["TV"]["Rmax"])  # Tricúspide
        self.R_PV = self._R(valves["PV"]["Rmin"], valves["PV"]["Rmax"])  # Pulmonar

    def _configurar_camaras(self):
        """
        Propósito: Configurar as curvas de elastância variável no tempo e os
        volumes mortos (V0) das 4 câmaras cardíacas (LA, LV, RA e RV).
        """
        ch = self.parameters["chambers"]

        # Funções de elastância E(t)
        self._E_LA = self.time_varying_elastance(**ch["LA"])
        self._E_LV = self.time_varying_elastance(**ch["LV"])
        self._E_RA = self.time_varying_elastance(**ch["RA"])
        self._E_RV = self.time_varying_elastance(**ch["RV"])

        # Volumes de referência sem estresse (V0)
        self.V0_LA = ch["LA"]["V0"]
        self.V0_LV = ch["LV"]["V0"]
        self.V0_RA = ch["RA"]["V0"]
        self.V0_RV = ch["RV"]["V0"]

    def _configurar_circulacao(self):
        """
        Propósito: Extrair capacitâncias (C), resistências (R) e inertâncias (L)
        dos leitos arterial e venoso nas circulações sistêmica e pulmonar.
        """
        sys_p = self.parameters["circulation"]["SYS"]
        pul_p = self.parameters["circulation"]["PUL"]

        # Complacências / Capacitâncias (C)
        self.C_AR_SYS = sys_p["C_AR"]
        self.C_VEN_SYS = sys_p["C_VEN"]
        self.C_AR_PUL = pul_p["C_AR"]
        self.C_VEN_PUL = pul_p["C_VEN"]

        # Resistências vasculares (R)
        self.R_AR_SYS = sys_p["R_AR"]
        self.R_VEN_SYS = sys_p["R_VEN"]
        self.R_AR_PUL = pul_p["R_AR"]
        self.R_VEN_PUL = pul_p["R_VEN"]

        # Inertâncias sanguíneas (L)
        self.L_AR_SYS = sys_p["L_AR"]
        self.L_VEN_SYS = sys_p["L_VEN"]
        self.L_AR_PUL = pul_p["L_AR"]
        self.L_VEN_PUL = pul_p["L_VEN"]

    # --------------------------------------------------------------------------
    # 2. PROPRIEDADES E DEFINIÇÕES PADRÃO DO MODELO
    # --------------------------------------------------------------------------

    @property
    def HR(self) -> float:
        """
        Propósito: Expor a frequência cardíaca (Heart Rate, em Hz) configurada
        nos parâmetros do modelo.
        """
        return self.parameters["HR"]

    @staticmethod
    def default_parameters() -> dict:
        """
        Propósito: Fornecer o conjunto padrão de parâmetros fisiológicos
        (frequência cardíaca, câmaras, válvulas e circulação) caso o usuário
        não informe valores customizados.
        """
        return {
            "HR": 1.25,
            "chambers": {
                "LA": {"EA": 0.07, "EB": 0.18, "TC": 0.17, "TR": 0.17, "tC": 0.9, "V0": 4.0},
                "LV": {"EA": 4.482, "EB": 0.170, "TC": 0.25, "TR": 0.40, "tC": 0.10, "V0": 42.0},
                "RA": {"EA": 0.06, "EB": 0.07, "TC": 0.17, "TR": 0.17, "tC": 0.9, "V0": 4.0},
                "RV": {"EA": 0.200, "EB": 0.029, "TC": 0.25, "TR": 0.40, "tC": 0.10, "V0": 16.0},
            },
            "valves": {
                "MV": {"Rmin": 0.0075, "Rmax": 75006.2},
                "AV": {"Rmin": 0.0075, "Rmax": 75006.2},
                "TV": {"Rmin": 0.0075, "Rmax": 75006.2},
                "PV": {"Rmin": 0.0075, "Rmax": 75006.2},
            },
            "circulation": {
                "SYS": {
                    "R_AR": 0.733,
                    "C_AR": 1.372,
                    "R_VEN": 0.32,
                    "C_VEN": 11.363,
                    "L_AR": 0.005,
                    "L_VEN": 0.0005,
                },
                "PUL": {
                    "R_AR": 0.046,
                    "C_AR": 20.0,
                    "R_VEN": 0.0015,
                    "C_VEN": 16.0,
                    "L_AR": 0.0005,
                    "L_VEN": 0.0005,
                },
            },
        }

    @staticmethod
    def default_initial_conditions() -> dict:
        """
        Propósito: Fornecer o vetor inicial padrão das 12 variáveis de estado
        (4 volumes cardíacos, 4 pressões vasculares e 4 fluxos vasculares) em t = 0.
        """
        return {
            # Volumes das câmaras (mL)
            "V_LA": 87.183,
            "V_LV": 118.520,
            "V_RA": 86.833,
            "V_RV": 166.177,
            # Pressões vasculares (mmHg)
            "p_AR_SYS": 87.675,
            "p_VEN_SYS": 35.898,
            "p_AR_PUL": 19.545,
            "p_VEN_PUL": 15.004,
            # Fluxos vasculares (mL/s)
            "Q_AR_SYS": 71.104,
            "Q_VEN_SYS": 94.039,
            "Q_AR_PUL": 94.084,
            "Q_VEN_PUL": 473.279,
        }

    @staticmethod
    def var_names() -> list[str]:
        """
        Propósito: Declarar os nomes das 9 variáveis auxiliares (pressões nas
        câmaras, fluxos valvulares e corrente externa) salvas no histórico a cada passo.
        """
        return [
            "p_LA", "p_LV", "p_RA", "p_RV",
            "Q_MV", "Q_AV", "Q_TV", "Q_PV",
            "I_ext",
        ]

    # --------------------------------------------------------------------------
    # 3. DINÂMICA DO SISTEMA (SISTEMA DE EDOs)
    # --------------------------------------------------------------------------

    def rhs(self, t: float, y):
        """
        Propósito: Avaliar o lado direito do sistema de EDOs (dy/dt = f(t, y))
        no instante t, atualizando as variáveis auxiliares e retornando as
        derivadas temporais dos volumes, pressões e fluxos.
        """
        # 1. Desempacotamento das 12 variáveis de estado
        V_LA, V_LV, V_RA, V_RV = y[0], y[1], y[2], y[3]
        p_AR_SYS, p_VEN_SYS, p_AR_PUL, p_VEN_PUL = y[4], y[5], y[6], y[7]
        Q_AR_SYS, Q_VEN_SYS, Q_AR_PUL, Q_VEN_PUL = y[8], y[9], y[10], y[11]

        # 2. Pressões instantâneas nas 4 câmaras: p(t) = E(t) * (V - V0)
        p_LA = self._E_LA(t) * (V_LA - self.V0_LA)
        p_LV = self._E_LV(t) * (V_LV - self.V0_LV)
        p_RA = self._E_RA(t) * (V_RA - self.V0_RA)
        p_RV = self._E_RV(t) * (V_RV - self.V0_RV)

        # 3. Fluxos através das 4 válvulas cardíacas
        Q_MV = self.flux_through_valve(p_LA, p_LV, self.R_MV)
        Q_AV = self.flux_through_valve(p_LV, p_AR_SYS, self.R_AV)
        Q_TV = self.flux_through_valve(p_RA, p_RV, self.R_TV)
        Q_PV = self.flux_through_valve(p_RV, p_AR_PUL, self.R_PV)

        I_ext = 0.0  # Injeção/remoção externa de fluxo (nula por padrão)

        # 4. Registro das variáveis auxiliares para histórico
        self.var[0] = p_LA
        self.var[1] = p_LV
        self.var[2] = p_RA
        self.var[3] = p_RV
        self.var[4] = Q_MV
        self.var[5] = Q_AV
        self.var[6] = Q_TV
        self.var[7] = Q_PV
        self.var[8] = I_ext

        # 5. Derivadas dos volumes cardíacos (dV/dt = Q_entrada - Q_saida)
        self.dy[0] = Q_VEN_PUL - Q_MV  # dV_LA/dt
        self.dy[1] = Q_MV - Q_AV       # dV_LV/dt
        self.dy[2] = Q_VEN_SYS - Q_TV  # dV_RA/dt
        self.dy[3] = Q_TV - Q_PV       # dV_RV/dt

        # 6. Derivadas das pressões vasculares (dp/dt = (Q_entrada - Q_saida) / C)
        self.dy[4] = (Q_AV - Q_AR_SYS) / self.C_AR_SYS                # dp_AR_SYS/dt
        self.dy[5] = (Q_AR_SYS - Q_VEN_SYS + I_ext) / self.C_VEN_SYS  # dp_VEN_SYS/dt
        self.dy[6] = (Q_PV - Q_AR_PUL) / self.C_AR_PUL                # dp_AR_PUL/dt
        self.dy[7] = (Q_AR_PUL - Q_VEN_PUL) / self.C_VEN_PUL          # dp_VEN_PUL/dt

        # 7. Derivadas dos fluxos vasculares (dQ/dt = -(R*Q + dp) / L)
        self.dy[8] = -((self.R_AR_SYS * Q_AR_SYS + p_VEN_SYS - p_AR_SYS) / self.L_AR_SYS)
        self.dy[9] = -((self.R_VEN_SYS * Q_VEN_SYS + p_RA - p_VEN_SYS) / self.L_VEN_SYS)
        self.dy[10] = -((self.R_AR_PUL * Q_AR_PUL + p_VEN_PUL - p_AR_PUL) / self.L_AR_PUL)
        self.dy[11] = -((self.R_VEN_PUL * Q_VEN_PUL + p_LA - p_VEN_PUL) / self.L_VEN_PUL)

        return self.dy


# ==============================================================================
# FUNÇÕES DE SIMULAÇÃO E VISUALIZAÇÃO DO MODELO
# ==============================================================================


def executar_simulacao() -> tuple[MeuModeloCardiovascular, dict, int]:
    """
    Propósito: Instanciar MeuModeloCardiovascular, executar a integração
    numérica e retornar o modelo, o histórico e os passos por batimento.
    """
    print("Iniciando a simulação do modelo cardiovascular...")
    modelo = MeuModeloCardiovascular(outdir=PASTA_RESULTADOS, verbose=False)
    history = modelo.solve(
        num_beats=NUM_BATIMENTOS,
        dt=DT,
        method=METODO_INTEGRACAO,
    )
    passos_por_batimento = int((1.0 / modelo.HR) / DT)
    return modelo, history, passos_por_batimento


# --- FIGURA 1: GRADE 2x2 (2 LINHAS x 2 COLUNAS) — LOOPS PRESSÃO-VOLUME ---
def plotar_figura1_pv_loops(
    history: dict,
    passos_por_batimento: int,
    pasta_saida: Path,
) -> Path:
    """
    Propósito: Gerar e salvar a Figura 1 em grade 2x2 com os loops
    Pressão-Volume das 4 câmaras cardíacas.
    """
    print("Gerando Figura 1: Loops Pressão-Volume (Grade 2x2)...")

    fig, axes = plt.subplots(nrows=2, ncols=2, figsize=(12, 9))

    # Mapeamento explícito de cada posição [linha, coluna] da grade 2x2
    grade_pv = [
        # [Linha 0, Coluna 0] -> Superior Esquerdo
        (axes[0, 0], history["V_LA"], history["p_LA"], "Átrio Esquerdo (LA)", "purple"),
        # [Linha 0, Coluna 1] -> Superior Direito
        (axes[0, 1], history["V_LV"], history["p_LV"], "Ventrículo Esquerdo (LV)", "blue"),
        # [Linha 1, Coluna 0] -> Inferior Esquerdo
        (axes[1, 0], history["V_RA"], history["p_RA"], "Átrio Direito (RA)", "darkorange"),
        # [Linha 1, Coluna 1] -> Inferior Direito
        (axes[1, 1], history["V_RV"], history["p_RV"], "Ventrículo Direito (RV)", "green"),
    ]

    for ax, vol, pres, titulo, cor in grade_pv:
        ax.plot(vol, pres, color=cor, alpha=0.25, label="Todos os batimentos")
        ax.plot(
            vol[-passos_por_batimento:],
            pres[-passos_por_batimento:],
            color=cor,
            lw=2,
            label="Último batimento",
        )
        ax.set_title(f"PV Loop - {titulo}")
        ax.set_xlabel("Volume (mL)")
        ax.set_ylabel("Pressão (mmHg)")
        ax.legend(loc="best", fontsize=8)
        ax.grid(True, linestyle=":", alpha=0.7)

    caminho = pasta_saida / "figura1_pv_loops.png"
    fig.tight_layout()
    fig.savefig(caminho, dpi=DPI_SALVAMENTO, bbox_inches="tight")
    plt.close(fig)
    return caminho


# --- FIGURA 2: GRADE 2x1 (2 LINHAS x 1 COLUNA) — PRESSÕES E VOLUMES NO TEMPO ---
def plotar_figura2_sinais_tempo(history: dict, pasta_saida: Path) -> Path:
    """
    Propósito: Gerar e salvar a Figura 2 em grade 2x1 comparando as pressões
    (painel superior) e os volumes das 4 câmaras (painel inferior) no tempo.
    """
    print("Gerando Figura 2: Pressões e Volumes no Tempo (Grade 2x1)...")

    tempo = history["time"]
    fig, axes = plt.subplots(nrows=2, ncols=1, sharex=True, figsize=(12, 9))

    # [Linha 0] -> Painel Superior: Pressões
    ax_pressoes = axes[0]
    curvas_pressao = [
        (history["p_LV"], "p_LV", "blue", "-"),
        (history["p_LA"], "p_LA", "purple", "-"),
        (history["p_RV"], "p_RV", "green", "-"),
        (history["p_RA"], "p_RA", "darkorange", "-"),
        (history["p_AR_SYS"], "p_AR_SYS", "red", "--"),
        (history["p_AR_PUL"], "p_AR_PUL", "teal", "--"),
    ]
    for sinal, label, cor, estilo in curvas_pressao:
        ax_pressoes.plot(tempo, sinal, label=label, color=cor, ls=estilo)

    ax_pressoes.set_title("Pressões ao Longo do Tempo")
    ax_pressoes.set_ylabel("Pressão (mmHg)")
    ax_pressoes.legend(loc="upper right", ncol=3)
    ax_pressoes.grid(True, linestyle=":", alpha=0.7)

    # [Linha 1] -> Painel Inferior: Volumes
    ax_volumes = axes[1]
    curvas_volume = [
        (history["V_LV"], "V_LV", "blue"),
        (history["V_LA"], "V_LA", "purple"),
        (history["V_RV"], "V_RV", "green"),
        (history["V_RA"], "V_RA", "darkorange"),
    ]
    for sinal, label, cor in curvas_volume:
        ax_volumes.plot(tempo, sinal, label=label, color=cor, lw=1.8)

    ax_volumes.set_title("Volumes das 4 Câmaras ao Longo do Tempo")
    ax_volumes.set_xlabel("Tempo (s)")
    ax_volumes.set_ylabel("Volume (mL)")
    ax_volumes.legend(loc="upper right", ncol=4)
    ax_volumes.grid(True, linestyle=":", alpha=0.7)

    caminho = pasta_saida / "figura2_sinais_tempo.png"
    fig.tight_layout()
    fig.savefig(caminho, dpi=DPI_SALVAMENTO, bbox_inches="tight")
    plt.close(fig)
    return caminho


# --- FIGURA 3: GRADE 2x2 (2 LINHAS x 2 COLUNAS) — VOLUMES INDIVIDUAIS NO TEMPO ---
def plotar_figura3_volumes_individuais(history: dict, pasta_saida: Path) -> Path:
    """
    Propósito: Gerar e salvar a Figura 3 em grade 2x2 exibindo a curva de
    volume individual de cada uma das 4 câmaras ao longo do tempo.
    """
    print("Gerando Figura 3: Volumes Individuais das 4 Câmaras (Grade 2x2)...")

    tempo = history["time"]
    fig, axes = plt.subplots(nrows=2, ncols=2, sharex=True, figsize=(12, 8))

    # Mapeamento explícito de cada posição [linha, coluna] da grade 2x2
    grade_volumes = [
        # [Linha 0, Coluna 0] -> Superior Esquerdo
        (axes[0, 0], history["V_LA"], "Volume Átrio Esquerdo (V_LA)", "purple"),
        # [Linha 0, Coluna 1] -> Superior Direito
        (axes[0, 1], history["V_LV"], "Volume Ventrículo Esquerdo (V_LV)", "blue"),
        # [Linha 1, Coluna 0] -> Inferior Esquerdo
        (axes[1, 0], history["V_RA"], "Volume Átrio Direito (V_RA)", "darkorange"),
        # [Linha 1, Coluna 1] -> Inferior Direito
        (axes[1, 1], history["V_RV"], "Volume Ventrículo Direito (V_RV)", "green"),
    ]

    for ax, vol, titulo, cor in grade_volumes:
        ax.plot(tempo, vol, color=cor, lw=1.6)
        ax.set_title(titulo)
        ax.set_ylabel("Volume (mL)")
        ax.grid(True, linestyle=":", alpha=0.7)

    # Rótulo do eixo X aplicado apenas na linha inferior da grade (Linha 1)
    axes[1, 0].set_xlabel("Tempo (s)")
    axes[1, 1].set_xlabel("Tempo (s)")

    caminho = pasta_saida / "figura3_volumes_individuais.png"
    fig.tight_layout()
    fig.savefig(caminho, dpi=DPI_SALVAMENTO, bbox_inches="tight")
    plt.close(fig)
    return caminho


# ==============================================================================
# PONTO DE ENTRADA (SIMULA E GERA OS GRÁFICOS DO PRÓPRIO MODELO)
# ==============================================================================


def main() -> None:
    """
    Propósito: Executar a simulação do MeuModeloCardiovascular, imprimir um
    resumo da execução no terminal e salvar os 3 gráficos na pasta de saída.
    """
    tempo_inicio = time.time()
    PASTA_GRAFICOS.mkdir(parents=True, exist_ok=True)

    modelo, history, passos_por_batimento = executar_simulacao()

    print(
        f"Modelo: {type(modelo).__name__} | HR: {modelo.HR} Hz "
        f"({modelo.HR * 60:.0f} bpm) | Estados: {modelo.num_states} | "
        f"Variáveis auxiliares: {modelo.num_vars}"
    )

    plotar_figura1_pv_loops(history, passos_por_batimento, PASTA_GRAFICOS)
    plotar_figura2_sinais_tempo(history, PASTA_GRAFICOS)
    plotar_figura3_volumes_individuais(history, PASTA_GRAFICOS)

    tempo_total = time.time() - tempo_inicio
    print(f"Sucesso! Gráficos gerados e salvos em: {PASTA_GRAFICOS.absolute()}")
    print(f"Tempo total de processamento: {tempo_total:.2f} segundos.")


if __name__ == "__main__":
    main()