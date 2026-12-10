import logging
from pathlib import Path
import sys
import time
from typing import Literal

RAIZ_PROJETO = Path(__file__).resolve().parent.parent
if str(RAIZ_PROJETO) not in sys.path:
    sys.path.insert(0, str(RAIZ_PROJETO))

PASTA_RESULTADOS = RAIZ_PROJETO / "resultados"
PASTA_GRAFICOS = RAIZ_PROJETO / "graficos" / "Meu_Modelo"

NUM_BATIMENTOS = 10  # Ciclos cardíacos simulados (regime estacionário ~6+)
DT = 1e-4  # Passo de integração interna [s]
DT_EVAL = 1e-3  # Passo de amostragem salva [s] (use DT para resolução total)
METODO_INTEGRACAO: Literal["rk4", "euler"] = "rk4"

EXIBIR_GRAFICOS = False  # True: salva PNGs e abre janelas | False: apenas salva PNGs
DPI_SALVAMENTO = 300  # Resolução das imagens exportadas [DPI]

import matplotlib

if not EXIBIR_GRAFICOS:
    matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt

from circulation.log import setup_logging

try:
    from .meuModelo import MeuModeloCardiovascular
except ImportError:
    from meuModelo import MeuModeloCardiovascular

logger = logging.getLogger(__name__)


# Exporta o histórico de tempo, estados e variáveis auxiliares em arquivo CSV.
def salvar_resultados_csv(
    history: dict[str, npt.NDArray[np.float64]], caminho: Path
) -> None:
    colunas = ["time", *(k for k in history if k != "time")]
    dados = np.column_stack([history[k] for k in colunas])
    np.savetxt(caminho, dados, delimiter=",", header=",".join(colunas), comments="")


# Ajusta o layout, salva a figura em PNG e libera memória caso não seja exibida.
def _finalizar_figura(fig: plt.Figure, pasta_saida: Path, nome: str) -> None:
    fig.tight_layout()
    fig.savefig(pasta_saida / nome, dpi=DPI_SALVAMENTO, bbox_inches="tight")
    if not EXIBIR_GRAFICOS:
        plt.close(fig)


# Plota os diagramas Pressão-Volume (PV loops) das 4 câmaras cardíacas.
def plotar_pv_loops(
    history: dict[str, npt.NDArray[np.float64]],
    passos_batimento: int,
    pasta_saida: Path,
) -> None:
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
    _finalizar_figura(fig, pasta_saida, "figura1_pv_loops.png")


# Plota séries temporais comparativas das pressões e dos volumes das câmaras.
def plotar_sinais_tempo(
    history: dict[str, npt.NDArray[np.float64]], pasta_saida: Path
) -> None:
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

    _finalizar_figura(fig, pasta_saida, "figura2_sinais_tempo.png")


# Plota o volume de cada câmara cardíaca em subgráficos individuais.
def plotar_volumes_individuais(
    history: dict[str, npt.NDArray[np.float64]], pasta_saida: Path
) -> None:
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
    _finalizar_figura(fig, pasta_saida, "figura3_volumes_individuais.png")


# Executa a simulação, exporta os resultados em CSV e gera os gráficos.
def main() -> None:
    setup_logging()
    t0 = time.perf_counter()
    PASTA_RESULTADOS.mkdir(parents=True, exist_ok=True)
    PASTA_GRAFICOS.mkdir(parents=True, exist_ok=True)

    modelo = MeuModeloCardiovascular()
    history = modelo.solve(
        num_beats=NUM_BATIMENTOS,
        dt=DT,
        dt_eval=DT_EVAL,
        method=METODO_INTEGRACAO,
    )
    passos_batimento = round((1.0 / modelo.HR) / max(DT, DT_EVAL))

    arquivo_csv = PASTA_RESULTADOS / "resultados_meu_modelo.csv"
    salvar_resultados_csv(history, arquivo_csv)

    logger.info(
        "Modelo: %s | HR: %.2f Hz (%.0f bpm) | Estados: %d | Vars: %d",
        type(modelo).__name__,
        modelo.HR,
        modelo.HR * 60.0,
        modelo.num_states,
        modelo.num_vars,
    )

    plotar_pv_loops(history, passos_batimento, PASTA_GRAFICOS)
    plotar_sinais_tempo(history, PASTA_GRAFICOS)
    plotar_volumes_individuais(history, PASTA_GRAFICOS)

    logger.info(
        "Resultados em: %s | Gráficos em: %s | Tempo total: %.2f s.",
        arquivo_csv.resolve(),
        PASTA_GRAFICOS.resolve(),
        time.perf_counter() - t0,
    )


if __name__ == "__main__":
    main()