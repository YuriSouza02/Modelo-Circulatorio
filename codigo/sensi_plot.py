from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from meuModelo import MeuModeloCardiovascular
from plot_Paciente import gerar_grafico_volume
from sensi_solver import integrar_completo_rk4

# ==============================================================================
# CONFIGURAÇÕES DE PLOTAGEM (MODO INDEPENDENTE E INTEGRADO)
# ==============================================================================
PACIENTES: list[str] | None = None  # Ex.: ["C"] ou None para plotar todos em resultados/

DATA_DIR = ROOT / "data"
GRAF_DIR = ROOT / "graficos" / "paciente"
RES_DIR = ROOT / "resultados"

DPI_GRAFICOS = 500


def _salvar_fig(fig: plt.Figure, pasta: Path, nome_arquivo: str, dpi: int = DPI_GRAFICOS) -> Path:
    """Salvar figura em alta resolução e liberar memória."""
    caminho = pasta / nome_arquivo
    fig.tight_layout()
    fig.savefig(caminho, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return caminho


def plot_ajuste(
    tp: np.ndarray, vp: np.ndarray, t_mod: np.ndarray, V_mod: np.ndarray,
    hr: float, t_shift: float, erro_l2: float, rmse: float, nome: str, pasta: Path,
    num_beats: int = 10, corte_ini: float = 0.0, corte_fim: float = 0.35, dpi: int = DPI_GRAFICOS,
) -> Path:
    """Plotar a curva V_LV calibrada sobreposta aos dados filtrados do paciente."""
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(t_mod, V_mod, lw=1.5, color="tab:red", label=f"Modelo V_LV (L2={erro_l2:.2f} | RMSE={rmse:.2f} mL)")

    beat = 1.0 / hr
    t_pac = (num_beats - 1) * beat + tp + t_shift * beat
    if t_pac[-1] > num_beats * beat:
        t_pac -= beat

    ax.plot(t_pac, vp, lw=2.5, color="black", ls="--", label=f"Dados Paciente (corte {corte_ini*100:.0f}%/{corte_fim*100:.0f}%)")
    ax.set(xlabel="Tempo (s)", ylabel="Volume do VE (mL)", title=f"Paciente {nome} - Ajuste da Curva V_LV")
    ax.grid(ls=":", alpha=0.6)
    ax.legend()
    return _salvar_fig(fig, pasta, f"ajuste_otimizado_paciente_{nome}.png", dpi=dpi)


def plot_barras_sobol(
    vals: np.ndarray, conf: np.ndarray, nomes: list[str], nome: str, pasta: Path,
    fname: str, xlabel: str, n_sobol: int = 256, dpi: int = DPI_GRAFICOS,
) -> Path:
    """Gerar gráfico de barras horizontais ordenado dos índices de Sobol."""
    n = len(vals)
    ordem = np.argsort(vals)[::-1]
    fig, ax = plt.subplots(figsize=(12, max(6, n * 0.22)))
    ax.barh(
        range(n), vals[ordem], xerr=conf[ordem], color=plt.cm.viridis(np.linspace(0, 1, n)),
        ecolor="black", capsize=2, error_kw={"lw": 0.8, "alpha": 0.7},
    )
    ax.set_yticks(range(n))
    ax.set_yticklabels([nomes[i] for i in ordem], fontsize=7)
    ax.invert_yaxis()
    ax.set(xlabel=xlabel, title=f"Influência sobre o Erro (Sobol N={n_sobol}) - Paciente {nome}")
    ax.grid(axis="x", ls=":", alpha=0.6)
    return _salvar_fig(fig, pasta, fname, dpi=dpi)


def gerar_graficos_paciente(
    dados: dict[str, Any], tp: np.ndarray, vp: np.ndarray, t_mod: np.ndarray, V_mod: np.ndarray,
    hr: float, t_shift: float, erro: float, rmse: float, nomes_sobol: list[str], Si: dict[str, np.ndarray],
    nome: str, num_beats: int = 10, corte_ini: float = 0.0, corte_fim: float = 0.35,
    n_sobol: int = 256, pasta_graf: Path | None = None, dpi: int = DPI_GRAFICOS,
) -> dict[str, Path]:
    """Gerar e salvar todos os gráficos de ajuste, sensibilidade (Sobol) e volume bruto."""
    destino = pasta_graf if pasta_graf is not None else (GRAF_DIR / nome)
    destino.mkdir(parents=True, exist_ok=True)

    arq_ajuste = plot_ajuste(
        tp, vp, t_mod, V_mod, hr, t_shift, erro, rmse, nome, destino,
        num_beats=num_beats, corte_ini=corte_ini, corte_fim=corte_fim, dpi=dpi,
    )
    metricas = [("S1", "S1 (Efeito Principal ± IC 95%)"), ("ST", "ST (Efeito Total ± IC 95%)")]
    arqs_sobol = {
        k: plot_barras_sobol(
            Si[k], Si[f"{k}_conf"], nomes_sobol, nome, destino,
            f"sobol_otimizado_paciente_{nome}_{k}.png", rotulo, n_sobol=n_sobol, dpi=dpi,
        )
        for k, rotulo in metricas
    }
    arq_pac = gerar_grafico_volume(dados if "id" in dados else {**dados, "id": nome}, pasta_saida=destino)

    print(f"\nSaídas em {destino}: {arq_pac.name}, {arq_ajuste.name}, sobol (*_S1.png, *_ST.png)")
    return {"volume": arq_pac, "ajuste": arq_ajuste, **arqs_sobol}


def plotar_de_resultados(nome: str, dpi: int = DPI_GRAFICOS) -> dict[str, Path]:
    """Carregar resultados salvos em resultados/ e data/ para gerar os gráficos de um paciente."""
    arq_json, arq_csv = RES_DIR / f"calibracao_paciente_{nome}.json", RES_DIR / f"sobol_paciente_{nome}.csv"
    if not arq_json.is_file() or not arq_csv.is_file():
        raise FileNotFoundError(f"Resultados ausentes para o paciente '{nome}' em {RES_DIR}.")

    resumo = json.loads(arq_json.read_text(encoding="utf-8"))
    arq_dados = DATA_DIR / resumo.get("arquivo_dados", f"paciente_{nome}.json")
    if not arq_dados.is_file():
        raise FileNotFoundError(f"Arquivo clínico não encontrado: {arq_dados}")

    dados = json.loads(arq_dados.read_text(encoding="utf-8"))
    tp_bruto, vp_bruto = np.array(dados["volume_t"], dtype=np.float64), np.array(dados["volume"], dtype=np.float64)

    corte_ini, corte_fim = float(resumo["corte_inicio_dados"]), float(resumo["corte_fim_dados"])
    n = len(tp_bruto)
    tp, vp = tp_bruto[int(round(n * corte_ini)) : n - int(round(n * corte_fim))], vp_bruto[int(round(n * corte_ini)) : n - int(round(n * corte_fim))]

    hr, t_shift, vol_scale = float(resumo["HR_Hz"]), float(resumo["t_shift"]), float(resumo["vol_scale"])
    num_beats, dt = int(resumo.get("NUM_BEATS", 10)), float(resumo.get("DT", 0.001))

    x_opt = np.array(list(resumo["parametros_otimos"].values()), dtype=np.float64)
    ic_vec = np.array(list(MeuModeloCardiovascular.default_initial_conditions().values()), dtype=np.float64)
    t_mod, V_mod = integrar_completo_rk4(ic_vec * vol_scale, x_opt, hr, num_beats, dt)

    with open(arq_csv, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    nomes_sobol = [r["parametro"] for r in rows]
    Si = {k: np.array([float(r[k]) for r in rows], dtype=np.float64) for k in ("S1", "S1_conf", "ST", "ST_conf")}

    return gerar_graficos_paciente(
        dados=dados, tp=tp, vp=vp, t_mod=t_mod, V_mod=V_mod, hr=hr, t_shift=t_shift,
        erro=float(resumo["erro_L2"]), rmse=float(resumo["RMSE_mL"]),
        nomes_sobol=nomes_sobol, Si=Si, nome=nome, num_beats=num_beats,
        corte_ini=corte_ini, corte_fim=corte_fim, n_sobol=int(resumo.get("N_SOBOL", 256)), dpi=dpi,
    )


def main() -> None:
    """Regerar gráficos a partir dos arquivos já salvos em resultados/."""
    nomes = PACIENTES if PACIENTES is not None else sorted(p.stem.removeprefix("calibracao_paciente_") for p in RES_DIR.glob("calibracao_paciente_*.json"))
    if not nomes:
        raise FileNotFoundError(f"Nenhum resultado encontrado em {RES_DIR}.")
    for nome in nomes:
        plotar_de_resultados(nome)


if __name__ == "__main__":
    main()