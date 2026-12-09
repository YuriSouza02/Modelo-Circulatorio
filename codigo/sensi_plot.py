from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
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
LIMIAR_VARIACAO_PCT = 1.0  # Variação percentual absoluta mínima (|Δ%|) exibida no gráfico


def _parametros_padrao_dict() -> dict[str, float]:
    """Extrair dicionário {nome_parametro: valor_original} do modelo padrão."""
    p = MeuModeloCardiovascular.default_parameters()
    grupos = [
        ("chambers", ("LA", "LV", "RA", "RV"), ("EA", "EB", "TC", "TR", "tC", "V0")),
        ("valves", ("MV", "AV", "TV", "PV"), ("Rmin", "Rmax")),
        ("circulation", ("SYS", "PUL"), ("R_AR", "C_AR", "R_VEN", "C_VEN", "L_AR", "L_VEN")),
    ]
    return {f"{g}.{s}.{k}": float(p[g][s][k]) for g, subs, keys in grupos for s in subs for k in keys}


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


def plot_variacao_parametros(
    parametros_otimos: dict[str, float], nome: str, pasta: Path,
    limiar_pct: float = LIMIAR_VARIACAO_PCT, dpi: int = DPI_GRAFICOS,
) -> Path:
    """Plotar barras horizontais divergentes das variáveis com |Δ%| superior ao limiar."""
    originais = _parametros_padrao_dict()
    itens: list[tuple[str, float, float, float]] = []
    for param, v_opt in parametros_otimos.items():
        v_orig = originais.get(param, 0.0)
        if v_orig > 0.0:
            pct = ((v_opt - v_orig) / v_orig) * 100.0
            if abs(pct) > limiar_pct:
                itens.append((param, pct, v_orig, v_opt))

    itens.sort(key=lambda x: abs(x[1]), reverse=True)

    n = len(itens)
    fig, ax = plt.subplots(figsize=(11.5, max(4.5, n * 0.48)))

    if n == 0:
        ax.text(
            0.5, 0.5, f"Nenhuma variável apresentou variação superior a ±{limiar_pct:.1f}% após o ajuste.",
            ha="center", va="center", fontsize=11, transform=ax.transAxes,
        )
        ax.set_axis_off()
    else:
        pcts = np.array([it[1] for it in itens], dtype=np.float64)
        cores = ["tab:red" if p >= 0.0 else "tab:blue" for p in pcts]
        barras = ax.barh(range(n), pcts, color=cores, edgecolor="black", linewidth=0.7, alpha=0.88)

        left_bound = min(0.0, float(np.min(pcts)), -limiar_pct)
        right_bound = max(0.0, float(np.max(pcts)), limiar_pct)
        span = max(right_bound - left_bound, 1e-6)
        margem = span * 0.02

        x_min = left_bound - (span * 0.38 if np.any(pcts < 0.0) else span * 0.06)
        x_max = right_bound + (span * 0.38 if np.any(pcts > 0.0) else span * 0.06)
        ax.set_xlim(x_min, x_max)

        for bar, (_, pct, v_orig, v_opt) in zip(barras, itens):
            y_centro = bar.get_y() + bar.get_height() / 2.0
            rotulo = f"{pct:+.1f}% ({v_orig:.3g} → {v_opt:.3g})"
            if pct >= 0.0:
                ax.text(bar.get_width() + margem, y_centro, rotulo, va="center", ha="left", fontsize=8)
            else:
                ax.text(bar.get_width() - margem, y_centro, rotulo, va="center", ha="right", fontsize=8)

        ax.axvline(0.0, color="black", lw=0.9)
        ax.axvline(limiar_pct, color="dimgray", ls="--", lw=1.0)
        ax.axvline(-limiar_pct, color="dimgray", ls="--", lw=1.0)

        ax.set_yticks(range(n))
        ax.set_yticklabels([it[0] for it in itens], fontsize=8.5)
        ax.invert_yaxis()
        ax.set_xlabel("Variação Percentual em Relação ao Valor Original (%)")
        ax.grid(axis="x", ls=":", alpha=0.6)

        legenda = [
            Patch(facecolor="tab:red", edgecolor="black", alpha=0.88, label="Aumento (> 0%)"),
            Patch(facecolor="tab:blue", edgecolor="black", alpha=0.88, label="Redução (< 0%)"),
            Line2D([0], [0], color="dimgray", ls="--", lw=1.0, label=f"Limiar (±{limiar_pct:.1f}%)"),
        ]
        ax.legend(handles=legenda, loc="lower right", fontsize=8.5)

    ax.set_title(f"Variação Percentual dos Parâmetros (|Δ%| > {limiar_pct:.1f}%) - Paciente {nome}")
    return _salvar_fig(fig, pasta, f"variacao_parametros_paciente_{nome}.png", dpi=dpi)


def gerar_graficos_paciente(
    dados: dict[str, Any], tp: np.ndarray, vp: np.ndarray, t_mod: np.ndarray, V_mod: np.ndarray,
    hr: float, t_shift: float, erro: float, rmse: float, nomes_sobol: list[str], Si: dict[str, np.ndarray],
    nome: str, parametros_otimos: dict[str, float] | None = None,
    limiar_variacao_pct: float = LIMIAR_VARIACAO_PCT, num_beats: int = 10,
    corte_ini: float = 0.0, corte_fim: float = 0.35, n_sobol: int = 256,
    pasta_graf: Path | None = None, dpi: int = DPI_GRAFICOS,
) -> dict[str, Path]:
    """Gerar e salvar todos os gráficos de ajuste, Sobol, variação percentual e volume bruto."""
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

    saidas: dict[str, Path] = {"volume": arq_pac, "ajuste": arq_ajuste, **arqs_sobol}
    if parametros_otimos is None and (RES_DIR / f"calibracao_paciente_{nome}.json").is_file():
        resumo = json.loads((RES_DIR / f"calibracao_paciente_{nome}.json").read_text(encoding="utf-8"))
        parametros_otimos = resumo.get("parametros_otimos")

    if parametros_otimos is not None:
        arq_var = plot_variacao_parametros(parametros_otimos, nome, destino, limiar_pct=limiar_variacao_pct, dpi=dpi)
        saidas["variacao"] = arq_var
        extra_msg = f", {arq_var.name}"
    else:
        extra_msg = ""

    print(f"\nSaídas em {destino}: {arq_pac.name}, {arq_ajuste.name}, sobol (*_S1.png, *_ST.png){extra_msg}")
    return saidas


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

    parametros_otimos = resumo["parametros_otimos"]
    x_opt = np.array(list(parametros_otimos.values()), dtype=np.float64)
    ic_vec = np.array(list(MeuModeloCardiovascular.default_initial_conditions().values()), dtype=np.float64)
    t_mod, V_mod = integrar_completo_rk4(ic_vec * vol_scale, x_opt, hr, num_beats, dt)

    with open(arq_csv, "r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    nomes_sobol = [r["parametro"] for r in rows]
    Si = {k: np.array([float(r[k]) for r in rows], dtype=np.float64) for k in ("S1", "S1_conf", "ST", "ST_conf")}

    limiar = float(resumo.get("limiar_variacao_pct", resumo.get("limiar_aumento_pct", LIMIAR_VARIACAO_PCT)))
    return gerar_graficos_paciente(
        dados=dados, tp=tp, vp=vp, t_mod=t_mod, V_mod=V_mod, hr=hr, t_shift=t_shift,
        erro=float(resumo["erro_L2"]), rmse=float(resumo["RMSE_mL"]),
        nomes_sobol=nomes_sobol, Si=Si, nome=nome, parametros_otimos=parametros_otimos,
        limiar_variacao_pct=limiar, num_beats=num_beats, corte_ini=corte_ini, corte_fim=corte_fim,
        n_sobol=int(resumo.get("N_SOBOL", 256)), dpi=dpi,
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