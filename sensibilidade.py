from __future__ import annotations

import csv
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from SALib.analyze import sobol as sobol_analyze
from SALib.sample import sobol as sobol_sample
from scipy.optimize import differential_evolution, least_squares

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from codigo.meuModelo import MeuModeloCardiovascular
from codigo.plot_Paciente import gerar_grafico_volume
from codigo.solver import (
    avaliar_lote_de_rk4,
    avaliar_lote_sobol_rk4,
    calcular_residuos_rk4,
    integrar_completo_rk4,
)

# ==============================================================================
# 1. PAINEL DE REGÊNCIA GERAL (PACIENTES, FILTRAGEM, SIMULAÇÃO E SAÍDAS)
# ==============================================================================
PACIENTES: list[str] | None = ["C"]  # Lista de IDs (ex.: ["A", "B"]) ou None para ler todos em data/

DATA_DIR = ROOT / "data"
GRAF_DIR = ROOT / "graficos" / "paciente"  # Saída: graficos/paciente/<nome>/
RES_DIR = ROOT / "resultados"

CORTE_INICIO_DADOS = 0.10  # Fração descartada no início da medição (0.10 = 10%)
CORTE_FIM_DADOS = 0.10     # Fração descartada no fim da medição (0.10 = 10%)

NUM_BEATS = 10             # Ciclos cardíacos simulados para atingir regime estacionário
DT = 0.001                 # Passo de integração RK4 [s]
SEED = 42                  # Semente para reprodutibilidade (DE e Sobol)
DPI_GRAFICOS = 300         # Resolução dos gráficos exportados
TOP_N_SOBOL = 10           # Quantidade de parâmetros exibidos no ranking do terminal

# ==============================================================================
# 2. PAINEL DE OTIMIZAÇÃO E ANÁLISE DE SENSIBILIDADE
# ==============================================================================
# Parâmetros fisiológicos calibrados: ("caminho.parametro", fator_min, fator_max)
PARAMETROS_ATIVOS: list[tuple[str, float, float]] = [
    ("chambers.LV.EA", 0.25, 1.50), ("chambers.LV.EB", 0.30, 2.50),
    ("chambers.LV.TC", 0.60, 1.40), ("chambers.LV.TR", 0.60, 1.40),
    ("chambers.LV.V0", 0.50, 2.20),
    ("chambers.LA.EA", 0.40, 2.00), ("chambers.LA.EB", 0.40, 2.00),
    ("chambers.LA.V0", 0.50, 2.00),
    ("chambers.RV.EA", 0.50, 1.80), ("chambers.RV.V0", 0.50, 1.80),
    ("circulation.SYS.R_AR", 0.50, 1.80), ("circulation.SYS.C_AR", 0.50, 1.80),
    ("circulation.SYS.R_VEN", 0.50, 1.80), ("circulation.SYS.C_VEN", 0.50, 1.80),
]

T_SHIFT_BOUNDS, T_SHIFT_BOUNDS_TRF, T_SHIFT_INICIAL = (0.0, 1.0), (-0.5, 1.5), 0.15
VOL_SCALE_BOUNDS, VOL_SCALE_INICIAL = (0.75, 1.45), 1.15

CONFIG_DE: dict[str, Any] = {
    "strategy": "currenttobest1bin", "maxiter": 80, "popsize": 10,
    "tol": 1e-4, "updating": "deferred", "vectorized": True, "polish": False, "disp": True,
}
CONFIG_TRF: dict[str, Any] = {
    "method": "trf", "x_scale": "jac", "ftol": 1e-6, "xtol": 1e-6, "max_nfev": 150,
}

VAR_SOBOL = 0.10             # Perturbação relativa (+-10%) em torno do ponto ótimo
N_SOBOL = 256                # Amostras base (total de simulações = N_SOBOL * (D_ativo + 2))
SOBOL_SEGUNDA_ORDEM = False  # True calcula índices de 2ª ordem (S2)


# --- 3. Estrutura de Parâmetros e Pré-processamento ---

def param_structure() -> tuple[list[str], np.ndarray, np.ndarray]:
    """Extrair nomes, valores padrão dos 44 parâmetros e vetor de condições iniciais."""
    p = MeuModeloCardiovascular.default_parameters()
    grupos = [
        ("chambers", ("LA", "LV", "RA", "RV"), ("EA", "EB", "TC", "TR", "tC", "V0")),
        ("valves", ("MV", "AV", "TV", "PV"), ("Rmin", "Rmax")),
        ("circulation", ("SYS", "PUL"), ("R_AR", "C_AR", "R_VEN", "C_VEN", "L_AR", "L_VEN")),
    ]
    pares = [(f"{g}.{s}.{k}", p[g][s][k]) for g, subs, keys in grupos for s in subs for k in keys]
    ic = np.array(list(MeuModeloCardiovascular.default_initial_conditions().values()), dtype=np.float64)
    return [n for n, _ in pares], np.array([v for _, v in pares], dtype=np.float64), ic


NAMES, VALS_DEFAULT, IC_DEFAULT_VEC = param_structure()
NAME_TO_IDX = {name: i for i, name in enumerate(NAMES)}
IDX_ATIVOS = np.array([NAME_TO_IDX[nome] for nome, _, _ in PARAMETROS_ATIVOS], dtype=np.int64)


def montar_vetor_completo(x_otim: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Reconstruir os 44 parâmetros completos, t_shift e vol_scale a partir do vetor otimizado."""
    x_full = VALS_DEFAULT.copy()
    x_full[IDX_ATIVOS] = x_otim[:-2]
    return x_full, float(x_otim[-2]), float(x_otim[-1])


def filtrar_dados_paciente(
    tp: np.ndarray, vp: np.ndarray, corte_ini: float, corte_fim: float
) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Descartar as frações inicial e final das medições clínicas do paciente."""
    if not (0.0 <= corte_ini < 1.0 and 0.0 <= corte_fim < 1.0) or (corte_ini + corte_fim >= 1.0):
        raise ValueError("Percentuais de corte devem estar em [0, 1) e somar menos que 1.0.")
    n = len(tp)
    i0, i1 = int(round(n * corte_ini)), n - int(round(n * corte_fim))
    if i1 - i0 < 2:
        raise ValueError(f"Pontos insuficientes após recorte ({i0}:{i1} de {n}).")
    return tp[i0:i1], vp[i0:i1], i0, i1


# --- 4. Calibração (DE + TRF) e Sensibilidade de Sobol ---

def calibrar_paciente(
    tp: np.ndarray, vp: np.ndarray, hr: float
) -> tuple[np.ndarray, float, float, float, float]:
    """Ajustar a curva V_LV do modelo ao paciente via Evolução Diferencial e TRF."""
    bounds = [
        (VALS_DEFAULT[NAME_TO_IDX[n]] * f_min, VALS_DEFAULT[NAME_TO_IDX[n]] * f_max)
        for n, f_min, f_max in PARAMETROS_ATIVOS
    ] + [T_SHIFT_BOUNDS, VOL_SCALE_BOUNDS]
    x0 = np.array(
        [VALS_DEFAULT[NAME_TO_IDX[n]] for n, _, _ in PARAMETROS_ATIVOS] + [T_SHIFT_INICIAL, VOL_SCALE_INICIAL],
        dtype=np.float64,
    )

    avaliar_lote_de_rk4(x0[:, None], VALS_DEFAULT, IDX_ATIVOS, IC_DEFAULT_VEC, tp, vp, hr, NUM_BEATS, DT)

    print("\n1A. Ajuste Global (Evolução Diferencial)...")
    t0 = time.perf_counter()
    res_de = differential_evolution(
        lambda pop: avaliar_lote_de_rk4(
            np.ascontiguousarray(pop, dtype=np.float64),
            VALS_DEFAULT, IDX_ATIVOS, IC_DEFAULT_VEC, tp, vp, hr, NUM_BEATS, DT,
        ),
        bounds=bounds, x0=x0, seed=SEED, **CONFIG_DE,
    )
    print(f"DE concluída em {time.perf_counter() - t0:.2f}s | Erro L2 = {res_de.fun:.4f}")

    print("\n1B. Refinamento Local (Trust Region Reflective)...")
    t_ref = time.perf_counter()

    def residuos_local(x_otim: np.ndarray) -> np.ndarray:
        x_full, t_shift, vol_scale = montar_vetor_completo(x_otim)
        return calcular_residuos_rk4(x_full, IC_DEFAULT_VEC, tp, vp, hr, t_shift, vol_scale, NUM_BEATS, DT)[0]

    lb = np.array([b[0] for b in bounds], dtype=np.float64)
    ub = np.array([b[1] for b in bounds], dtype=np.float64)
    lb[-2], ub[-2] = T_SHIFT_BOUNDS_TRF

    res_lsq = least_squares(residuos_local, x0=res_de.x, bounds=(lb, ub), **CONFIG_TRF)
    x_best = (res_lsq.x if np.linalg.norm(res_lsq.fun) < res_de.fun else res_de.x).copy()
    x_best[-2] %= 1.0

    x_opt_full, t_shift_opt, vol_scale_opt = montar_vetor_completo(x_best)
    erro_opt = float(np.linalg.norm(residuos_local(x_best)))
    rmse_opt = erro_opt / np.sqrt(len(vp))

    print(f"Refinamento em {time.perf_counter() - t_ref:.2f}s | L2: {erro_opt:.4f} | RMSE: {rmse_opt:.2f} mL")
    print(f"Fase ótima (t_shift): {t_shift_opt:.3f} | Escala volêmica: {vol_scale_opt:.3f}x")
    return x_opt_full, t_shift_opt, vol_scale_opt, erro_opt, rmse_opt


def executar_sobol(
    x_opt_full: np.ndarray, tp: np.ndarray, vp: np.ndarray,
    hr: float, t_shift_opt: float, vol_scale_opt: float,
) -> tuple[list[str], dict[str, Any]]:
    """Quantificar a influência de cada variável não nula sobre o erro L2."""
    print(f"\n3. Análise de Sobol (+-{VAR_SOBOL * 100:.0f}%, N={N_SOBOL}) sobre o erro...")
    idx_sobol = np.where(x_opt_full > 0.0)[0]
    nomes_sobol = [NAMES[i] for i in idx_sobol]
    x_base = x_opt_full[idx_sobol]

    problem = {
        "num_vars": len(idx_sobol),
        "names": nomes_sobol,
        "bounds": np.column_stack([x_base * (1.0 - VAR_SOBOL), x_base * (1.0 + VAR_SOBOL)]).tolist(),
    }
    amostras = sobol_sample.sample(problem, N_SOBOL, calc_second_order=SOBOL_SEGUNDA_ORDEM, seed=SEED)
    param_values = np.tile(x_opt_full, (amostras.shape[0], 1))
    param_values[:, idx_sobol] = amostras

    t1 = time.perf_counter()
    Y = avaliar_lote_sobol_rk4(
        np.ascontiguousarray(param_values, dtype=np.float64),
        IC_DEFAULT_VEC, tp, vp, hr, t_shift_opt, vol_scale_opt, NUM_BEATS, DT,
    )
    n_nans = int(np.isnan(Y).sum())
    print(f"  {len(Y)} simulações em {time.perf_counter() - t1:.2f}s | Divergências: {n_nans}")
    if n_nans == len(Y):
        raise RuntimeError("Todas as simulações de Sobol divergiram numericamente.")
    if n_nans > 0:
        Y = np.where(np.isnan(Y), np.nanmedian(Y), Y)

    return nomes_sobol, sobol_analyze.analyze(
        problem, Y, print_to_console=False, calc_second_order=SOBOL_SEGUNDA_ORDEM, seed=SEED
    )


# --- 5. Visualização e Exportação ---

def _salvar_fig(fig: plt.Figure, pasta: Path, nome_arquivo: str) -> Path:
    """Salvar figura em alta resolução e liberar memória."""
    caminho = pasta / nome_arquivo
    fig.tight_layout()
    fig.savefig(caminho, dpi=DPI_GRAFICOS, bbox_inches="tight")
    plt.close(fig)
    return caminho


def plot_ajuste(
    tp: np.ndarray, vp: np.ndarray, t_mod: np.ndarray, V_mod: np.ndarray,
    hr: float, t_shift: float, erro_l2: float, rmse: float, nome: str, pasta: Path,
) -> Path:
    """Plotar a curva V_LV calibrada sobreposta aos dados filtrados do paciente."""
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(t_mod, V_mod, lw=1.5, color="tab:red", label=f"Modelo V_LV (L2={erro_l2:.2f} | RMSE={rmse:.2f} mL)")

    beat = 1.0 / hr
    t_pac = (NUM_BEATS - 1) * beat + tp + t_shift * beat
    if t_pac[-1] > NUM_BEATS * beat:
        t_pac -= beat

    ax.plot(
        t_pac, vp, lw=2.5, color="black", ls="--",
        label=f"Dados Paciente (corte {CORTE_INICIO_DADOS*100:.0f}%/{CORTE_FIM_DADOS*100:.0f}%)",
    )
    ax.set(xlabel="Tempo (s)", ylabel="Volume do VE (mL)", title=f"Paciente {nome} - Ajuste da Curva V_LV")
    ax.grid(ls=":", alpha=0.6)
    ax.legend()
    return _salvar_fig(fig, pasta, f"ajuste_otimizado_paciente_{nome}.png")


def plot_barras_sobol(
    vals: np.ndarray, conf: np.ndarray, nomes: list[str], nome: str, pasta: Path, fname: str, xlabel: str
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
    ax.set(xlabel=xlabel, title=f"Influência sobre o Erro (Sobol N={N_SOBOL}) - Paciente {nome}")
    ax.grid(axis="x", ls=":", alpha=0.6)
    return _salvar_fig(fig, pasta, fname)


def salvar_resultados(
    nome: str, hr: float, x_opt_full: np.ndarray, t_shift: float, vol_scale: float,
    erro_l2: float, rmse: float, n_total: int, n_usados: int, nomes_sobol: list[str], Si: dict[str, Any],
) -> tuple[Path, Path]:
    """Exportar parâmetros calibrados em JSON e ranking de Sobol em CSV."""
    arq_json = RES_DIR / f"calibracao_paciente_{nome}.json"
    resumo = {
        "paciente_id": nome, "HR_Hz": hr, "erro_L2": erro_l2, "RMSE_mL": rmse,
        "t_shift": t_shift, "vol_scale": vol_scale,
        "corte_inicio_dados": CORTE_INICIO_DADOS, "corte_fim_dados": CORTE_FIM_DADOS,
        "pontos_totais": n_total, "pontos_utilizados": n_usados,
        "parametros_otimos": dict(zip(NAMES, x_opt_full.tolist())),
    }
    arq_json.write_text(json.dumps(resumo, indent=2, ensure_ascii=False), encoding="utf-8")

    arq_csv = RES_DIR / f"sobol_paciente_{nome}.csv"
    with open(arq_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["parametro", "S1", "S1_conf", "ST", "ST_conf"])
        for i in np.argsort(Si["ST"])[::-1]:
            writer.writerow([
                nomes_sobol[i], f"{Si['S1'][i]:.6f}", f"{Si['S1_conf'][i]:.6f}",
                f"{Si['ST'][i]:.6f}", f"{Si['ST_conf'][i]:.6f}",
            ])
    return arq_json, arq_csv


# --- 6. Orquestração Principal ---

def processar_paciente(caminho: Path) -> None:
    """Executar todo o fluxo de calibração, Sobol e geração de gráficos para um paciente."""
    if not caminho.is_file():
        raise FileNotFoundError(f"Arquivo não encontrado: {caminho}")

    dados = json.loads(caminho.read_text(encoding="utf-8"))
    id_arq = caminho.stem.removeprefix("paciente_")
    nome_bruto = str(dados.get("nome") or dados.get("name") or dados.get("id") or id_arq)
    nome = re.sub(r'[<>:"/\\|?*]', "_", nome_bruto).strip()

    pasta_graf = GRAF_DIR / nome
    pasta_graf.mkdir(parents=True, exist_ok=True)

    tp_bruto = np.array(dados["volume_t"], dtype=np.float64)
    vp_bruto = np.array(dados["volume"], dtype=np.float64)
    tp, vp, i0, i1 = filtrar_dados_paciente(tp_bruto, vp_bruto, CORTE_INICIO_DADOS, CORTE_FIM_DADOS)
    hr = 1.0 / float(dados["tCycle"])

    print(f"\n=== PACIENTE {nome} | HR: {hr:.3f} Hz ({hr*60:.1f} bpm) | Pontos: {len(tp)}/{len(tp_bruto)} (cortes: {i0} ini, {len(tp_bruto)-i1} fim) ===")

    x_opt, t_shift, vol_scale, erro, rmse = calibrar_paciente(tp, vp, hr)
    t_mod, V_mod = integrar_completo_rk4(IC_DEFAULT_VEC * vol_scale, x_opt, hr, NUM_BEATS, DT)
    arq_ajuste = plot_ajuste(tp, vp, t_mod, V_mod, hr, t_shift, erro, rmse, nome, pasta_graf)

    nomes_sobol, Si = executar_sobol(x_opt, tp, vp, hr, t_shift, vol_scale)
    ordem = np.argsort(Si["ST"])[::-1]
    print(f"\n=== TOP {TOP_N_SOBOL} PARÂMETROS MAIS INFLUENTES SOBRE O ERRO ===")
    for pos, idx in enumerate(ordem[:TOP_N_SOBOL], start=1):
        print(f"{pos:<3} {nomes_sobol[idx]:<28} S1={Si['S1'][idx]:>7.4f} | ST={Si['ST'][idx]:>7.4f}")

    for chave, rotulo in [("S1", "S1 (Efeito Principal ± IC 95%)"), ("ST", "ST (Efeito Total ± IC 95%)")]:
        plot_barras_sobol(
            Si[chave], Si[f"{chave}_conf"], nomes_sobol, nome, pasta_graf,
            f"sobol_otimizado_paciente_{nome}_{chave}.png", rotulo,
        )

    arq_json, arq_csv = salvar_resultados(
        nome, hr, x_opt, t_shift, vol_scale, erro, rmse, len(tp_bruto), len(tp), nomes_sobol, Si
    )
    arq_pac = gerar_grafico_volume(dados if "id" in dados else {**dados, "id": nome}, pasta_saida=pasta_graf)

    print(f"\nSaídas em {pasta_graf}: {arq_pac.name}, {arq_ajuste.name}, sobol (*_S1.png, *_ST.png)")
    print(f"Dados salvos: {arq_json.name} | {arq_csv.name}")


def main() -> None:
    """Localizar os arquivos de pacientes configurados e processar cada um."""
    RES_DIR.mkdir(parents=True, exist_ok=True)
    arquivos = sorted(DATA_DIR.glob("paciente_*.json")) if PACIENTES is None else [DATA_DIR / f"paciente_{p}.json" for p in PACIENTES]
    if not arquivos:
        raise FileNotFoundError(f"Nenhum arquivo de paciente encontrado em {DATA_DIR}.")
    for arq in arquivos:
        processar_paciente(arq)


if __name__ == "__main__":
    main()