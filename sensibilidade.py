from __future__ import annotations

import csv
import json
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

# ==============================================================================
# 1. PAINEL DE REGÊNCIA GERAL (PACIENTE, SIMULAÇÃO E SAÍDAS)
# ==============================================================================
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from codigo.meuModelo import MeuModeloCardiovascular
from codigo.solver import (
    avaliar_lote_de_rk4,
    avaliar_lote_sobol_rk4,
    calcular_residuos_rk4,
    integrar_completo_rk4,
)

# --- 1.1 Identificação do Paciente e Diretórios ---
PID = "A"  # ID do arquivo data/paciente_<PID>.json
DATA_DIR = ROOT / "data"
GRAF_DIR = ROOT / "graficos"
RES_DIR = ROOT / "resultados"
PACIENTE_PATH = DATA_DIR / f"paciente_{PID}.json"

# --- 1.2 Parâmetros Numéricos da Simulação ---
NUM_BEATS = 10   # Número de ciclos cardíacos simulados para atingir regime estacionário
DT = 0.001       # Passo de integração RK4 [s]
SEED = 42        # Semente para reprodutibilidade (DE e amostragem Sobol)

# --- 1.3 Configuração de Relatórios e Gráficos ---
DPI_GRAFICOS = 300
TOP_N_SOBOL = 10  # Quantidade de parâmetros exibidos no ranking do terminal


# ==============================================================================
# 2. PAINEL DE OTIMIZAÇÃO E ANÁLISE DE SENSIBILIDADE
# ==============================================================================

# --- 2.1 Parâmetros Fisiológicos Ativos na Calibração ---
# Formato: ("caminho.do.parametro", fator_minimo_sobre_padrao, fator_maximo_sobre_padrao)
PARAMETROS_ATIVOS: list[tuple[str, float, float]] = [
    # Ventrículo Esquerdo (LV)
    ("chambers.LV.EA", 0.25, 1.50),
    ("chambers.LV.EB", 0.30, 2.50),
    ("chambers.LV.TC", 0.60, 1.40),
    ("chambers.LV.TR", 0.60, 1.40),
    ("chambers.LV.V0", 0.50, 2.20),
    # Átrio Esquerdo (LA)
    ("chambers.LA.EA", 0.40, 2.00),
    ("chambers.LA.EB", 0.40, 2.00),
    ("chambers.LA.V0", 0.50, 2.00),
    # Ventrículo Direito (RV)
    ("chambers.RV.EA", 0.50, 1.80),
    ("chambers.RV.V0", 0.50, 1.80),
    # Circulação Sistêmica (SYS)
    ("circulation.SYS.R_AR", 0.50, 1.80),
    ("circulation.SYS.C_AR", 0.50, 1.80),
    ("circulation.SYS.R_VEN", 0.50, 1.80),
    ("circulation.SYS.C_VEN", 0.50, 1.80),
]

# --- 2.2 Variáveis Auxiliares de Alinhamento e Escala ---
T_SHIFT_BOUNDS = (0.0, 1.0)         # Limites de fase na busca global [fração do ciclo RR]
T_SHIFT_BOUNDS_TRF = (-0.5, 1.5)    # Folga periódica no refinamento local (evita travar em 0 ou 1)
T_SHIFT_INICIAL = 0.15              # Chute inicial de deslocamento de fase

VOL_SCALE_BOUNDS = (0.75, 1.45)     # Limites do fator multiplicativo sobre as condições iniciais
VOL_SCALE_INICIAL = 1.15            # Chute inicial da escala volêmica

# --- 2.3 Hiperparâmetros da Otimização Global (Evolução Diferencial) ---
CONFIG_DE: dict[str, Any] = {
    "strategy": "currenttobest1bin",
    "maxiter": 80,
    "popsize": 10,
    "tol": 1e-4,
    "updating": "deferred",
    "vectorized": True,
    "polish": False,
    "disp": True,
}

# --- 2.4 Hiperparâmetros do Refinamento Local (Trust Region Reflective) ---
CONFIG_TRF: dict[str, Any] = {
    "method": "trf",
    "x_scale": "jac",
    "ftol": 1e-6,
    "xtol": 1e-6,
    "max_nfev": 150,
}

# --- 2.5 Configuração da Análise de Sensibilidade Global (Sobol) ---
VAR_SOBOL = 0.10             # Perturbação relativa (+-10%) em torno do ponto calibrado
N_SOBOL = 256                # Amostras base (total de simulações = N_SOBOL * (D_ativo + 2))
SOBOL_SEGUNDA_ORDEM = False  # True calcula índices S2 (aumenta o custo computacional)


# ==============================================================================
# 3. ESTRUTURA DOS 44 PARÂMETROS E RECONSTRUÇÃO DE VETORES
# ==============================================================================


def param_structure() -> tuple[list[str], np.ndarray, np.ndarray]:
    """Extrair nomes, valores padrão dos 44 parâmetros e vetor de condições iniciais."""
    p = MeuModeloCardiovascular.default_parameters()
    grupos = [
        ("chambers", ("LA", "LV", "RA", "RV"), ("EA", "EB", "TC", "TR", "tC", "V0")),
        ("valves", ("MV", "AV", "TV", "PV"), ("Rmin", "Rmax")),
        ("circulation", ("SYS", "PUL"), ("R_AR", "C_AR", "R_VEN", "C_VEN", "L_AR", "L_VEN")),
    ]
    pares = [
        (f"{grp}.{sub}.{key}", p[grp][sub][key])
        for grp, subs, keys in grupos
        for sub in subs
        for key in keys
    ]
    names = [nome for nome, _ in pares]
    vals = np.array([val for _, val in pares], dtype=np.float64)
    ic_vec = np.array(
        list(MeuModeloCardiovascular.default_initial_conditions().values()),
        dtype=np.float64,
    )
    return names, vals, ic_vec


NAMES, VALS_DEFAULT, IC_DEFAULT_VEC = param_structure()
NAME_TO_IDX = {name: i for i, name in enumerate(NAMES)}
IDX_ATIVOS = np.array([NAME_TO_IDX[nome] for nome, _, _ in PARAMETROS_ATIVOS], dtype=np.int64)


def montar_vetor_completo(x_otim: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Reconstruir os 44 parâmetros + t_shift + vol_scale a partir do vetor otimizado."""
    x_full = VALS_DEFAULT.copy()
    x_full[IDX_ATIVOS] = x_otim[:-2]
    return x_full, float(x_otim[-2]), float(x_otim[-1])


# ==============================================================================
# 4. CALIBRAÇÃO DO MODELO AOS DADOS CLÍNICOS (DE + TRF)
# ==============================================================================


def calibrar_paciente(
    tp: np.ndarray, vp: np.ndarray, hr: float
) -> tuple[np.ndarray, float, float, float, float]:
    """Ajustar a curva V_LV do modelo ao paciente via Evolução Diferencial e TRF."""
    bounds = [
        (VALS_DEFAULT[NAME_TO_IDX[nome]] * f_min, VALS_DEFAULT[NAME_TO_IDX[nome]] * f_max)
        for nome, f_min, f_max in PARAMETROS_ATIVOS
    ] + [T_SHIFT_BOUNDS, VOL_SCALE_BOUNDS]

    x0 = np.array(
        [VALS_DEFAULT[NAME_TO_IDX[nome]] for nome, _, _ in PARAMETROS_ATIVOS]
        + [T_SHIFT_INICIAL, VOL_SCALE_INICIAL],
        dtype=np.float64,
    )

    # Aquecimento do compilador JIT antes de iniciar a cronometragem
    avaliar_lote_de_rk4(
        x0[:, None], VALS_DEFAULT, IDX_ATIVOS, IC_DEFAULT_VEC, tp, vp, hr, NUM_BEATS, DT
    )

    print("\n1A. Ajuste Global (Evolução Diferencial)...")
    t0 = time.perf_counter()
    res_de = differential_evolution(
        lambda pop: avaliar_lote_de_rk4(
            np.ascontiguousarray(pop, dtype=np.float64),
            VALS_DEFAULT, IDX_ATIVOS, IC_DEFAULT_VEC, tp, vp, hr, NUM_BEATS, DT,
        ),
        bounds=bounds,
        x0=x0,
        seed=SEED,
        **CONFIG_DE,
    )
    print(f"DE concluída em {time.perf_counter() - t0:.2f}s | Erro L2 = {res_de.fun:.4f}")

    print("\n1B. Refinamento Local (Trust Region Reflective)...")
    t_ref = time.perf_counter()

    def residuos_local(x_otim: np.ndarray) -> np.ndarray:
        x_full, t_shift, vol_scale = montar_vetor_completo(x_otim)
        res, _ = calcular_residuos_rk4(
            x_full, IC_DEFAULT_VEC, tp, vp, hr, t_shift, vol_scale, NUM_BEATS, DT
        )
        return res

    lb = np.array([b[0] for b in bounds], dtype=np.float64)
    ub = np.array([b[1] for b in bounds], dtype=np.float64)
    lb[-2], ub[-2] = T_SHIFT_BOUNDS_TRF

    res_lsq = least_squares(
        residuos_local,
        x0=res_de.x,
        bounds=(lb, ub),
        **CONFIG_TRF,
    )

    x_best = (res_lsq.x if np.linalg.norm(res_lsq.fun) < res_de.fun else res_de.x).copy()
    x_best[-2] %= 1.0  # Normaliza t_shift de volta ao intervalo [0, 1)

    x_opt_full, t_shift_opt, vol_scale_opt = montar_vetor_completo(x_best)
    erro_opt = float(np.linalg.norm(residuos_local(x_best)))
    rmse_opt = erro_opt / np.sqrt(len(vp))

    print(f"Refinamento concluído em {time.perf_counter() - t_ref:.2f}s")
    print(f"Erro final -> L2: {erro_opt:.4f} | RMSE: {rmse_opt:.2f} mL")
    print(f"Fase ótima (t_shift): {t_shift_opt:.3f} | Escala volêmica: {vol_scale_opt:.3f}x")
    return x_opt_full, t_shift_opt, vol_scale_opt, erro_opt, rmse_opt


# ==============================================================================
# 5. ANÁLISE DE SENSIBILIDADE GLOBAL DE SOBOL
# ==============================================================================


def executar_sobol(
    x_opt_full: np.ndarray,
    tp: np.ndarray,
    vp: np.ndarray,
    hr: float,
    t_shift_opt: float,
    vol_scale_opt: float,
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

    amostras = sobol_sample.sample(
        problem, N_SOBOL, calc_second_order=SOBOL_SEGUNDA_ORDEM, seed=SEED
    )
    param_values = np.tile(x_opt_full, (amostras.shape[0], 1))
    param_values[:, idx_sobol] = amostras

    t1 = time.perf_counter()
    Y = avaliar_lote_sobol_rk4(
        np.ascontiguousarray(param_values, dtype=np.float64),
        IC_DEFAULT_VEC, tp, vp, hr, t_shift_opt, vol_scale_opt, NUM_BEATS, DT,
    )
    dt_sobol = time.perf_counter() - t1

    n_nans = int(np.isnan(Y).sum())
    print(f"  {len(Y)} simulações em {dt_sobol:.2f}s | Divergências: {n_nans}")
    if n_nans == len(Y):
        raise RuntimeError("Todas as simulações de Sobol divergiram numericamente.")
    if n_nans > 0:
        Y = np.where(np.isnan(Y), np.nanmedian(Y), Y)

    Si = sobol_analyze.analyze(
        problem, Y, print_to_console=False, calc_second_order=SOBOL_SEGUNDA_ORDEM, seed=SEED
    )
    return nomes_sobol, Si


# ==============================================================================
# 6. VISUALIZAÇÃO E EXPORTAÇÃO DE RESULTADOS
# ==============================================================================


def _salvar_fig(fig: plt.Figure, nome: str) -> Path:
    caminho = GRAF_DIR / nome
    fig.tight_layout()
    fig.savefig(caminho, dpi=DPI_GRAFICOS, bbox_inches="tight")
    plt.close(fig)
    return caminho


def plot_ajuste(
    tp: np.ndarray, vp: np.ndarray, t_mod: np.ndarray, V_mod: np.ndarray,
    hr: float, t_shift: float, erro_l2: float, rmse: float, pid: str,
) -> Path:
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(
        t_mod, V_mod, lw=1.5, color="tab:red",
        label=f"Modelo Ajustado V_LV (L2={erro_l2:.2f} | RMSE={rmse:.2f} mL)",
    )

    beat_time = 1.0 / hr
    t_plot_pac = (NUM_BEATS - 1) * beat_time + tp + t_shift * beat_time
    if t_plot_pac[-1] > NUM_BEATS * beat_time:
        t_plot_pac -= beat_time

    ax.plot(t_plot_pac, vp, label="Dados do Paciente", lw=2.5, color="black", ls="--")
    ax.set(
        xlabel="Tempo (s)",
        ylabel="Volume do VE (mL)",
        title=f"Paciente {pid} - Ajuste da Curva V_LV",
    )
    ax.grid(ls=":", alpha=0.6)
    ax.legend()
    return _salvar_fig(fig, f"ajuste_otimizado_paciente_{pid}.png")


def plot_barras_sobol(
    vals: np.ndarray, conf: np.ndarray, nomes: list[str], pid: str, fname: str, xlabel: str
) -> Path:
    n_vars = len(vals)
    ordem = np.argsort(vals)[::-1]

    fig, ax = plt.subplots(figsize=(12, max(6, n_vars * 0.22)))
    ax.barh(
        range(n_vars), vals[ordem], xerr=conf[ordem],
        color=plt.cm.viridis(np.linspace(0, 1, n_vars)),
        ecolor="black", capsize=2, error_kw={"lw": 0.8, "alpha": 0.7},
    )
    ax.set_yticks(range(n_vars))
    ax.set_yticklabels([nomes[i] for i in ordem], fontsize=7)
    ax.invert_yaxis()
    ax.set(xlabel=xlabel, title=f"Influência sobre o Erro (Sobol N={N_SOBOL}) - Paciente {pid}")
    ax.grid(axis="x", ls=":", alpha=0.6)
    return _salvar_fig(fig, fname)


def salvar_resultados(
    pid: str, hr: float, x_opt_full: np.ndarray, t_shift: float, vol_scale: float,
    erro_l2: float, rmse: float, nomes_sobol: list[str], Si: dict[str, Any],
) -> tuple[Path, Path]:
    caminho_json = RES_DIR / f"calibracao_paciente_{pid}.json"
    resumo = {
        "paciente_id": pid,
        "HR_Hz": hr,
        "erro_L2": erro_l2,
        "RMSE_mL": rmse,
        "t_shift": t_shift,
        "vol_scale": vol_scale,
        "parametros_otimos": dict(zip(NAMES, x_opt_full.tolist())),
    }
    caminho_json.write_text(json.dumps(resumo, indent=2, ensure_ascii=False), encoding="utf-8")

    caminho_csv = RES_DIR / f"sobol_paciente_{pid}.csv"
    with open(caminho_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["parametro", "S1", "S1_conf", "ST", "ST_conf"])
        for i in np.argsort(Si["ST"])[::-1]:
            writer.writerow([
                nomes_sobol[i],
                f"{Si['S1'][i]:.6f}", f"{Si['S1_conf'][i]:.6f}",
                f"{Si['ST'][i]:.6f}", f"{Si['ST_conf'][i]:.6f}",
            ])

    return caminho_json, caminho_csv


# ==============================================================================
# 7. ORQUESTRAÇÃO PRINCIPAL DO PIPELINE
# ==============================================================================


def main() -> None:
    GRAF_DIR.mkdir(parents=True, exist_ok=True)
    RES_DIR.mkdir(parents=True, exist_ok=True)

    dados = json.loads(PACIENTE_PATH.read_text(encoding="utf-8"))
    tp = np.array(dados["volume_t"], dtype=np.float64)
    vp = np.array(dados["volume"], dtype=np.float64)
    hr = 1.0 / float(dados["tCycle"])

    print(f"=== AJUSTE DE CURVA E ANÁLISE DE SENSIBILIDADE - PACIENTE {PID} ===")
    print(f"HR: {hr:.3f} Hz ({hr * 60:.1f} bpm) | Pontos clínicos: {len(tp)}")

    # 1. Calibrar modelo ao paciente
    x_opt_full, t_shift_opt, vol_scale_opt, erro_opt, rmse_opt = calibrar_paciente(tp, vp, hr)

    # 2. Gerar gráfico da curva ajustada
    t_opt, V_opt = integrar_completo_rk4(IC_DEFAULT_VEC * vol_scale_opt, x_opt_full, hr, NUM_BEATS, DT)
    arq_ajuste = plot_ajuste(tp, vp, t_opt, V_opt, hr, t_shift_opt, erro_opt, rmse_opt, PID)

    # 3. Executar análise de sensibilidade de Sobol
    nomes_sobol, Si = executar_sobol(x_opt_full, tp, vp, hr, t_shift_opt, vol_scale_opt)

    # 4. Exibir ranking no terminal
    ordem = np.argsort(Si["ST"])[::-1]
    print(f"\n=== TOP {TOP_N_SOBOL} VARIÁVEIS COM MAIOR INFLUÊNCIA SOBRE O ERRO (V_LV vs PACIENTE) ===")
    print(f"{'Pos':<4} {'Parâmetro':<28} {'S1 (Direto)':>12} {'ST (Total)':>12}")
    print("-" * 60)
    for pos, idx in enumerate(ordem[:TOP_N_SOBOL], start=1):
        print(
            f"{pos:<4} {nomes_sobol[idx]:<28} "
            f"{Si['S1'][idx]:>12.4f} {Si['ST'][idx]:>12.4f}"
        )

    # 5. Exportar gráficos de Sobol, parâmetros calibrados (.json) e tabela (.csv)
    for chave, rotulo in [
        ("S1", "S1 (Efeito Principal ± IC 95%)"),
        ("ST", "ST (Efeito Total ± IC 95%)"),
    ]:
        plot_barras_sobol(
            Si[chave], Si[f"{chave}_conf"], nomes_sobol, PID,
            f"sobol_otimizado_paciente_{PID}_{chave}.png", rotulo,
        )

    arq_json, arq_csv = salvar_resultados(
        PID, hr, x_opt_full, t_shift_opt, vol_scale_opt, erro_opt, rmse_opt, nomes_sobol, Si
    )

    print("\nArquivos gerados:")
    print(f"  - Gráfico do ajuste: {arq_ajuste}")
    print(f"  - Parâmetros ótimos: {arq_json}")
    print(f"  - Ranking completo:  {arq_csv}")


if __name__ == "__main__":
    main()