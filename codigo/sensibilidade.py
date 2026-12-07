import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from scipy.optimize import differential_evolution, least_squares
from SALib.sample import sobol as sobol_sample
from SALib.analyze import sobol as sobol_analyze

# ==============================================================================
# >>> CONFIGURAÇÃO PRINCIPAL: MUDE AQUI PARA TROCAR DE PACIENTE <<<
# ==============================================================================
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
GRAF_DIR = ROOT / "graficos"
RES_DIR = ROOT / "resultados"

PID = "C"
PACIENTE_PATH = DATA_DIR / f"paciente_{PID}.json"

NUM_BEATS = 10
DT = 0.001
VAR_SOBOL = 0.10
N_SOBOL = 256  # Total de simulações = N_SOBOL * (D_ativo + 2)
SEED = 42
# ==============================================================================

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from codigo.meuModelo import MeuModeloCardiovascular
from codigo.solver import (
    avaliar_lote_de_rk4,
    avaliar_lote_sobol_rk4,
    calcular_residuos_rk4,
    integrar_completo_rk4,
)

GRAF_DIR.mkdir(parents=True, exist_ok=True)
RES_DIR.mkdir(parents=True, exist_ok=True)


# ==============================================================================
# 1. ESTRUTURA DOS 44 PARÂMETROS E CONDIÇÕES INICIAIS
# ==============================================================================


def param_structure() -> tuple[list[str], np.ndarray, np.ndarray]:
    """Extrai nomes, valores padrão dos 44 parâmetros e vetor de estados iniciais."""
    p = MeuModeloCardiovascular.default_parameters()
    names, vals = [], []

    for ch in ("LA", "LV", "RA", "RV"):
        for k in ("EA", "EB", "TC", "TR", "tC", "V0"):
            names.append(f"chambers.{ch}.{k}")
            vals.append(p["chambers"][ch][k])

    for vlv in ("MV", "AV", "TV", "PV"):
        for k in ("Rmin", "Rmax"):
            names.append(f"valves.{vlv}.{k}")
            vals.append(p["valves"][vlv][k])

    for circ in ("SYS", "PUL"):
        for k in ("R_AR", "C_AR", "R_VEN", "C_VEN", "L_AR", "L_VEN"):
            names.append(f"circulation.{circ}.{k}")
            vals.append(p["circulation"][circ][k])

    ic = MeuModeloCardiovascular.default_initial_conditions()
    ic_vec = np.array(list(ic.values()), dtype=np.float64)

    return names, np.array(vals, dtype=np.float64), ic_vec


NAMES, VALS_DEFAULT, IC_DEFAULT_VEC = param_structure()
NAME_TO_IDX = {name: i for i, name in enumerate(NAMES)}

PARAMETROS_ATIVOS = [
    ("chambers.LV.EA", 0.25, 1.50),
    ("chambers.LV.EB", 0.30, 2.50),
    ("chambers.LV.TC", 0.60, 1.40),
    ("chambers.LV.TR", 0.60, 1.40),
    ("chambers.LV.V0", 0.50, 2.20),
    ("chambers.LA.EA", 0.40, 2.00),
    ("chambers.LA.EB", 0.40, 2.00),
    ("chambers.LA.V0", 0.50, 2.00),
    ("chambers.RV.EA", 0.50, 1.80),
    ("chambers.RV.V0", 0.50, 1.80),
    ("circulation.SYS.R_AR", 0.50, 1.80),
    ("circulation.SYS.C_AR", 0.50, 1.80),
    ("circulation.SYS.R_VEN", 0.50, 1.80),
    ("circulation.SYS.C_VEN", 0.50, 1.80),
]
IDX_ATIVOS = np.array(
    [NAME_TO_IDX[nome] for nome, _, _ in PARAMETROS_ATIVOS], dtype=np.int64
)


def montar_vetor_completo(x_otim: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Reconstrói os 44 parâmetros + t_shift + vol_scale a partir do vetor reduzido."""
    x_full = VALS_DEFAULT.copy()
    x_full[IDX_ATIVOS] = x_otim[:-2]
    return x_full, float(x_otim[-2]), float(x_otim[-1])


# ==============================================================================
# 2. PLOTAGEM E EXPORTAÇÃO DE RESULTADOS
# ==============================================================================


def plot_ajuste(
    tp: np.ndarray,
    vp: np.ndarray,
    t_mod: np.ndarray,
    V_mod: np.ndarray,
    hr: float,
    t_shift: float,
    erro_l2: float,
    rmse: float,
    pid: str,
) -> Path:
    """Salva o gráfico de Volume x Tempo comparando o modelo otimizado aos dados clínicos."""
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(
        t_mod,
        V_mod,
        label=f"Modelo Otimizado RK4 (L2={erro_l2:.2f} | RMSE={rmse:.2f} mL)",
        lw=1.5,
        color="tab:red",
    )

    beat_time = 1.0 / hr
    start_ultimo = (NUM_BEATS - 1) * beat_time
    t_plot_pac = start_ultimo + tp + t_shift * beat_time
    if t_plot_pac[-1] > NUM_BEATS * beat_time:
        t_plot_pac -= beat_time

    ax.plot(
        t_plot_pac,
        vp,
        label="Dados Clínicos (Paciente)",
        lw=2.5,
        color="black",
        ls="--",
    )
    ax.set_xlabel("Tempo (s)")
    ax.set_ylabel("Volume do VE (mL)")
    ax.set_title(f"Paciente {pid} - Ajuste de Curva (DE + Refinamento TRF)")
    ax.grid(ls=":", alpha=0.6)
    ax.legend()

    caminho = GRAF_DIR / f"ajuste_otimizado_paciente_{pid}.png"
    fig.tight_layout()
    fig.savefig(caminho, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return caminho


def plot_barras_sobol(
    vals: np.ndarray,
    conf: np.ndarray,
    nomes: list[str],
    pid: str,
    fname: str,
    xlabel: str,
) -> Path:
    """Salva o ranking horizontal de índices de Sobol com barras de erro (IC 95%)."""
    n_vars = len(vals)
    ordem = np.argsort(vals)[::-1]

    fig, ax = plt.subplots(figsize=(12, max(6, n_vars * 0.22)))
    ax.barh(
        range(n_vars),
        vals[ordem],
        xerr=conf[ordem],
        color=plt.cm.viridis(np.linspace(0, 1, n_vars)),
        ecolor="black",
        capsize=2,
        error_kw={"lw": 0.8, "alpha": 0.7},
    )
    ax.set_yticks(range(n_vars))
    ax.set_yticklabels([nomes[i] for i in ordem], fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel(xlabel)
    ax.set_title(f"Sensibilidade de Sobol (N={N_SOBOL}) - Paciente {pid}")
    ax.grid(axis="x", ls=":", alpha=0.6)

    caminho = GRAF_DIR / fname
    fig.tight_layout()
    fig.savefig(caminho, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return caminho


def salvar_resultados(
    pid: str,
    hr: float,
    x_opt_full: np.ndarray,
    t_shift: float,
    vol_scale: float,
    erro_l2: float,
    rmse: float,
    nomes_sobol: list[str],
    Si: dict,
) -> tuple[Path, Path]:
    """Exporta os parâmetros calibrados (.json) e a tabela de índices de Sobol (.csv)."""
    caminho_json = RES_DIR / f"calibracao_paciente_{pid}.json"
    resumo = {
        "paciente_id": pid,
        "HR_Hz": hr,
        "erro_L2": erro_l2,
        "RMSE_mL": rmse,
        "t_shift": t_shift,
        "vol_scale": vol_scale,
        "parametros_otimos": {
            nome: float(val) for nome, val in zip(NAMES, x_opt_full)
        },
    }
    with open(caminho_json, "w", encoding="utf-8") as f:
        json.dump(resumo, f, indent=2, ensure_ascii=False)

    caminho_csv = RES_DIR / f"sobol_paciente_{pid}.csv"
    ordem = np.argsort(Si["ST"])[::-1]
    with open(caminho_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["parametro", "S1", "S1_conf", "ST", "ST_conf"])
        for i in ordem:
            writer.writerow([
                nomes_sobol[i],
                f"{Si['S1'][i]:.6f}",
                f"{Si['S1_conf'][i]:.6f}",
                f"{Si['ST'][i]:.6f}",
                f"{Si['ST_conf'][i]:.6f}",
            ])

    return caminho_json, caminho_csv


# ==============================================================================
# 3. PIPELINE PRINCIPAL
# ==============================================================================


def main() -> None:
    with open(PACIENTE_PATH, "r", encoding="utf-8") as f:
        dados = json.load(f)

    tp = np.ascontiguousarray(dados["volume_t"], dtype=np.float64)
    vp = np.ascontiguousarray(dados["volume"], dtype=np.float64)
    hr = 1.0 / float(dados["tCycle"])

    print(f"--- PIPELINE NUMBA RK4 - PACIENTE {PID} ---")
    print(f"HR: {hr:.3f} Hz | Pontos clínicos: {len(tp)}")

    # Limites e chute inicial para os 14 parâmetros ativos + t_shift + vol_scale
    bounds_de, x0_inicial = [], []
    for nome, f_min, f_max in PARAMETROS_ATIVOS:
        v_padrao = VALS_DEFAULT[NAME_TO_IDX[nome]]
        bounds_de.append((v_padrao * f_min, v_padrao * f_max))
        x0_inicial.append(v_padrao)

    bounds_de.append((0.0, 1.0))    # t_shift
    x0_inicial.append(0.15)
    bounds_de.append((0.75, 1.45))  # vol_scale
    x0_inicial.append(1.15)

    lb = np.array([b[0] for b in bounds_de], dtype=np.float64)
    ub = np.array([b[1] for b in bounds_de], dtype=np.float64)
    x0_arr = np.array(x0_inicial, dtype=np.float64)

    # Aquecimento JIT antes de iniciar a cronometragem
    _ = avaliar_lote_de_rk4(
        x0_arr[:, None], VALS_DEFAULT, IDX_ATIVOS, IC_DEFAULT_VEC, tp, vp, hr, NUM_BEATS, DT
    )

    # --- ETAPA 1A: EVOLUÇÃO DIFERENCIAL ---
    print("\n1A. Otimização Global (Evolução Diferencial vetorizada em Numba)...")
    t0 = time.perf_counter()

    def obj_vetorial(pop_matrix: np.ndarray) -> np.ndarray:
        return avaliar_lote_de_rk4(
            np.ascontiguousarray(pop_matrix, dtype=np.float64),
            VALS_DEFAULT,
            IDX_ATIVOS,
            IC_DEFAULT_VEC,
            tp,
            vp,
            hr,
            NUM_BEATS,
            DT,
        )

    res_de = differential_evolution(
        obj_vetorial,
        bounds=bounds_de,
        x0=x0_arr,
        strategy="currenttobest1bin",
        maxiter=80,
        popsize=10,
        tol=1e-4,
        updating="deferred",
        vectorized=True,
        polish=False,
        seed=SEED,
        disp=True,
    )
    print(f"DE concluída em {time.perf_counter() - t0:.2f}s | L2={res_de.fun:.4f}")

    # --- ETAPA 1B: REFINAMENTO LOCAL (TRF) ---
    print("\n1B. Refinamento Local (Trust Region Reflective / least_squares)...")
    t_ref = time.perf_counter()

    def residuos_local(x_otim: np.ndarray) -> np.ndarray:
        x_full, t_shift, vol_scale = montar_vetor_completo(x_otim)
        res, _ = calcular_residuos_rk4(
            x_full, IC_DEFAULT_VEC, tp, vp, hr, t_shift, vol_scale, NUM_BEATS, DT
        )
        return res

    # Libera t_shift nas fronteiras periódicas para evitar travamento em 0 ou 1
    lb_lsq, ub_lsq = lb.copy(), ub.copy()
    lb_lsq[-2], ub_lsq[-2] = -0.5, 1.5

    res_lsq = least_squares(
        residuos_local,
        x0=res_de.x,
        bounds=(lb_lsq, ub_lsq),
        method="trf",
        x_scale="jac",
        ftol=1e-6,
        xtol=1e-6,
        max_nfev=150,
    )

    erro_lsq = float(np.linalg.norm(res_lsq.fun))
    x_best = res_lsq.x.copy() if erro_lsq < res_de.fun else res_de.x.copy()
    x_best[-2] = x_best[-2] % 1.0  # Normaliza t_shift de volta para [0, 1)

    x_opt_full, t_shift_opt, vol_scale_opt = montar_vetor_completo(x_best)
    erro_opt = float(np.linalg.norm(residuos_local(x_best)))
    rmse_opt = erro_opt / np.sqrt(len(vp))

    print(f"Refinamento concluído em {time.perf_counter() - t_ref:.2f}s")
    print(f"Melhor erro -> L2: {erro_opt:.4f} | RMSE: {rmse_opt:.2f} mL")
    print(f"Fase ótima (t_shift): {t_shift_opt:.3f} | Escala volêmica: {vol_scale_opt:.3f}x")

    # --- ETAPA 2: GRÁFICO DO AJUSTE ---
    print("\n2. Gerando gráfico da curva otimizada...")
    t_opt, V_opt = integrar_completo_rk4(
        IC_DEFAULT_VEC * vol_scale_opt, x_opt_full, hr, NUM_BEATS, DT
    )
    arq_ajuste = plot_ajuste(
        tp, vp, t_opt, V_opt, hr, t_shift_opt, erro_opt, rmse_opt, PID
    )
    print(f"  Salvo em: {arq_ajuste}")

    # --- ETAPA 3: ANÁLISE DE SOBOL ---
    print(f"\n3. Análise de Sobol (+-{VAR_SOBOL * 100:.0f}%, N={N_SOBOL}) em paralelo via Numba...")

    # Filtra parâmetros iguais a 0 (ex.: tC = 0) para evitar lower_bound == upper_bound no SALib
    idx_sobol = np.where(x_opt_full > 0.0)[0]
    idx_excluidos = np.where(x_opt_full <= 0.0)[0]
    if len(idx_excluidos) > 0:
        nomes_excluidos = [NAMES[i] for i in idx_excluidos]
        print(f"  Parâmetros nulos mantidos fixos no Sobol: {nomes_excluidos}")

    nomes_sobol = [NAMES[i] for i in idx_sobol]
    x_sobol_base = x_opt_full[idx_sobol]

    bounds_sobol = np.column_stack([
        x_sobol_base * (1.0 - VAR_SOBOL),
        x_sobol_base * (1.0 + VAR_SOBOL),
    ])
    problem = {
        "num_vars": len(idx_sobol),
        "names": nomes_sobol,
        "bounds": bounds_sobol.tolist(),
    }

    amostras_ativas = sobol_sample.sample(
        problem, N_SOBOL, calc_second_order=False, seed=SEED
    )
    param_values = np.tile(x_opt_full, (amostras_ativas.shape[0], 1))
    param_values[:, idx_sobol] = amostras_ativas
    param_values = np.ascontiguousarray(param_values, dtype=np.float64)

    t1 = time.perf_counter()
    Y = avaliar_lote_sobol_rk4(
        param_values,
        IC_DEFAULT_VEC,
        tp,
        vp,
        hr,
        t_shift_opt,
        vol_scale_opt,
        NUM_BEATS,
        DT,
    )
    dt_sobol = time.perf_counter() - t1

    n_nans = int(np.isnan(Y).sum())
    print(
        f"  {len(Y)} simulações concluídas em {dt_sobol:.2f}s "
        f"({len(Y) / dt_sobol:.0f} sim/s) | Falhas: {n_nans}"
    )

    if n_nans == len(Y):
        raise RuntimeError("Todas as simulações de Sobol divergiram numericamente.")
    if n_nans > 0:
        print("  AVISO: Existem simulações divergentes; substituindo pela mediana para análise.")
        Y = np.where(np.isnan(Y), np.nanmedian(Y), Y)

    Si = sobol_analyze.analyze(
        problem, Y, print_to_console=False, calc_second_order=False, seed=SEED
    )

    # --- ETAPA 4: GRÁFICOS E EXPORTAÇÃO ---
    print("\n4. Gerando gráficos de Sobol e exportando resultados...")
    arq_s1 = plot_barras_sobol(
        Si["S1"],
        Si["S1_conf"],
        nomes_sobol,
        PID,
        f"sobol_otimizado_paciente_{PID}_S1.png",
        "S1 (Efeito Principal ± IC 95%)",
    )
    arq_st = plot_barras_sobol(
        Si["ST"],
        Si["ST_conf"],
        nomes_sobol,
        PID,
        f"sobol_otimizado_paciente_{PID}_ST.png",
        "ST (Efeito Total ± IC 95%)",
    )
    arq_json, arq_csv = salvar_resultados(
        PID, hr, x_opt_full, t_shift_opt, vol_scale_opt, erro_opt, rmse_opt, nomes_sobol, Si
    )

    print(f"  Gráficos:   {arq_s1.name}, {arq_st.name}")
    print(f"  Resultados: {arq_json.name}, {arq_csv.name}")
    print("--- PIPELINE FINALIZADO ---")


if __name__ == "__main__":
    main()