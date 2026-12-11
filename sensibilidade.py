import csv
import json
from pathlib import Path
import re
import time
from typing import Any

from numba import njit, prange
import numpy as np
from SALib.analyze import sobol as sobol_analyze
from SALib.sample import sobol as sobol_sample
from scipy.optimize import differential_evolution, least_squares

from codigo.meuModelo import MeuModeloCardiovascular
from codigo.sensi_plot import gerar_graficos_paciente
from codigo.sensi_solver import (
    avaliar_lote_de_rk4,
    avaliar_lote_sobol_rk4,
    calcular_residuos_rk4,
    integrar_completo_rk4,
)

# ==============================================================================
# PARÂMETROS DO BENCHMARK
# ==============================================================================
PACIENTE_BENCHMARK = "A"   # ID do paciente alvo
NUM_REPETICOES = 100         # Quantidade X de vezes que Sobol + Calibração serão executados
# ==============================================================================

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RES_DIR = ROOT / "resultados"

CORTE_INICIO_DADOS = 0.1   # Fração descartada no início da medição (0.10 = 10%)
CORTE_FIM_DADOS = 0.2      # Fração descartada no fim da medição (0.20 = 20%)

NUM_BEATS = 10             # Ciclos cardíacos simulados para atingir regime estacionário
DT = 0.001                 # Passo de integração RK4 [s]
SEED = 42                  # Semente base para reprodutibilidade (DE e Sobol)
LIMIAR_VARIACAO_PCT = 5.0  # Variação percentual absoluta mínima (|Δ%|) exibida no gráfico

NUM_PARAMS_SOBOL = 5       # Quantidade de parâmetros mais influentes selecionados para o ajuste

PESO_PLATOS = 3.5          # Peso extra (formato em U) nos platôs superior e inferior (0 = desativado)
EXPOENTE_PLATOS = 2.0      # Curvatura do peso em U (2 = quadrático, 4 = mais focado nas pontas)
PESO_EXTREMOS = 4.0        # Penalidade explícita para erro de topo (VDF), fundo (VSF) e amplitude (SV)

# Fatores multiplicativos (min, max) específicos por parâmetro e fallback padrão
LIMITES_PARAMETROS: dict[str, tuple[float, float]] = {
    "chambers.LV.EA": (0.25, 1.50),
    "chambers.LV.EB": (0.30, 2.50),
    "chambers.LV.TC": (0.60, 1.40),
    "chambers.LV.TR": (0.60, 1.40),
    "chambers.LV.V0": (0.50, 2.20),
    "chambers.LA.EA": (0.40, 2.00),
    "chambers.LA.EB": (0.40, 2.00),
    "chambers.LA.V0": (0.50, 2.00),
    "chambers.RV.EA": (0.50, 1.80),
    "chambers.RV.V0": (0.50, 1.80),
    "circulation.SYS.R_AR": (0.50, 1.80),
    "circulation.SYS.C_AR": (0.50, 1.80),
    "circulation.SYS.R_VEN": (0.50, 1.80),
    "circulation.SYS.C_VEN": (0.50, 1.80),
}
FATOR_BOUNDS_PADRAO: tuple[float, float] = (0.30, 2.20)

T_SHIFT_BOUNDS, T_SHIFT_BOUNDS_TRF, T_SHIFT_INICIAL = (0.0, 1.0), (-0.5, 1.5), 0.15
VOL_SCALE_BOUNDS, VOL_SCALE_INICIAL = (0.75, 1.45), 1.15

CONFIG_DE: dict[str, Any] = {
    "strategy": "currenttobest1bin",
    "maxiter": 100,
    "popsize": 10,
    "tol": 1e-4,
    "updating": "deferred",
    "vectorized": True,
    "polish": False,
    "disp": False,  # Silencia saída iterativa da DE durante o benchmark
}
CONFIG_TRF: dict[str, Any] = {
    "method": "trf",
    "x_scale": "jac",
    "ftol": 1e-6,
    "xtol": 1e-6,
    "max_nfev": 150,
}

VAR_SOBOL = 0.10  # Perturbação relativa (+-10%) em torno dos parâmetros padrão
N_SOBOL = 256     # Amostras base (total de simulações = N_SOBOL * (D_sobol + 2))


# Extrai nomes, valores padrão dos 44 parâmetros e vetor de condições iniciais.
def param_structure() -> tuple[list[str], np.ndarray, np.ndarray]:
    p = MeuModeloCardiovascular.default_parameters()
    grupos = [
        ("chambers", ("LA", "LV", "RA", "RV"), ("EA", "EB", "TC", "TR", "tC", "V0")),
        ("valves", ("MV", "AV", "TV", "PV"), ("Rmin", "Rmax")),
        ("circulation", ("SYS", "PUL"), ("R_AR", "C_AR", "R_VEN", "C_VEN", "L_AR", "L_VEN")),
    ]
    pares = [
        (f"{g}.{s}.{k}", p[g][s][k])
        for g, subs, keys in grupos
        for s in subs
        for k in keys
    ]
    ic = np.array(
        list(MeuModeloCardiovascular.default_initial_conditions().values()),
        dtype=np.float64,
    )
    return [n for n, _ in pares], np.array([v for _, v in pares], dtype=np.float64), ic


NAMES, VALS_DEFAULT, IC_DEFAULT_VEC = param_structure()
NAME_TO_IDX = {name: i for i, name in enumerate(NAMES)}


# Reconstrói os 44 parâmetros completos, t_shift e vol_scale via Numba.
@njit(cache=True)
def montar_vetor_completo_jit(
    x_otim: np.ndarray, vals_default: np.ndarray, idx_ativos: np.ndarray
) -> tuple[np.ndarray, float, float]:
    x_full = vals_default.copy()
    for i in range(idx_ativos.shape[0]):
        x_full[idx_ativos[i]] = x_otim[i]
    return x_full, x_otim[-2], x_otim[-1]


# Preenche em paralelo a matriz (N_amostras, 44) para avaliação em lote no Sobol.
@njit(parallel=True, cache=True)
def montar_matriz_sobol_jit(
    x_base_full: np.ndarray, amostras: np.ndarray, idx_sobol: np.ndarray
) -> np.ndarray:
    param_values = np.empty((amostras.shape[0], x_base_full.shape[0]), dtype=np.float64)
    for i in prange(amostras.shape[0]):
        param_values[i, :] = x_base_full
        for k in range(idx_sobol.shape[0]):
            param_values[i, idx_sobol[k]] = amostras[i, k]
    return param_values


# Determina os índices dos parâmetros não nulos candidatos à análise de Sobol.
def obter_indices_candidatos_sobol() -> np.ndarray:
    return np.array(
        [i for i, val in enumerate(VALS_DEFAULT) if val > 0.0],
        dtype=np.int64,
    )


# Descarta as frações inicial e final das medições clínicas do paciente.
def filtrar_dados_paciente(
    tp: np.ndarray, vp: np.ndarray, corte_ini: float, corte_fim: float
) -> tuple[np.ndarray, np.ndarray, int, int]:
    if not (0.0 <= corte_ini < 1.0 and 0.0 <= corte_fim < 1.0) or (
        corte_ini + corte_fim >= 1.0
    ):
        raise ValueError(
            "Percentuais de corte devem estar em [0, 1) e somar menos que 1.0."
        )
    n = len(tp)
    i0, i1 = round(n * corte_ini), n - round(n * corte_fim)
    if i1 - i0 < 2:
        raise ValueError(f"Pontos insuficientes após recorte ({i0}:{i1} de {n}).")
    return tp[i0:i1], vp[i0:i1], i0, i1


# Gera pesos em formato 'U' priorizando os platôs superior e inferior da curva clínica.
def calcular_pesos_platos(
    vp: np.ndarray, peso_platos: float, expoente: float
) -> np.ndarray:
    if peso_platos <= 0.0:
        return np.ones_like(vp, dtype=np.float64)
    v_min, v_max = float(np.min(vp)), float(np.max(vp))
    amp = v_max - v_min
    if amp <= 1e-12:
        return np.ones_like(vp, dtype=np.float64)
    u = (vp - v_min) / amp  # 0 no platô inferior, 1 no platô superior
    return 1.0 + peso_platos * np.power(np.abs(2.0 * u - 1.0), expoente)


# Quantifica a influência de cada variável candidata sobre o erro ponderado nos platôs.
def executar_sobol(
    x_base_full: np.ndarray,
    tp: np.ndarray,
    vp: np.ndarray,
    pesos_vp: np.ndarray,
    hr: float,
    t_shift_base: float,
    vol_scale_base: float,
    seed: int = SEED,
) -> tuple[list[str], dict[str, Any]]:
    idx_sobol = obter_indices_candidatos_sobol()
    nomes_sobol = [NAMES[i] for i in idx_sobol]
    x_base = x_base_full[idx_sobol]

    problem = {
        "num_vars": len(idx_sobol),
        "names": nomes_sobol,
        "bounds": np.column_stack(
            [x_base * (1.0 - VAR_SOBOL), x_base * (1.0 + VAR_SOBOL)]
        ).tolist(),
    }
    amostras = np.ascontiguousarray(
        sobol_sample.sample(problem, N_SOBOL, calc_second_order=False, seed=seed),
        dtype=np.float64,
    )
    param_values = montar_matriz_sobol_jit(x_base_full, amostras, idx_sobol)

    Y = avaliar_lote_sobol_rk4(
        param_values,
        IC_DEFAULT_VEC,
        tp,
        vp,
        hr,
        t_shift_base,
        vol_scale_base,
        NUM_BEATS,
        DT,
        pesos_vp,
        PESO_EXTREMOS,
    )
    n_nans = int(np.isnan(Y).sum())
    if n_nans == len(Y):
        raise RuntimeError("Todas as simulações de Sobol divergiram numericamente.")
    if n_nans > 0:
        Y = np.where(np.isnan(Y), np.nanmedian(Y), Y)

    return nomes_sobol, sobol_analyze.analyze(
        problem,
        Y,
        print_to_console=False,
        calc_second_order=False,
        seed=seed,
    )


# Ajusta a curva V_LV priorizando os platôs com todos os parâmetros selecionados do Sobol.
def calibrar_paciente(
    tp: np.ndarray,
    vp: np.ndarray,
    pesos_vp: np.ndarray,
    hr: float,
    parametros_selecionados: list[str],
    seed: int = SEED,
) -> tuple[np.ndarray, float, float, float, float]:
    idx_ativos = np.array(
        [NAME_TO_IDX[n] for n in parametros_selecionados], dtype=np.int64
    )
    bounds = [
        (
            VALS_DEFAULT[NAME_TO_IDX[n]]
            * LIMITES_PARAMETROS.get(n, FATOR_BOUNDS_PADRAO)[0],
            VALS_DEFAULT[NAME_TO_IDX[n]]
            * LIMITES_PARAMETROS.get(n, FATOR_BOUNDS_PADRAO)[1],
        )
        for n in parametros_selecionados
    ] + [T_SHIFT_BOUNDS, VOL_SCALE_BOUNDS]
    x0 = np.array(
        [VALS_DEFAULT[NAME_TO_IDX[n]] for n in parametros_selecionados]
        + [T_SHIFT_INICIAL, VOL_SCALE_INICIAL],
        dtype=np.float64,
    )

    res_de = differential_evolution(
        lambda pop: avaliar_lote_de_rk4(
            np.ascontiguousarray(pop, dtype=np.float64),
            VALS_DEFAULT,
            idx_ativos,
            IC_DEFAULT_VEC,
            tp,
            vp,
            hr,
            NUM_BEATS,
            DT,
            pesos_vp,
            PESO_EXTREMOS,
        ),
        bounds=bounds,
        x0=x0,
        seed=seed,
        **CONFIG_DE,
    )

    def residuos_local(x_otim: np.ndarray) -> np.ndarray:
        x_full, t_shift, vol_scale = montar_vetor_completo_jit(
            x_otim, VALS_DEFAULT, idx_ativos
        )
        return calcular_residuos_rk4(
            x_full,
            IC_DEFAULT_VEC,
            tp,
            vp,
            hr,
            t_shift,
            vol_scale,
            NUM_BEATS,
            DT,
            pesos_vp,
            PESO_EXTREMOS,
        )[0]

    lb = np.array([b[0] for b in bounds], dtype=np.float64)
    ub = np.array([b[1] for b in bounds], dtype=np.float64)
    lb[-2], ub[-2] = T_SHIFT_BOUNDS_TRF

    res_lsq = least_squares(
        residuos_local, x0=res_de.x, bounds=(lb, ub), **CONFIG_TRF
    )
    x_best = (
        res_lsq.x if np.linalg.norm(res_lsq.fun) < res_de.fun else res_de.x
    ).copy()
    x_best[-2] %= 1.0

    x_opt_full, t_shift_opt, vol_scale_opt = montar_vetor_completo_jit(
        x_best, VALS_DEFAULT, idx_ativos
    )

    # Erro físico puro (sem pesos nos platôs/extremos) para comparação em mL reais
    res_puro = calcular_residuos_rk4(
        x_opt_full,
        IC_DEFAULT_VEC,
        tp,
        vp,
        hr,
        t_shift_opt,
        vol_scale_opt,
        NUM_BEATS,
        DT,
        np.ones_like(vp),
        0.0,
    )[0][: len(vp)]
    erro_opt = float(np.linalg.norm(res_puro))
    rmse_opt = erro_opt / np.sqrt(len(vp))

    return x_opt_full, t_shift_opt, vol_scale_opt, erro_opt, rmse_opt


# Exporta parâmetros calibrados, top influentes em JSON e ranking de Sobol em CSV.
def salvar_resultados(
    nome: str,
    arquivo_dados: str,
    hr: float,
    x_opt_full: np.ndarray,
    t_shift: float,
    vol_scale: float,
    erro_l2: float,
    rmse: float,
    n_total: int,
    n_usados: int,
    nomes_sobol: list[str],
    Si: dict[str, Any],
    parametros_mais_influentes: list[str],
) -> tuple[Path, Path]:
    idx_map = {n: i for i, n in enumerate(nomes_sobol)}
    ranking_top = [
        {
            "posicao": pos,
            "parametro": p,
            **{
                k: float(Si[k][idx_map[p]])
                for k in ("S1", "S1_conf", "ST", "ST_conf")
            },
        }
        for pos, p in enumerate(parametros_mais_influentes, start=1)
    ]

    arq_json = RES_DIR / f"calibracao_paciente_{nome}.json"
    resumo = {
        "paciente_id": nome,
        "arquivo_dados": arquivo_dados,
        "HR_Hz": hr,
        "erro_L2": erro_l2,
        "RMSE_mL": rmse,
        "t_shift": t_shift,
        "vol_scale": vol_scale,
        "corte_inicio_dados": CORTE_INICIO_DADOS,
        "corte_fim_dados": CORTE_FIM_DADOS,
        "peso_platos": PESO_PLATOS,
        "expoente_platos": EXPOENTE_PLATOS,
        "peso_extremos": PESO_EXTREMOS,
        "limiar_variacao_pct": LIMIAR_VARIACAO_PCT,
        "NUM_BEATS": NUM_BEATS,
        "DT": DT,
        "N_SOBOL": N_SOBOL,
        "num_parametros_sobol": len(parametros_mais_influentes),
        "parametros_mais_influentes": parametros_mais_influentes,
        "ranking_sobol_top": ranking_top,
        "pontos_totais": n_total,
        "pontos_utilizados": n_usados,
        "parametros_otimos": dict(zip(NAMES, x_opt_full.tolist())),
    }
    arq_json.write_text(
        json.dumps(resumo, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    arq_csv = RES_DIR / f"sobol_paciente_{nome}.csv"
    with open(arq_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["parametro", "S1", "S1_conf", "ST", "ST_conf"])
        for i in np.argsort(Si["ST"])[::-1]:
            writer.writerow(
                [
                    nomes_sobol[i],
                    *(f"{Si[k][i]:.6f}" for k in ("S1", "S1_conf", "ST", "ST_conf")),
                ]
            )
    return arq_json, arq_csv


# Aquecimento único do Numba JIT antes de iniciar o cronômetro do benchmark.
def aquecer_jit(tp: np.ndarray, vp: np.ndarray, pesos_vp: np.ndarray, hr: float) -> None:
    idx_sobol = obter_indices_candidatos_sobol()
    amostra_dummy = np.tile(VALS_DEFAULT[idx_sobol], (2, 1))
    matriz_dummy = montar_matriz_sobol_jit(VALS_DEFAULT, amostra_dummy, idx_sobol)
    avaliar_lote_sobol_rk4(
        matriz_dummy,
        IC_DEFAULT_VEC,
        tp,
        vp,
        hr,
        T_SHIFT_INICIAL,
        VOL_SCALE_INICIAL,
        NUM_BEATS,
        DT,
        pesos_vp,
        PESO_EXTREMOS,
    )

    idx_ativos = idx_sobol[: min(NUM_PARAMS_SOBOL, len(idx_sobol))]
    x0 = np.array(
        [VALS_DEFAULT[i] for i in idx_ativos] + [T_SHIFT_INICIAL, VOL_SCALE_INICIAL],
        dtype=np.float64,
    )
    montar_vetor_completo_jit(x0, VALS_DEFAULT, idx_ativos)
    avaliar_lote_de_rk4(
        x0[:, None],
        VALS_DEFAULT,
        idx_ativos,
        IC_DEFAULT_VEC,
        tp,
        vp,
        hr,
        NUM_BEATS,
        DT,
        pesos_vp,
        PESO_EXTREMOS,
    )
    calcular_residuos_rk4(
        VALS_DEFAULT,
        IC_DEFAULT_VEC,
        tp,
        vp,
        hr,
        T_SHIFT_INICIAL,
        VOL_SCALE_INICIAL,
        NUM_BEATS,
        DT,
        pesos_vp,
        PESO_EXTREMOS,
    )


# Executa o benchmark de Sobol e Calibração X vezes para o paciente especificado.
def benchmark_paciente(caminho: Path, num_repeticoes: int) -> None:
    if num_repeticoes < 1:
        raise ValueError("NUM_REPETICOES deve ser maior ou igual a 1.")
    if not caminho.is_file():
        raise FileNotFoundError(f"Arquivo não encontrado: {caminho}")

    dados = json.loads(caminho.read_text(encoding="utf-8"))
    nome_bruto = str(dados.get("id") or caminho.stem.removeprefix("paciente_"))
    nome = re.sub(r'[<>:"/\\|?*]', "_", nome_bruto).strip()

    tp_bruto = np.array(dados["volume_t"], dtype=np.float64)
    vp_bruto = np.array(dados["volume"], dtype=np.float64)
    tp, vp, _, _ = filtrar_dados_paciente(
        tp_bruto, vp_bruto, CORTE_INICIO_DADOS, CORTE_FIM_DADOS
    )
    pesos_vp = calcular_pesos_platos(vp, PESO_PLATOS, EXPOENTE_PLATOS)
    hr = 1.0 / float(dados["tCycle"])

    idx_candidatos = obter_indices_candidatos_sobol()
    qtd_alvo = min(NUM_PARAMS_SOBOL, len(idx_candidatos))

    print(f"Aquecendo compilação JIT (Numba) para o Paciente {nome}...")
    aquecer_jit(tp, vp, pesos_vp, hr)

    tempos_sobol: list[float] = []
    tempos_calib: list[float] = []
    tempos_total: list[float] = []

    ultimo_resultado = None

    print(f"Iniciando benchmark ({num_repeticoes} repetições) - Paciente {nome}:\n")
    for rep in range(num_repeticoes):
        seed_atual = SEED + rep

        # 1. Cronometra Análise de Sobol
        t0 = time.perf_counter()
        nomes_sobol, Si = executar_sobol(
            VALS_DEFAULT,
            tp,
            vp,
            pesos_vp,
            hr,
            T_SHIFT_INICIAL,
            VOL_SCALE_INICIAL,
            seed=seed_atual,
        )
        t_sobol = time.perf_counter() - t0

        top_indices = np.argsort(Si["ST"])[::-1][:qtd_alvo]
        parametros_mais_influentes = [nomes_sobol[idx] for idx in top_indices]

        # 2. Cronometra Calibração (DE + TRF)
        t1 = time.perf_counter()
        x_opt, t_shift, vol_scale, erro, rmse = calibrar_paciente(
            tp,
            vp,
            pesos_vp,
            hr,
            parametros_mais_influentes,
            seed=seed_atual,
        )
        t_calib = time.perf_counter() - t1

        t_ciclo = t_sobol + t_calib
        tempos_sobol.append(t_sobol)
        tempos_calib.append(t_calib)
        tempos_total.append(t_ciclo)

        ultimo_resultado = (
            nomes_sobol,
            Si,
            parametros_mais_influentes,
            x_opt,
            t_shift,
            vol_scale,
            erro,
            rmse,
        )
        print(
            f"  [{rep + 1:02d}/{num_repeticoes:02d}] "
            f"Sobol: {t_sobol:6.2f} s | Calibração: {t_calib:6.2f} s | Total: {t_ciclo:6.2f} s"
        )

    # Relatório estatístico do benchmark
    print(f"\n=== RESUMO DO BENCHMARK - PACIENTE {nome} ({num_repeticoes} EXECUÇÕES) ===")
    print(f"{'Etapa':<24} | {'Mínimo (s)':<12} | {'Máximo (s)':<12} | {'Médio (s)':<12} | {'Total (s)':<12}")
    print("-" * 82)
    for etapa, lista_tempos in [
        ("Análise de Sobol", tempos_sobol),
        ("Calibração (DE + TRF)", tempos_calib),
        ("Total (Sobol + Calib)", tempos_total),
    ]:
        arr = np.array(lista_tempos, dtype=np.float64)
        print(
            f"{etapa:<24} | "
            f"{np.min(arr):<12.4f} | "
            f"{np.max(arr):<12.4f} | "
            f"{np.mean(arr):<12.4f} | "
            f"{np.sum(arr):<12.4f}"
        )

    # Salva os resultados e gera os gráficos da última execução fora do tempo medido
    (
        nomes_sobol,
        Si,
        parametros_mais_influentes,
        x_opt,
        t_shift,
        vol_scale,
        erro,
        rmse,
    ) = ultimo_resultado
    t_mod, V_mod = integrar_completo_rk4(
        IC_DEFAULT_VEC * vol_scale, x_opt, hr, NUM_BEATS, DT
    )
    salvar_resultados(
        nome,
        caminho.name,
        hr,
        x_opt,
        t_shift,
        vol_scale,
        erro,
        rmse,
        len(tp_bruto),
        len(tp),
        nomes_sobol,
        Si,
        parametros_mais_influentes,
    )
    gerar_graficos_paciente(
        dados=dados,
        tp=tp,
        vp=vp,
        t_mod=t_mod,
        V_mod=V_mod,
        hr=hr,
        t_shift=t_shift,
        erro=erro,
        rmse=rmse,
        nomes_sobol=nomes_sobol,
        Si=Si,
        nome=nome,
        parametros_otimos=dict(zip(NAMES, x_opt.tolist())),
        limiar_variacao_pct=LIMIAR_VARIACAO_PCT,
        num_beats=NUM_BEATS,
        corte_ini=CORTE_INICIO_DADOS,
        corte_fim=CORTE_FIM_DADOS,
        n_sobol=N_SOBOL,
    )


def main() -> None:
    RES_DIR.mkdir(parents=True, exist_ok=True)
    arquivo_paciente = DATA_DIR / f"paciente_{PACIENTE_BENCHMARK}.json"
    benchmark_paciente(arquivo_paciente, NUM_REPETICOES)


if __name__ == "__main__":
    main()