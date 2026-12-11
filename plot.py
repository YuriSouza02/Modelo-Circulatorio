import importlib
import importlib.util
import inspect
import logging
from pathlib import Path
import sys
import time

import matplotlib.pyplot as plt
import numpy as np

# ==============================================================================
# PARÂMETROS DA SIMULAÇÃO
# ==============================================================================
NUM_BEATS = 10  # Número de batimentos cardíacos simulados
DT = 1e-4       # Passo de tempo (s)
# ==============================================================================

# Suprime logs no terminal (logging padrão e loguru, caso utilizado pelo pacote)
logging.disable(logging.CRITICAL)
try:
    from loguru import logger
    logger.remove()
except ImportError:
    pass


def _carregar_classe_modelo(nome_arquivo: str, nome_modulo: str):
    """Carrega MeuModeloCardiovascular dinamicamente a partir do arquivo especificado."""
    arq = Path(__file__).resolve().parent / nome_arquivo
    if not arq.is_file():
        raise FileNotFoundError(f"Arquivo não encontrado: {arq}")
    spec = importlib.util.spec_from_file_location(nome_modulo, arq)
    if spec is None or spec.loader is None:
        raise ImportError(f"Não foi possível carregar {arq}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[nome_modulo] = mod  # Necessário para o cache do Numba (@njit)
    spec.loader.exec_module(mod)
    return mod.MeuModeloCardiovascular


def _carregar_classe_regazzoni():
    """Carrega a classe principal do modelo Regazzoni dentro de circulation_Regazzoni."""
    try:
        from circulation_Regazzoni.regazzoni2020 import Regazzoni2020
        return Regazzoni2020
    except ImportError:
        pasta_pkg = Path(__file__).resolve().parent / "circulation_Regazzoni"
        candidatos = []
        for arq in sorted(pasta_pkg.rglob("*.py")):
            if arq.name.startswith("__"):
                continue
            rel = arq.relative_to(pasta_pkg.parent).with_suffix("")
            nome_mod = ".".join(rel.parts)
            try:
                mod = importlib.import_module(nome_mod)
            except Exception:
                continue
            for nome, obj in inspect.getmembers(mod, inspect.isclass):
                if obj.__module__ == mod.__name__ and hasattr(obj, "solve"):
                    candidatos.append((f"{nome_mod}.{nome}", obj))
        if len(candidatos) == 1:
            return candidatos[0][1]
        raise ImportError(
            f"Não foi possível identificar automaticamente a classe em {pasta_pkg}. "
            f"Classes com .solve() encontradas: {[c[0] for c in candidatos]}"
        )


# Mantém 'meuModelo_atualizado' como identificador interno para compatibilidade com o cache do Numba
ModeloReestruturado = _carregar_classe_modelo("meuModelo(atualizado).py", "meuModelo_atualizado")
ModeloRegazzoni = _carregar_classe_regazzoni()


def calcular_mse(t_ref: np.ndarray, y_ref: np.ndarray, t_alvo: np.ndarray, y_alvo: np.ndarray) -> float:
    """Calcula o MSE alinhando a malha temporal via interpolação linear, se necessário."""
    if len(t_ref) == len(t_alvo) and np.allclose(t_ref, t_alvo):
        y_ref_alinhado = y_ref
    else:
        y_ref_alinhado = np.interp(t_alvo, t_ref, y_ref)
    return float(np.mean((y_alvo - y_ref_alinhado) ** 2))


def _formatar_valor(val) -> str:
    """Formata valores escalares, arrays e coleções para impressão tabular."""
    if isinstance(val, (float, np.floating)):
        return f"{float(val):.6g}"
    if isinstance(val, (int, bool, np.integer, np.bool_)):
        return str(val)
    if isinstance(val, np.ndarray):
        if val.size <= 10:
            return np.array2string(val, precision=4, separator=", ")
        return f"ndarray{val.shape} [{np.min(val):.4g} .. {np.max(val):.4g}]"
    if isinstance(val, (list, tuple)):
        if len(val) <= 10:
            return str(val)
        return f"{type(val).__name__}(len={len(val)})"
    return str(val)


def extrair_todas_variaveis(modelo) -> dict[str, str]:
    """Extrai parâmetros padrão, constantes do módulo, atributos de classe e de instância."""
    cls = type(modelo)
    brutos = {}

    # 1. Constantes numéricas/escalares definidas no módulo do modelo
    mod = sys.modules.get(cls.__module__)
    if mod is not None:
        for k, v in vars(mod).items():
            if not k.startswith("__") and isinstance(v, (int, float, bool, str, np.number)):
                brutos[k] = v

    # 2. Parâmetros padrão do __init__
    try:
        sig = inspect.signature(cls.__init__)
        for nome_param, param in sig.parameters.items():
            if nome_param not in ("self", "verbose") and param.default is not inspect.Parameter.empty:
                brutos[nome_param] = param.default
    except (TypeError, ValueError):
        pass

    # 3. Atributos da classe
    for k, v in cls.__dict__.items():
        if k.startswith("__") or callable(v) or isinstance(v, (staticmethod, classmethod, property)):
            continue
        brutos[k] = v

    # 4. Atributos da instância (self.__dict__)
    for k, v in vars(modelo).items():
        if k.startswith("__") or callable(v):
            continue
        brutos[k] = v

    # 5. Expande dicionários internos (ex.: params, y0, initial_conditions) e formata
    formatados = {}
    for k, v in brutos.items():
        if isinstance(v, dict):
            for sub_k, sub_v in v.items():
                formatados[f"{k}.{sub_k}"] = _formatar_valor(sub_v)
        else:
            formatados[k] = _formatar_valor(v)

    return formatados


def main():
    pasta_graficos = Path("graficos_comparacao")
    pasta_graficos.mkdir(parents=True, exist_ok=True)

    # 1. Execução única (10 batimentos) - Regazzoni
    t0 = time.perf_counter()
    sig_init_reg = inspect.signature(ModeloRegazzoni.__init__)
    mod_reg = ModeloRegazzoni(verbose=False) if "verbose" in sig_init_reg.parameters else ModeloRegazzoni()

    sig_solve_reg = inspect.signature(mod_reg.solve)
    kwargs_reg = {"num_beats": NUM_BEATS, "dt": DT}
    if "dt_eval" in sig_solve_reg.parameters:
        kwargs_reg["dt_eval"] = DT
    hist_reg = mod_reg.solve(**kwargs_reg)
    tempo_reg = time.perf_counter() - t0

    # 2. Execução única (10 batimentos) - Modelo reestruturado
    t1 = time.perf_counter()
    mod_reestruturado = ModeloReestruturado(verbose=False)
    hist_reest = mod_reestruturado.solve(
        num_beats=NUM_BEATS,
        dt=DT,
        dt_eval=DT,
        method="euler",
        use_numba=True,
    )
    tempo_reestruturado = time.perf_counter() - t1

    print(f"Tempo de simulação ({NUM_BEATS} batimentos):")
    print(f"  Regazzoni           : {tempo_reg:.4f} s")
    print(f"  Modelo reestruturado: {tempo_reestruturado:.4f} s\n")

    # 3. Cálculo e impressão do MSE de todas as curvas comuns
    t_r = hist_reg["time"]
    t_reest = hist_reest["time"]
    chaves_comuns = [k for k in hist_reest.keys() if k in hist_reg and k != "time"]

    print(f"=== MSE ENTRE MODELO REESTRUTURADO E REGAZZONI ({NUM_BEATS} BATIMENTOS) ===")
    print(f"{'Variável':<16} | {'MSE':<15} | {'RMSE':<15}")
    print("-" * 52)
    mses = []
    for chave in chaves_comuns:
        mse = calcular_mse(t_r, hist_reg[chave], t_reest, hist_reest[chave])
        mses.append(mse)
        print(f"{chave:<16} | {mse:<15.6e} | {np.sqrt(mse):<15.6e}")

    if mses:
        mse_medio = float(np.mean(mses))
        print("-" * 52)
        print(f"{'MSE Médio Geral':<16} | {mse_medio:<15.6e} | {np.sqrt(mse_medio):<15.6e}\n")

    # 4. Impressão dos valores das variáveis de estado simuladas (min / max / final)
    todas_curvas = sorted((set(hist_reg.keys()) | set(hist_reest.keys())) - {"time"})
    print(f"=== VARIÁVEIS SIMULADAS (MIN / MAX / FINAL NOS {NUM_BEATS} BATIMENTOS) ===")
    print(f"{'Variável':<16} | {'Regazzoni (min / max / final)':<34} | {'Modelo reestruturado (min / max / final)':<40}")
    print("-" * 96)
    for chave in todas_curvas:
        if chave in hist_reg:
            yr = np.asarray(hist_reg[chave])
            str_r = f"{np.min(yr):.4g} / {np.max(yr):.4g} / {yr[-1]:.4g}"
        else:
            str_r = "---"

        if chave in hist_reest:
            yreest = np.asarray(hist_reest[chave])
            str_reest = f"{np.min(yreest):.4g} / {np.max(yreest):.4g} / {yreest[-1]:.4g}"
        else:
            str_reest = "---"

        print(f"{chave:<16} | {str_r:<34} | {str_reest:<40}")
    print()

    # 5. Impressão de todos os parâmetros e atributos internos de ambos os modelos
    vars_reg = extrair_todas_variaveis(mod_reg)
    vars_reestruturado = extrair_todas_variaveis(mod_reestruturado)
    todas_chaves = sorted(set(vars_reg.keys()) | set(vars_reestruturado.keys()))

    print("=== PARÂMETROS E VARIÁVEIS INTERNAS DE AMBOS OS MODELOS ===")
    print(f"{'Variável / Parâmetro':<30} | {'Regazzoni':<30} | {'Modelo reestruturado':<30}")
    print("-" * 96)
    for chave in todas_chaves:
        v_r = vars_reg.get(chave, "---")
        v_reest = vars_reestruturado.get(chave, "---")
        print(f"{chave:<30} | {v_r:<30} | {v_reest:<30}")

    # 6. Geração silenciosa dos gráficos comparativos
    hr_reg = getattr(mod_reg, "HR", mod_reestruturado.HR)
    V_lv_r, P_lv_r = hist_reg["V_LV"], hist_reg["p_LV"]
    V_la_r, P_la_r = hist_reg["V_LA"], hist_reg["p_LA"]
    P_ar_r = hist_reg["p_AR_SYS"]
    mask_r = t_r >= (t_r[-1] - (1.0 / hr_reg))

    V_lv_reest, P_lv_reest = hist_reest["V_LV"], hist_reest["p_LV"]
    V_la_reest, P_la_reest = hist_reest["V_LA"], hist_reest["p_LA"]
    P_ar_reest = hist_reest["p_AR_SYS"]
    mask_reest = t_reest >= (t_reest[-1] - (1.0 / mod_reestruturado.HR))

    fig1, ax1 = plt.subplots(1, 2, sharex=True, sharey=True, figsize=(12, 4.5))
    ax1[0].plot(V_lv_r, P_lv_r, color="gray", linestyle="--", alpha=0.8, label="Regazzoni")
    ax1[0].plot(V_lv_reest, P_lv_reest, color="blue", linestyle="-", label="Modelo reestruturado")
    ax1[0].set(title=f"PV Loop ({NUM_BEATS} Batimentos)", xlabel="Volume (mL)", ylabel="Pressão (mmHg)")
    ax1[0].legend()
    ax1[0].grid(True, linestyle=":", alpha=0.7)

    ax1[1].plot(V_lv_r[mask_r], P_lv_r[mask_r], color="gray", linestyle="--", alpha=0.8, label="Regazzoni")
    ax1[1].plot(V_lv_reest[mask_reest], P_lv_reest[mask_reest], color="blue", linestyle="-", label="Modelo reestruturado")
    ax1[1].set(title="PV Loop (Último Batimento)", xlabel="Volume (mL)")
    ax1[1].legend()
    ax1[1].grid(True, linestyle=":", alpha=0.7)

    fig1.tight_layout()
    fig1.savefig(pasta_graficos / "figura1_pv_loops_regazzoni_vs_reestruturado.png", dpi=300, bbox_inches="tight")
    plt.close(fig1)

    fig2, ax2 = plt.subplots(2, 1, sharex=True, figsize=(12, 9))
    for sig_r, sig_reest, cor, nome_var in [
        (P_lv_r, P_lv_reest, "blue", "p_LV"),
        (P_la_r, P_la_reest, "purple", "p_LA"),
        (P_ar_r, P_ar_reest, "red", "p_AR_SYS"),
    ]:
        ax2[0].plot(t_r, sig_r, color=cor, linestyle="--", alpha=0.55, label=f"Regazzoni {nome_var}")
        ax2[0].plot(t_reest, sig_reest, color=cor, linestyle="-", label=f"Modelo reestruturado {nome_var}")

    ax2[0].set(title="Pressões ao Longo do Tempo (Regazzoni vs Modelo reestruturado)", ylabel="Pressão (mmHg)")
    ax2[0].legend(loc="upper right", ncol=2)
    ax2[0].grid(True, linestyle=":", alpha=0.7)

    for sig_r, sig_reest, cor, nome_var in [
        (V_lv_r, V_lv_reest, "blue", "V_LV"),
        (V_la_r, V_la_reest, "purple", "V_LA"),
    ]:
        ax2[1].plot(t_r, sig_r, color=cor, linestyle="--", alpha=0.55, label=f"Regazzoni {nome_var}")
        ax2[1].plot(t_reest, sig_reest, color=cor, linestyle="-", label=f"Modelo reestruturado {nome_var}")

    ax2[1].set(title="Volumes ao Longo do Tempo (Regazzoni vs Modelo reestruturado)", xlabel="Tempo (s)", ylabel="Volume (mL)")
    ax2[1].legend(loc="upper right", ncol=2)
    ax2[1].grid(True, linestyle=":", alpha=0.7)

    fig2.tight_layout()
    fig2.savefig(pasta_graficos / "figura2_sinais_tempo_regazzoni_vs_reestruturado.png", dpi=300, bbox_inches="tight")
    plt.close(fig2)


if __name__ == "__main__":
    main()