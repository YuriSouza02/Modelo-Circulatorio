import importlib.util
import sys
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from circulation_Regazzoni.log import setup_logging


def _carregar_classe_modelo(nome_arquivo: str, nome_modulo: str):
    """Carregar MeuModeloCardiovascular dinamicamente a partir do arquivo especificado."""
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


ModeloAntigo = _carregar_classe_modelo("meuModelo(antigo).py", "meuModelo_antigo")
ModeloAtualizado = _carregar_classe_modelo("meuModelo(atualizado).py", "meuModelo_atualizado")


def main():
    """Simular os modelos antigo e atualizado e gerar 2 gráficos comparativos sobrepostos."""
    tempo_inicio = time.time()
    pasta_graficos = Path("graficos_comparacao")
    pasta_graficos.mkdir(parents=True, exist_ok=True)
    setup_logging()

    print("1. Simulando Meu Modelo (Antigo)...")
    t0 = time.perf_counter()
    mod_antigo = ModeloAntigo(verbose=False)
    hist_a = mod_antigo.solve(num_beats=10, dt=1e-4, method="forward_euler")
    print(f"   Concluído em {time.perf_counter() - t0:.3f} s")

    print("2. Simulando Meu Modelo (Atualizado)...")
    t1 = time.perf_counter()
    mod_novo = ModeloAtualizado(verbose=False)
    hist_n = mod_novo.solve(
        num_beats=10,
        dt=1e-4,
        dt_eval=1e-4,
        method="euler",  # Troque para "rk4" se quiser comparar com Runge-Kutta de 4ª ordem
        use_numba=True,
    )
    print(f"   Concluído em {time.perf_counter() - t1:.3f} s")

    # Extração de dados e máscara do último batimento
    t_a = hist_a["time"]
    V_lv_a, P_lv_a = hist_a["V_LV"], hist_a["p_LV"]
    V_la_a, P_la_a = hist_a["V_LA"], hist_a["p_LA"]
    P_ar_a = hist_a["p_AR_SYS"]
    mask_a = t_a >= (t_a[-1] - (1.0 / mod_antigo.HR))

    t_n = hist_n["time"]
    V_lv_n, P_lv_n = hist_n["V_LV"], hist_n["p_LV"]
    V_la_n, P_la_n = hist_n["V_LA"], hist_n["p_LA"]
    P_ar_n = hist_n["p_AR_SYS"]
    mask_n = t_n >= (t_n[-1] - (1.0 / mod_novo.HR))

    # Verificação numérica no último batimento (Atualizado vs Antigo)
    print("\nDiferença máxima absoluta no último batimento (Atualizado vs Antigo):")
    for chave, unidade in [("V_LV", "mL"), ("p_LV", "mmHg"), ("V_LA", "mL"), ("p_AR_SYS", "mmHg")]:
        ref_interp = np.interp(t_n[mask_n], t_a, hist_a[chave])
        dif_max = float(np.max(np.abs(hist_n[chave][mask_n] - ref_interp)))
        print(f"  {chave:<10}: {dif_max:.4e} {unidade}")

    # --- Gráfico 1: Loops Pressão-Volume (Antigo vs Atualizado) ---
    print("\nGerando Figura 1: Loops Pressão-Volume (Antigo vs Atualizado)...")
    fig1, ax1 = plt.subplots(1, 2, sharex=True, sharey=True, figsize=(12, 4.5))

    ax1[0].plot(V_lv_a, P_lv_a, color="gray", linestyle="--", alpha=0.8, label="Código Antigo")
    ax1[0].plot(V_lv_n, P_lv_n, color="blue", linestyle="-", label="Código Novo (Atualizado)")
    ax1[0].set(title="PV Loop (Todos os Batimentos)", xlabel="Volume (mL)", ylabel="Pressão (mmHg)")
    ax1[0].legend()
    ax1[0].grid(True, linestyle=":", alpha=0.7)

    ax1[1].plot(V_lv_a[mask_a], P_lv_a[mask_a], color="gray", linestyle="--", alpha=0.8, label="Código Antigo")
    ax1[1].plot(V_lv_n[mask_n], P_lv_n[mask_n], color="blue", linestyle="-", label="Código Novo (Atualizado)")
    ax1[1].set(title="PV Loop (Último Batimento)", xlabel="Volume (mL)")
    ax1[1].legend()
    ax1[1].grid(True, linestyle=":", alpha=0.7)

    fig1.tight_layout()
    fig1.savefig(pasta_graficos / "figura1_pv_loops_antigo_vs_novo.png", dpi=300, bbox_inches="tight")
    plt.close(fig1)

    # --- Gráfico 2: Sinais de Pressão e Volume no Tempo (Antigo vs Atualizado) ---
    print("Gerando Figura 2: Sinais de Pressão e Volume no Tempo (Antigo vs Atualizado)...")
    fig2, ax2 = plt.subplots(2, 1, sharex=True, figsize=(12, 9))

    # Painel Superior: Pressões (tracejado = antigo, contínuo = novo)
    for sig_a, sig_n, cor, nome_var in [
        (P_lv_a, P_lv_n, "blue", "p_LV"),
        (P_la_a, P_la_n, "purple", "p_LA"),
        (P_ar_a, P_ar_n, "red", "p_AR_SYS"),
    ]:
        ax2[0].plot(t_a, sig_a, color=cor, linestyle="--", alpha=0.55, label=f"Antigo {nome_var}")
        ax2[0].plot(t_n, sig_n, color=cor, linestyle="-", label=f"Novo {nome_var}")

    ax2[0].set(title="Pressões ao Longo do Tempo (Antigo vs Atualizado)", ylabel="Pressão (mmHg)")
    ax2[0].legend(loc="upper right", ncol=2)
    ax2[0].grid(True, linestyle=":", alpha=0.7)

    # Painel Inferior: Volumes (tracejado = antigo, contínuo = novo)
    for sig_a, sig_n, cor, nome_var in [
        (V_lv_a, V_lv_n, "blue", "V_LV"),
        (V_la_a, V_la_n, "purple", "V_LA"),
    ]:
        ax2[1].plot(t_a, sig_a, color=cor, linestyle="--", alpha=0.55, label=f"Antigo {nome_var}")
        ax2[1].plot(t_n, sig_n, color=cor, linestyle="-", label=f"Novo {nome_var}")

    ax2[1].set(title="Volumes ao Longo do Tempo (Antigo vs Atualizado)", xlabel="Tempo (s)", ylabel="Volume (mL)")
    ax2[1].legend(loc="upper right", ncol=2)
    ax2[1].grid(True, linestyle=":", alpha=0.7)

    fig2.tight_layout()
    fig2.savefig(pasta_graficos / "figura2_sinais_tempo_antigo_vs_novo.png", dpi=300, bbox_inches="tight")
    plt.close(fig2)

    print(f"\nGráficos salvos em: {pasta_graficos.resolve()} | Tempo total: {time.time() - tempo_inicio:.2f} s")


if __name__ == "__main__":
    main()