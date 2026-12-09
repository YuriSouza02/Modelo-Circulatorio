from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt

# ==============================================================================
# 1. CONFIGURAÇÃO DE DIRETÓRIOS E PASTAS DE SAÍDA (PONTO PRINCIPAL)
# ==============================================================================
# Estrutura esperada do projeto:
#   Modelo Circulatorio/               <-- RAIZ_PROJETO
#   ├── codigo/plot_Paciente.py        <-- este script
#   ├── data/paciente_<ID>.json        <-- entrada padrão
#   └── graficos/Pacientes/            <-- saída padrão das figuras

RAIZ_PROJETO = Path(__file__).resolve().parent.parent

PASTA_DADOS_PADRAO = RAIZ_PROJETO / "data"
PASTA_SAIDA_GRAFICOS = RAIZ_PROJETO / "graficos" / "Pacientes"

PADRAO_NOME_FIGURA = "volume_tempo_paciente_{id}.png"
DPI_FIGURA = 300


# ==============================================================================
# 2. GERENCIAMENTO E RESOLUÇÃO DE CAMINHOS DE ENTRADA E SAÍDA
# ==============================================================================


def resolver_caminho(caminho: str | Path, base: Path = RAIZ_PROJETO) -> Path:
    """Converter um caminho relativo em absoluto tomando `base` como referência."""
    path = Path(caminho)
    return path if path.is_absolute() else (base / path).resolve()


def preparar_pasta_saida(pasta_saida: str | Path = PASTA_SAIDA_GRAFICOS) -> Path:
    """Resolver e criar (se não existir) o diretório de destino dos resultados."""
    destino = resolver_caminho(pasta_saida)
    destino.mkdir(parents=True, exist_ok=True)
    return destino


# ==============================================================================
# 3. LEITURA DE DADOS E EXPORTAÇÃO DOS GRÁFICOS
# ==============================================================================


def carregar_dados_paciente(caminho_arquivo: str | Path) -> dict[str, Any]:
    """Carregar o JSON clínico do paciente a partir de caminho relativo ou absoluto."""
    caminho_completo = resolver_caminho(caminho_arquivo)
    if not caminho_completo.is_file():
        raise FileNotFoundError(
            f"Arquivo de paciente não encontrado: '{caminho_completo}'"
        )

    with open(caminho_completo, "r", encoding="utf-8") as f:
        return json.load(f)


def gerar_grafico_volume(
    dados: dict[str, Any],
    pasta_saida: str | Path = PASTA_SAIDA_GRAFICOS,
) -> Path:
    """Gerar o gráfico Volume x Tempo e salvar na pasta de saída configurada."""
    paciente_id = dados["id"]
    tempo = dados["volume_t"]
    volume = dados["volume"]
    edv = dados.get("EDV")
    esv = dados.get("ESV")

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.plot(
        tempo,
        volume,
        color="black",
        lw=2,
        marker="o",
        markersize=3.5,
        label="Curva de Volume",
    )

    if edv is not None:
        ax.axhline(
            edv,
            color="tab:blue",
            ls="--",
            lw=1.2,
            alpha=0.8,
            label=f"EDV ({edv:.2f} mL)",
        )
    if esv is not None:
        ax.axhline(
            esv,
            color="tab:red",
            ls="--",
            lw=1.2,
            alpha=0.8,
            label=f"ESV ({esv:.2f} mL)",
        )

    ax.set(
        title=f"Paciente {paciente_id} - Volume x Tempo",
        xlabel="Tempo (s)",
        ylabel="Volume (mL)",
    )
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend()

    destino = preparar_pasta_saida(pasta_saida)
    caminho_arquivo = destino / PADRAO_NOME_FIGURA.format(id=paciente_id)

    fig.tight_layout()
    fig.savefig(caminho_arquivo, dpi=DPI_FIGURA, bbox_inches="tight")
    plt.close(fig)

    return caminho_arquivo


# ==============================================================================
# 4. INTERFACE DE LINHA DE COMANDO (CLI) E EXECUÇÃO
# ==============================================================================


def obter_argumentos() -> argparse.Namespace:
    """Interpretar o arquivo de entrada e a pasta de saída opcional via terminal."""
    parser = argparse.ArgumentParser(
        description="Gera o gráfico de Volume x Tempo a partir do JSON de um paciente."
    )
    parser.add_argument(
        "caminho",
        help="Caminho do JSON do paciente relativo à raiz do projeto (ex: data/paciente_C.json).",
    )
    parser.add_argument(
        "-o",
        "--saida",
        default=str(PASTA_SAIDA_GRAFICOS),
        help=f"Pasta de saída para os gráficos (padrão: {PASTA_SAIDA_GRAFICOS}).",
    )
    return parser.parse_args()


def main(
    caminho_arquivo: str | Path,
    pasta_saida: str | Path = PASTA_SAIDA_GRAFICOS,
) -> Path:
    """Executar a leitura do paciente e exportar o gráfico na pasta de destino."""
    dados_paciente = carregar_dados_paciente(caminho_arquivo)
    arquivo_salvo = gerar_grafico_volume(dados_paciente, pasta_saida)
    print(f"Gráfico salvo com sucesso em: {arquivo_salvo}")
    return arquivo_salvo


if __name__ == "__main__":
    args = obter_argumentos()
    main(args.caminho, args.saida)
