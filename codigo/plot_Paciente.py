import argparse
import json
from pathlib import Path
import sys
from typing import Any

import matplotlib.pyplot as plt

RAIZ_PROJETO = Path(__file__).resolve().parent.parent
PASTA_SAIDA_GRAFICOS = RAIZ_PROJETO / "graficos" / "Pacientes"

PADRAO_NOME_FIGURA = "volume_tempo_paciente_{id}.png"
DPI_FIGURA = 300


# Converte um caminho relativo em absoluto tomando base como referência.
def resolver_caminho(caminho: str | Path, base: Path = RAIZ_PROJETO) -> Path:
    path = Path(caminho)
    return path if path.is_absolute() else (base / path).resolve()


# Resolve e cria (se não existir) o diretório de destino dos gráficos.
def preparar_pasta_saida(pasta_saida: str | Path = PASTA_SAIDA_GRAFICOS) -> Path:
    destino = resolver_caminho(pasta_saida)
    destino.mkdir(parents=True, exist_ok=True)
    return destino


# Carrega o ficheiro JSON clínico do paciente a partir de caminho relativo ou absoluto.
def carregar_dados_paciente(caminho_arquivo: str | Path) -> dict[str, Any]:
    caminho_completo = resolver_caminho(caminho_arquivo)
    if not caminho_completo.is_file():
        raise FileNotFoundError(
            f"Arquivo de paciente não encontrado: '{caminho_completo}'"
        )

    with open(caminho_completo, "r", encoding="utf-8") as f:
        return json.load(f)


# Gera o gráfico Volume x Tempo do paciente e guarda na pasta de saída configurada.
def gerar_grafico_volume(
    dados: dict[str, Any],
    pasta_saida: str | Path = PASTA_SAIDA_GRAFICOS,
) -> Path:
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


# Interpreta os argumentos via terminal e exibe instruções caso nenhum caminho seja informado.
def obter_argumentos() -> argparse.Namespace:
    nome_script = Path(sys.argv[0]).name
    parser = argparse.ArgumentParser(
        description="Gera o gráfico de Volume x Tempo a partir do JSON de um paciente.",
        epilog=(
            "Exemplos de uso:\n"
            f"  python {nome_script} data/paciente_C.json\n"
            f"  python {nome_script} data/paciente_C.json -o graficos/meu_modelo"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "caminho",
        nargs="?",
        help="Caminho do JSON do paciente relativo à raiz do projeto (ex: data/paciente_C.json).",
    )
    parser.add_argument(
        "-o",
        "--saida",
        default=str(PASTA_SAIDA_GRAFICOS),
        help=f"Pasta de saída para os gráficos (padrão: {PASTA_SAIDA_GRAFICOS}).",
    )

    args = parser.parse_args()
    if not args.caminho:
        print("Nenhum caminho de arquivo foi informado.\n")
        print("Como funciona o comando:")
        print(
            "  Este script lê o arquivo JSON clínico de um paciente (contendo 'volume_t' e 'volume')"
        )
        print("  e salva o gráfico Volume x Tempo em formato PNG.\n")
        parser.print_help()
        sys.exit(1)

    return args


# Executa a leitura dos dados do paciente e exporta o gráfico na pasta de destino.
def main(
    caminho_arquivo: str | Path,
    pasta_saida: str | Path = PASTA_SAIDA_GRAFICOS,
) -> Path:
    dados_paciente = carregar_dados_paciente(caminho_arquivo)
    arquivo_salvo = gerar_grafico_volume(dados_paciente, pasta_saida)
    print(f"Gráfico salvo com sucesso em: {arquivo_salvo}")
    return arquivo_salvo


if __name__ == "__main__":
    args = obter_argumentos()
    main(args.caminho, args.saida)