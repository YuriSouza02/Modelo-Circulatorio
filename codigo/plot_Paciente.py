import argparse
import json
from pathlib import Path
import matplotlib.pyplot as plt

# ==============================================================================
# CONFIGURAÇÃO DA ORIGEM (RAIZ DO PROJETO)
# ==============================================================================
# Assume que este script está em uma subpasta (ex: codigo/).
# Se o script ficar diretamente na raiz do projeto, use: Path(__file__).resolve().parent
RAIZ_PROJETO = Path(__file__).resolve().parent.parent
PASTA_SAIDA_PADRAO = Path("../graficos/Pacientes/")


def resolver_caminho(caminho: str | Path, raiz: Path = RAIZ_PROJETO) -> Path:
    """
    Propósito: Resolver um caminho relativo tomando a pasta raiz do projeto
    como origem (mantém inalterado caso o caminho informado já seja absoluto).
    """
    path = Path(caminho)
    return path if path.is_absolute() else (raiz / path).resolve()


def carregar_dados_paciente(caminho_arquivo: str | Path) -> dict:
    """
    Propósito: Carregar e retornar o conteúdo do arquivo JSON do paciente a
    partir de um caminho relativo à raiz do projeto (ou absoluto).
    """
    caminho_completo = resolver_caminho(caminho_arquivo)

    if not caminho_completo.is_file():
        raise FileNotFoundError(
            f"Arquivo não encontrado em: '{caminho_completo}'"
        )

    with open(caminho_completo, "r", encoding="utf-8") as f:
        return json.load(f)


def gerar_grafico_volume(
    dados: dict,
    pasta_saida: str | Path = PASTA_SAIDA_PADRAO,
) -> Path:
    """
    Propósito: Gerar e salvar o gráfico de Volume x Tempo com linhas de
    referência EDV e ESV na pasta de saída (relativa à raiz do projeto).
    """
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
        ax.axhline(edv, color="tab:blue", ls="--", lw=1.2, alpha=0.8, label=f"EDV ({edv:.2f} mL)")
    if esv is not None:
        ax.axhline(esv, color="tab:red", ls="--", lw=1.2, alpha=0.8, label=f"ESV ({esv:.2f} mL)")

    ax.set_title(f"Paciente {paciente_id} - Volume x Tempo")
    ax.set_xlabel("Tempo (s)")
    ax.set_ylabel("Volume (mL)")
    ax.grid(True, linestyle=":", alpha=0.6)
    ax.legend()

    destino = resolver_caminho(pasta_saida)
    destino.mkdir(parents=True, exist_ok=True)
    caminho_arquivo = destino / f"volume_tempo_paciente_{paciente_id}.png"

    fig.tight_layout()
    fig.savefig(caminho_arquivo, dpi=300, bbox_inches="tight")
    plt.close(fig)

    return caminho_arquivo


def obter_argumentos() -> argparse.Namespace:
    """
    Propósito: Ler o caminho do JSON (e a pasta de saída opcional) passados
    como argumentos na linha de comando.
    """
    parser = argparse.ArgumentParser(
        description="Gera o gráfico de Volume x Tempo a partir do JSON de um paciente."
    )
    parser.add_argument(
        "caminho",
        help="Caminho do arquivo JSON relativo à raiz do projeto (ex: data/paciente_C.json).",
    )
    parser.add_argument(
        "-o",
        "--saida",
        default=str(PASTA_SAIDA_PADRAO),
        help="Pasta de saída relativa à raiz do projeto (padrão: graficos).",
    )
    return parser.parse_args()


def main(
    caminho_arquivo: str | Path,
    pasta_saida: str | Path = PASTA_SAIDA_PADRAO,
) -> Path:
    """
    Propósito: Executar o fluxo completo recebendo o caminho do JSON como
    parâmetro (pode ser chamado pelo terminal ou importado por outro script).
    """
    dados_paciente = carregar_dados_paciente(caminho_arquivo)
    arquivo_salvo = gerar_grafico_volume(dados_paciente, pasta_saida)
    print(f"Gráfico salvo com sucesso em: {arquivo_salvo}")
    return arquivo_salvo


if __name__ == "__main__":
    args = obter_argumentos()
    main(args.caminho, args.saida)