import logging

# ==============================================================================
# CONFIGURAÇÕES PADRÃO DE LOG
# ==============================================================================
FORMATO_PADRAO_LOG = "%(asctime)s - %(levelname)s - %(message)s"


# ==============================================================================
# CONFIGURAÇÃO DO SISTEMA DE LOGS
# ==============================================================================


def setup_logging(level: int = logging.INFO, **kwargs) -> None:
    """
    Propósito: Inicializar e padronizar o sistema de logs do Python para a
    aplicação, configurando o nível mínimo de mensagens exibidas, o formato
    de saída (data/hora, nível e texto) e silenciando logs verbosos do Matplotlib.

    Parâmetros:
        level: Nível mínimo de severidade exibido (padrão: logging.INFO).
        **kwargs: Argumentos extras mantidos para compatibilidade de assinatura.
    """
    logging.basicConfig(level=level, format=FORMATO_PADRAO_LOG)

    # Evita poluição no terminal com mensagens internas de debug/info do Matplotlib
    logging.getLogger("matplotlib").setLevel(logging.WARNING)