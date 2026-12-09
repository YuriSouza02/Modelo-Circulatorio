from __future__ import annotations

import logging
from typing import Any

# ==============================================================================
# CONFIGURAÇÕES PADRÃO DE LOG
# ==============================================================================
FORMATO_PADRAO_LOG = "%(asctime)s - %(levelname)s - %(message)s"


# ==============================================================================
# CONFIGURAÇÃO DO SISTEMA DE LOGS
# ==============================================================================


def setup_logging(level: int = logging.INFO, **kwargs: Any) -> None:
    """
    Propósito: Inicializar e padronizar o sistema de logs do Python para a
    aplicação, configurando o nível mínimo de mensagens exibidas, o formato
    de saída e silenciando logs verbosos do Matplotlib.

    Parâmetros:
        level: Nível mínimo de severidade exibido (padrão: logging.INFO).
        **kwargs: Argumentos adicionais repassados diretamente para
            `logging.basicConfig` (ex.: `filename`, `filemode`, `force`).
    """
    config = dict(kwargs)
    config.setdefault("format", FORMATO_PADRAO_LOG)
    config.setdefault("force", True)

    logging.basicConfig(level=level, **config)

    # Evita poluição no terminal com mensagens internas de debug/info do Matplotlib
    logging.getLogger("matplotlib").setLevel(logging.WARNING)
