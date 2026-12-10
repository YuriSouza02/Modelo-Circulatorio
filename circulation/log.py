import logging
from typing import Any

FORMATO_PADRAO_LOG = "%(asctime)s - %(levelname)s - %(message)s"


# Inicializa o sistema de logs da aplicação e silencia mensagens verbosas do Matplotlib.
def setup_logging(level: int = logging.INFO, **kwargs: Any) -> None:
    config = {"format": FORMATO_PADRAO_LOG, "force": True, **kwargs}
    logging.basicConfig(level=level, **config)
    logging.getLogger("matplotlib").setLevel(logging.WARNING)