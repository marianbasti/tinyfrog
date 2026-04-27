import os

SERVER_HOST = "0.0.0.0"
SERVER_PORT = int(os.getenv("DASHBOARD_PORT", "8000"))
WS_PORT = int(os.getenv("WS_PORT", "8000"))

EMBEDDING_UPDATE_INTERVAL = int(os.getenv("EMBEDDING_INTERVAL", "5"))
GRADIENT_LOG_INTERVAL = int(os.getenv("GRADIENT_INTERVAL", "10"))

MAX_WS_CONNECTIONS = int(os.getenv("MAX_WS_CONNECTIONS", "10"))
METRIC_HISTORY_SIZE = int(os.getenv("METRIC_HISTORY_SIZE", "1000"))

DATA_DIR = os.getenv("DATA_DIR", "/mnt/inibioma")
MODEL_DIR = os.getenv("MODEL_DIR", "models")
