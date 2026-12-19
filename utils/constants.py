from os import getenv
from dotenv import load_dotenv

load_dotenv(override=True)


API_IP = getenv("API_IP", "localhost")
API_PORT=int(getenv("API_PORT", "8000"))
VERSION_PREFIX=getenv("VERSION_PREFIX", "/v1")
API_VERSION = getenv("API_VERSION")

# eaQHM analysis limits
EAQHM_MAX_WORKERS = int(getenv("EAQHM_MAX_WORKERS", "2"))       # analyses running at once
EAQHM_MAX_QUEUED = int(getenv("EAQHM_MAX_QUEUED", "8"))         # analyses waiting for a worker
EAQHM_MAX_FILE_MB = float(getenv("EAQHM_MAX_FILE_MB", "16"))    # uvicorn's default websocket message limit is 16 MiB
EAQHM_MAX_SECONDS = float(getenv("EAQHM_MAX_SECONDS", "60"))    # longest audio accepted