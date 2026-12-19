from os import getenv
from dotenv import load_dotenv

load_dotenv(override=True)


API_IP = getenv("API_IP", "localhost")
API_PORT=int(getenv("API_PORT", "8000"))
VERSION_PREFIX=getenv("VERSION_PREFIX", "/v1")
API_VERSION = getenv("API_VERSION")