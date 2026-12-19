from datetime import datetime
from models import Result
from fastapi import status

# from utils.authentication import verify_access_token
# from utils.constants import DB
from utils.logger import LOGGER

def db_healthcheck():
    message = f"Database healthcheck at {datetime.now()}"
    LOGGER.info(message)
    return Result(message=message)
    # try:
    #     DB.command("ping")
    #     LOGGER.info(message)
    #     return Result(message=message)
    # except Exception as e:
    #     LOGGER.error(f"{message}: {e}")
    #     return Result(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, message=message, error=e.__str__())

def api_healthcheck():
    message=f"API healthcheck at {datetime.now()}"
    LOGGER.info(message)
    return Result(message=message)