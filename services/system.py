from datetime import datetime
from models import Result
from fastapi import status
from sqlalchemy import text
from sqlalchemy.orm import Session

from utils.logger import LOGGER
from utils.database import SessionLocal

def db_healthcheck(db: Session | None = None):
    message = f"Database healthcheck at {datetime.now()}"
    owns_session = db is None
    if owns_session:
        db = SessionLocal()
    try:
        db.execute(text("SELECT 1"))
        LOGGER.info(message)
        return Result(message=message)
    except Exception as e:
        LOGGER.error(f"{message}: {e}")
        return Result(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, message=message, error=e.__str__())
    finally:
        if owns_session:
            db.close()

def api_healthcheck():
    message=f"API healthcheck at {datetime.now()}"
    LOGGER.info(message)
    return Result(message=message)