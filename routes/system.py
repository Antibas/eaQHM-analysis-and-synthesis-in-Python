"""
Contains all the endpoints responsible for generic system management and monitoring
"""
from fastapi import APIRouter, Depends, Header, Response
from fastapi.responses import RedirectResponse
from models import Result
from utils.constants import API_VERSION, VERSION_PREFIX
from services.system import db_healthcheck, api_healthcheck
from utils import responseDescription
from utils.database import get_db
from sqlalchemy.orm import Session

system_router = APIRouter(prefix=VERSION_PREFIX, tags=["System"])

@system_router.get("/version",
                   description="Returns the version of the API")
async def version():
    return API_VERSION

@system_router.get("/about",
                   description="Redirects to the APIs ReDocs")
async def about():
    return RedirectResponse(f'{VERSION_PREFIX}/help/redoc')

@system_router.get("/health",
                   description="Performs a health check in the API server of the system",
                   response_model=Result,
                   responses={
                        200: responseDescription("Success", 
                                                status_code=200, 
                                                message="Database healthcheck at 2025-02-26 11:08:06.943179\nAPI healthcheck at 2025-02-26 11:08:06.943736"
                                                ),
                        500: responseDescription("When any of the healthchecks fails",
                                                status_code=500,
                                                error="e.__str__()")
                      })
async def healthcheck(response: Response):
    result = api_healthcheck()
    if result.error:
        response.status_code = result.status_code
    return result

@system_router.get("/health/db", 
                   description="Performs a health check in the database of the system",
                   response_model=Result,
                   responses={
                        200: responseDescription("Success", 
                                                status_code=200, 
                                                message="Database healthcheck at 2025-02-26 11:08:06.943179"
                                                ),
                        500: responseDescription("When the healthcheck fails",
                                                status_code=500,
                                                error="e.__str__()")
                      })
async def database_healthcheck(response: Response, db: Session = Depends(get_db)):
    result = db_healthcheck(db)
    if result.error:
        response.status_code = result.status_code
    return result