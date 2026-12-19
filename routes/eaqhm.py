from fastapi import APIRouter, Depends, Header, Response
from fastapi.responses import RedirectResponse
from models import Result
from utils.constants import API_VERSION, VERSION_PREFIX
from utils import responseDescription
from utils.database import get_db
from sqlalchemy.orm import Session

eaqhm_router = APIRouter(prefix=VERSION_PREFIX, tags=["eaQHM"])

@eaqhm_router.get("/help")
async def help():
    return Result(message="") # TODO add eaQHM documentation

@eaqhm_router.websocket("/eaqhm-analysis-and-synthesis")
async def eaQHMAnalysisAndSynthesis():
    pass