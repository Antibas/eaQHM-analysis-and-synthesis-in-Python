from fastapi import APIRouter, Depends, Header, Response, WebSocket, WebSocketDisconnect
from fastapi.responses import RedirectResponse
from models import Result
from dtos.eaqhm import eaQHMAnalysisAndSynthesisInput
from utils.constants import API_VERSION, VERSION_PREFIX
from utils import responseDescription
from utils.database import get_db
from sqlalchemy.orm import Session
import json

eaqhm_router = APIRouter(prefix=VERSION_PREFIX, tags=["eaQHM"])

@eaqhm_router.get("/help")
async def help():
    return Result(message="") # TODO add eaQHM documentation

@eaqhm_router.websocket("/eaqhm-analysis-and-synthesis")
async def eaQHMAnalysisAndSynthesis(websocket: WebSocket):
    try:
        data = await websocket.receive_text()

        print(f"Received: {data}")

        eaQHMinput: eaQHMAnalysisAndSynthesisInput = json.loads(data, object_hook=lambda d: eaQHMAnalysisAndSynthesisInput(**d))

        # while True:
        #     data = await websocket.receive_text()

        #     print(f"Received: {data}")

        #     eaQHMinput = eaQHMAnalysisAndSynthesisInput()

    except WebSocketDisconnect:
        print("Client disconnected")