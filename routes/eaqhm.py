"""
Contains the endpoints of the eaQHM analysis and synthesis
"""
import asyncio
import json

from fastapi import APIRouter, Query, WebSocket, WebSocketDisconnect, status
from pydantic import ValidationError

from dtos.eaqhm import eaQHMAnalysisAndSynthesisInput
from models import Result
from services.eaqhm import service
from utils import responseDescription
from utils.constants import VERSION_PREFIX, EAQHM_MAX_FILE_MB, EAQHM_MAX_SECONDS, \
    EAQHM_MAX_WORKERS, EAQHM_MAX_QUEUED
from utils.logger import LOGGER

eaqhm_router = APIRouter(prefix=VERSION_PREFIX, tags=["eaQHM"])

WEBSOCKET_PATH = "/eaqhm-analysis-and-synthesis"
RECEIVE_TIMEOUT = 60  # seconds to wait for the parameters, and then for the file


def _protocol():
    return {
        "endpoint": f"ws://<host>{VERSION_PREFIX}{WEBSOCKET_PATH}?includeComponents=false",
        "query": {
            "includeComponents": "Optional, default false. Also return the per-frame components "
                                 "(a0, and ak, frange, pk per harmonic). They are large: about 1 MB per second of audio "
                                 "in one message, so clients that limit the size of incoming messages must raise "
                                 "that limit (e.g. max_size=None in the Python websockets library, whose default is 1 MiB).",
        },
        "client_messages": [
            "1. Text: the analysis parameters as JSON. Every field is optional; send {} for the defaults. "
            "See 'parameters'.",
            "2. Binary: the WAV file.",
            "Optional, during the analysis. Text: {\"type\": \"cancel\"} stops it.",
        ],
        "server_messages": {
            "progress": "Text: {\"type\": \"progress\", \"stage\": ..., ...}. Stages, in order: "
                        "queued (only when every worker is busy; position), started (maxAdaptations), pitch, frames, "
                        "then per adaptation analysis and interpolation (adaptation, current, total, percent; "
                        "at most once per percent) and adaptation (adaptation, srer, improved, time), "
                        "and finally done (srer, adaptations, time). The analysis stops early at the first adaptation "
                        "whose SRER does not improve (improved: false), so fewer than maxAdaptations may run.",
            "result": "Text: {\"type\": \"result\", \"fs\", \"srer\" (dB, one per adaptation run), "
                      "\"adaptations\" (the number kept), \"time\" (seconds), \"components\" (only with includeComponents)}, "
                      "followed by one binary message: the reconstructed signal as a float32 mono WAV file. "
                      "The server then closes with code 1000.",
            "cancelled": "Text: {\"type\": \"cancelled\"}, after a cancel request. The server then closes with code 1000.",
            "error": "Text: {\"type\": \"error\", \"error\": \"<message>\"}. The server then closes with the code below.",
        },
        "close_codes": {
            "1000": "Finished, or cancelled by the client.",
            "1001": "The server is shutting down.",
            "1003": "A message of the wrong kind: text where binary was expected, or the reverse.",
            "1008": "Invalid parameters or file, or nothing received for "
                    f"{RECEIVE_TIMEOUT} seconds.",
            "1011": "The analysis failed.",
            "1013": "The server is busy; try again later.",
        },
        "limits": {
            "max_file_mb": EAQHM_MAX_FILE_MB,
            "max_seconds": EAQHM_MAX_SECONDS,
            "min_sampling_frequency_hz": service.MIN_SAMPLE_RATE,
            "channels": 1,
            "concurrent_analyses": EAQHM_MAX_WORKERS,
            "queued_analyses": EAQHM_MAX_QUEUED,
        },
        "parameters": eaQHMAnalysisAndSynthesisInput.model_json_schema(),
    }


@eaqhm_router.get("/help",
                  description="Documents the eaQHM analysis and synthesis websocket, "
                              "which the OpenAPI docs cannot show: its endpoint, messages, close codes, limits "
                              "and parameters.",
                  response_model=Result,
                  responses={
                      200: responseDescription("Success",
                                               message="eaQHM analysis and synthesis websocket protocol",
                                               items={"endpoint": f"ws://<host>{VERSION_PREFIX}{WEBSOCKET_PATH}",
                                                      "...": "..."})
                  })
async def help():
    return Result(message="eaQHM analysis and synthesis websocket protocol", items=_protocol())


class _ClientError(Exception):
    '''A client mistake: reported to the client, then the socket is closed with code.'''
    def __init__(self, message: str, code: int = status.WS_1008_POLICY_VIOLATION):
        super().__init__(message)
        self.message = message
        self.code = code


async def _receive(websocket: WebSocket, kind: str, what: str):
    '''
    Receives one message of kind "text" or "bytes".
    '''
    try:
        message = await asyncio.wait_for(websocket.receive(), RECEIVE_TIMEOUT)
    except asyncio.TimeoutError:
        raise _ClientError(f"No {what} received for {RECEIVE_TIMEOUT} seconds.")
    if message["type"] == "websocket.disconnect":
        raise WebSocketDisconnect(message.get("code", status.WS_1000_NORMAL_CLOSURE))
    value = message.get(kind)
    if value is None:
        expected = "a text" if kind == "text" else "a binary"
        raise _ClientError(f"Expected {expected} message with the {what}.", status.WS_1003_UNSUPPORTED_DATA)
    return value


def _parse_parameters(text: str) -> eaQHMAnalysisAndSynthesisInput:
    try:
        return eaQHMAnalysisAndSynthesisInput.model_validate_json(text)
    except ValidationError as e:
        errors = "; ".join(f"{'.'.join(str(p) for p in err['loc']) or 'parameters'}: {err['msg']}"
                           for err in e.errors())
        raise _ClientError(f"Invalid parameters: {errors}")


async def _watch_client(websocket: WebSocket) -> str:
    '''
    Returns "disconnected" when the client disconnects, or "cancelled" when it sends
    {"type": "cancel"}. Other messages are ignored.
    '''
    while True:
        message = await websocket.receive()
        if message["type"] == "websocket.disconnect":
            return "disconnected"
        text = message.get("text")
        if text:
            try:
                request = json.loads(text)
            except ValueError:
                continue
            if isinstance(request, dict) and request.get("type") == "cancel":
                return "cancelled"


async def _analyse(websocket: WebSocket, wav: bytes, params: eaQHMAnalysisAndSynthesisInput,
                   include_components: bool):
    '''
    Runs the analysis, streaming its progress, until it finishes or the client
    disconnects or cancels. Returns the JobResult, or None if the client stopped it.
    '''
    async def send_progress(event: dict):
        await websocket.send_json({"type": "progress", **event})

    analysis = asyncio.create_task(service.run_analysis(wav, params, send_progress, include_components))
    watcher = asyncio.create_task(_watch_client(websocket))
    try:
        done, _ = await asyncio.wait({analysis, watcher}, return_when=asyncio.FIRST_COMPLETED)
        if analysis in done:
            return analysis.result()

        reason = watcher.result()
        LOGGER.info(f"eaQHM websocket: client {reason}, stopping the analysis.")
        analysis.cancel()
        await asyncio.gather(analysis, return_exceptions=True)
        if reason == "cancelled":
            await websocket.send_json({"type": "cancelled"})
            await websocket.close(status.WS_1000_NORMAL_CLOSURE)
        return None
    finally:
        pending = [task for task in (analysis, watcher) if not task.done()]
        for task in pending:
            task.cancel()
        await asyncio.gather(*pending, return_exceptions=True)


async def _fail(websocket: WebSocket, message: str, code: int):
    '''Sends an error message and closes the socket, if the client is still there.'''
    try:
        await websocket.send_json({"type": "error", "error": message})
        await websocket.close(code)
    except Exception:
        pass


@eaqhm_router.websocket(WEBSOCKET_PATH)
async def eaQHMAnalysisAndSynthesis(websocket: WebSocket,
                                    include_components: bool = Query(False, alias="includeComponents")):
    await websocket.accept()
    try:
        params = _parse_parameters(await _receive(websocket, "text", "parameters"))
        wav = await _receive(websocket, "bytes", "WAV file")

        result = await _analyse(websocket, wav, params, include_components)
        if result is None:
            return

        message = {
            "type": "result",
            "fs": result.fs,
            "srer": result.srer,
            "adaptations": result.adaptations,
            "time": result.time,
        }
        if include_components:
            message["components"] = result.components
        await websocket.send_json(message)
        await websocket.send_bytes(result.wav)
        await websocket.close(status.WS_1000_NORMAL_CLOSURE)
    except WebSocketDisconnect:
        LOGGER.info("eaQHM websocket: client disconnected.")
    except _ClientError as e:
        await _fail(websocket, e.message, e.code)
    except service.InvalidInput as e:
        await _fail(websocket, str(e), status.WS_1008_POLICY_VIOLATION)
    except service.ServiceBusy as e:
        await _fail(websocket, str(e), status.WS_1013_TRY_AGAIN_LATER)
    except service.AnalysisCancelled:
        await _fail(websocket, "The server is shutting down.", status.WS_1001_GOING_AWAY)
    except Exception:
        LOGGER.exception("eaQHM websocket: the analysis failed.")
        await _fail(websocket, "The analysis failed.", status.WS_1011_INTERNAL_ERROR)
