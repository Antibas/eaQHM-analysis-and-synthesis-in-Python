# -*- coding: utf-8 -*-
"""
Created on Sun Jan 31 17:16:16 2021

@author: Panagiotis Antivasis
"""
from fastapi import FastAPI
from uvicorn import run
from utils.constants import API_IP, API_PORT, VERSION_PREFIX, API_VERSION
from utils.logger import LOGGER
from utils.scheduler import SCHEDULER
from services.eaqhm import service as eaqhm_service

from routes.system import system_router
from routes.eaqhm import eaqhm_router

app = FastAPI(
    title="eaQHM Analysis and Synthesis",
    description="",
    version=API_VERSION,
    openapi_tags=[
        {
            "name": "System",
            "description": "Handles other system endpoints, such as healthchecks and cleanups.",
        },
        {
            "name": "eaQHM",
            "description": "Analyses and resynthesises speech with the extended adaptive Quasi-Harmonic Model. "
                           f"The analysis runs over a websocket, which these docs cannot show: GET {VERSION_PREFIX}/help "
                           "documents its protocol.",
        },
    ],
    on_startup=[
        lambda: SCHEDULER.start(),
        lambda: LOGGER.info("Scheduler started."),
        eaqhm_service.start,
    ],
    on_shutdown=[
        lambda: SCHEDULER.shutdown(),
        lambda: LOGGER.info("Scheduler stopped."),
        eaqhm_service.shutdown,
    ],
    openapi_url=f"{VERSION_PREFIX}/openapi.json",
    docs_url=f'{VERSION_PREFIX}/help/docs',
    redoc_url=f'{VERSION_PREFIX}/help/redoc',
)

app.include_router(system_router)
app.include_router(eaqhm_router)

if __name__ == "__main__":
    run("main:app", host=API_IP, port=API_PORT, reload=True)