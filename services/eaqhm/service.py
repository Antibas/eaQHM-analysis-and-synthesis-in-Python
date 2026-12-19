"""
Runs eaQHM analyses in a pool of worker processes and streams their progress.

The analysis is CPU-bound Python that holds the GIL for minutes, so it runs in
separate processes: the event loop stays responsive, and the pool size caps how
many analyses run at once. Progress comes back through a multiprocessing
Manager queue, and a Manager event cancels a running analysis.
"""
import asyncio
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from io import BytesIO
from multiprocessing import get_context
from queue import Empty
from typing import Awaitable, Callable, Optional, Set

from scipy.io.wavfile import read

from dtos.eaqhm import eaQHMAnalysisAndSynthesisInput
from services.eaqhm.functions import AnalysisCancelled
from services.eaqhm.worker import JobResult, run_job
from utils.constants import EAQHM_MAX_WORKERS, EAQHM_MAX_QUEUED, EAQHM_MAX_FILE_MB, EAQHM_MAX_SECONDS
from utils.logger import LOGGER

__all__ = ["InvalidInput", "ServiceBusy", "AnalysisCancelled", "JobResult",
           "start", "shutdown", "decode_wav", "run_analysis"]

MIN_SAMPLE_RATE = 8000

ProgressCallback = Callable[[dict], Awaitable[None]]


class InvalidInput(ValueError):
    '''The uploaded file cannot be analysed. The message can be shown to the client.'''


class ServiceBusy(RuntimeError):
    '''Every worker is busy and the waiting queue is full.'''


# "spawn" instead of the Linux default "fork": forking a server process that
# already runs threads (the event loop's executor, the scheduler) is unsafe.
_context = get_context("spawn")
_pool: Optional[ProcessPoolExecutor] = None
_manager = None
_active_jobs = 0
_cancel_events: Set = set()


def start():
    '''
    Starts the worker pool and the Manager process. Called at application startup;
    run_analysis also calls it, in case startup did not.
    '''
    global _pool, _manager
    if _manager is None:
        _manager = _context.Manager()
    if _pool is None:
        _pool = ProcessPoolExecutor(max_workers=EAQHM_MAX_WORKERS, mp_context=_context)
        LOGGER.info(f"eaQHM worker pool started with {EAQHM_MAX_WORKERS} workers.")


def shutdown():
    '''
    Cancels every analysis, waits for the workers to stop and stops the Manager.
    Called at application shutdown.
    '''
    global _pool, _manager
    for cancel in list(_cancel_events):
        cancel.set()
    if _pool is not None:
        _pool.shutdown(wait=True, cancel_futures=True)
        _pool = None
    if _manager is not None:
        _manager.shutdown()
        _manager = None
    LOGGER.info("eaQHM worker pool stopped.")


def decode_wav(data: bytes):
    '''
    Reads and checks an uploaded WAV file.

    Returns
    -------
    fs : int
        The sampling frequency in Hz.
    s : numpy.ndarray
        The mono signal, as read by scipy.io.wavfile.read.

    Raises
    ------
    InvalidInput
        If the file is too large, too long, not a WAV file, not mono, or its sampling frequency is too low.
    '''
    if len(data) > EAQHM_MAX_FILE_MB*1024*1024:
        raise InvalidInput(f"The file is larger than {EAQHM_MAX_FILE_MB:g} MB.")
    try:
        fs, s = read(BytesIO(data))
    except Exception as e:
        raise InvalidInput(f"The file is not a valid WAV file: {e}") from e
    if s.ndim == 2 and s.shape[1] == 1:
        s = s[:, 0]
    if s.ndim != 1:
        raise InvalidInput(f"Only mono files are supported, this one has {s.shape[1]} channels.")
    if fs < MIN_SAMPLE_RATE:
        raise InvalidInput(f"The sampling frequency must be at least {MIN_SAMPLE_RATE} Hz, this one is {fs} Hz.")
    if len(s) == 0:
        raise InvalidInput("The file has no samples.")
    if len(s)/fs > EAQHM_MAX_SECONDS:
        raise InvalidInput(f"The file is longer than {EAQHM_MAX_SECONDS:g} seconds.")
    return fs, s


def _get(queue, timeout: float):
    try:
        return queue.get(timeout=timeout)
    except Empty:
        return None


def _get_nowait(queue):
    try:
        return queue.get_nowait()
    except Empty:
        return None


def _consume_result(future: asyncio.Future):
    # Retrieves the outcome of a job nobody awaits any more (cancelled or abandoned),
    # so asyncio does not log "exception was never retrieved".
    if not future.cancelled():
        future.exception()


async def run_analysis(wav: bytes, params: eaQHMAnalysisAndSynthesisInput, on_progress: ProgressCallback,
                       include_components: bool = False) -> JobResult:
    '''
    Runs one analysis in the worker pool and awaits on_progress for each of its progress events.

    Events, in order:
    {"stage": "queued", "position": n}, only when every worker is busy; n is the
    position at submission and is not updated as earlier jobs finish;
    {"stage": "started", "maxAdaptations": n}, when a worker picks the job up;
    n is maxAdpt+1, the most adaptations that can run;
    then the events of eaQHMAnalysisAndSynthesisFromSignal ("pitch", "frames",
    "analysis", "interpolation", "adaptation", "done").

    If this coroutine is cancelled, or on_progress raises (for example because the
    client disconnected), the analysis is cancelled and the exception propagates.

    Parameters
    ----------
    wav : bytes
        The uploaded mono WAV file.
    params : eaQHMAnalysisAndSynthesisInput
        The analysis parameters.
    on_progress : async callable
        Awaited with each progress event dict.
    include_components : bool, optional
        Whether the result includes the per-frame components. They are large:
        about 3 values per harmonic for every `step` samples. The default is False.

    Raises
    ------
    InvalidInput
        If the file fails decode_wav's checks.
    ServiceBusy
        If every worker is busy and the waiting queue is full.
    AnalysisCancelled
        If the service shut down during the analysis.
    RuntimeError
        If a worker process died, for example when it ran out of memory.
    Exception
        Any error the analysis itself raised.
    '''
    global _active_jobs, _pool

    fs, s = decode_wav(wav)

    if _active_jobs >= EAQHM_MAX_WORKERS + EAQHM_MAX_QUEUED:
        raise ServiceBusy("The server is busy with other analyses. Try again later.")

    loop = asyncio.get_running_loop()
    _active_jobs += 1
    # Taken before the first await, so that jobs arriving together get distinct positions.
    position = _active_jobs - EAQHM_MAX_WORKERS
    future = None
    cancel = None
    try:
        if _pool is None or _manager is None:
            await asyncio.to_thread(start)
        queue, cancel = await asyncio.to_thread(lambda: (_manager.Queue(), _manager.Event()))
        _cancel_events.add(cancel)

        if position > 0:
            await on_progress({"stage": "queued", "position": position})

        future = loop.run_in_executor(_pool, run_job, s, fs, params.model_dump(),
                                      include_components, queue, cancel)
        future.add_done_callback(_consume_result)
        LOGGER.info(f"eaQHM analysis queued: {len(s)/fs:.2f} s at {fs} Hz, {params.model_dump()}")

        while True:
            event = await asyncio.to_thread(_get, queue, 0.25)
            if event is not None:
                await on_progress(event)
            elif future.done():
                break
        # The worker puts its last events just before it returns: forward any that
        # arrived between the last get and the done check.
        while (event := _get_nowait(queue)) is not None:
            await on_progress(event)

        result = future.result()
        LOGGER.info(f"eaQHM analysis finished: {max(result.srer):.2f} dB SRER in {result.time:.1f} s")
        return result
    except BrokenProcessPool as e:
        LOGGER.error(f"eaQHM worker pool broke: {e}")
        broken, _pool = _pool, None
        if broken is not None:
            broken.shutdown(wait=False, cancel_futures=True)
        raise RuntimeError("The analysis worker stopped unexpectedly.") from e
    except AnalysisCancelled:
        LOGGER.info("eaQHM analysis cancelled by shutdown.")
        raise
    except (asyncio.CancelledError, Exception) as e:
        if future is not None and not future.done():
            LOGGER.info(f"eaQHM analysis cancelled: {type(e).__name__}")
        raise
    finally:
        if future is not None and not future.done():
            try:
                cancel.set()
            except Exception as e:  # the Manager is already gone at shutdown
                LOGGER.warning(f"Could not cancel the eaQHM analysis: {e}")
            future.cancel()
        if cancel is not None:
            _cancel_events.discard(cancel)
        _active_jobs -= 1
