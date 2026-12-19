"""
Runs in the worker processes of services.eaqhm.service: one eaQHM analysis per call.
Kept apart from service.py so that the workers import only the analysis code.
"""
from dataclasses import dataclass
from io import BytesIO
from typing import List, Optional

from numpy import float32
from scipy.io.wavfile import write

from .functions import eaQHMAnalysisAndSynthesisFromSignal


@dataclass
class JobResult:
    wav: bytes
    '''The reconstructed signal, as a float32 mono WAV file.'''
    fs: int
    '''The sampling frequency in Hz.'''
    srer: List[float]
    '''The SRER in dB of every adaptation that ran, including a last one that did not improve.'''
    adaptations: int
    '''The number of adaptations kept; the reconstruction is that of srer[adaptations-1].'''
    time: float
    '''The analysis time in seconds.'''
    components: Optional[List[dict]] = None
    '''The per-frame Deterministic components as dicts, when they were asked for.'''


def run_job(s, fs: int, params: dict, include_components: bool, queue, cancel) -> JobResult:
    '''
    Runs eaQHMAnalysisAndSynthesisFromSignal, putting its progress events on queue.

    Parameters
    ----------
    s : array_like
        The mono signal, as read by scipy.io.wavfile.read.
    fs : int
        The sampling frequency in Hz.
    params : dict
        Keyword arguments for eaQHMAnalysisAndSynthesisFromSignal.
    include_components : bool
        Whether to return the per-frame components.
    queue : multiprocessing Manager Queue
        Receives every progress event, starting with {"stage": "started", "maxAdaptations": maxAdpt+1}.
    cancel : multiprocessing Manager Event
        Stops the analysis with AnalysisCancelled when set.
    '''
    queue.put({"stage": "started", "maxAdaptations": params.get("maxAdpt", 10) + 1})

    s_recon, SRER, DetComponents, endTime = eaQHMAnalysisAndSynthesisFromSignal(
        s, fs, **params, printPrompts=False, loadingScreen=False,
        progress=queue.put, cancel=cancel)

    wav = BytesIO()
    write(wav, fs, float32(s_recon))

    srer = [float(x) for x in SRER]

    return JobResult(
        wav=wav.getvalue(),
        fs=int(fs),
        srer=srer,
        adaptations=srer.index(max(srer)) + 1,
        time=float(endTime),
        components=[d.to_dict() for d in DetComponents] if include_components else None,
    )
