# Running `eaQHMAnalysisAndSynthesis` over a WebSocket: Analysis

What has to change so that `services/eaqhm/functions.py::eaQHMAnalysisAndSynthesis` can be called from the websocket endpoint in `routes/eaqhm.py` and stream its progress to the client.

## 0. Things that break it right now

1. **The imports point to a folder that was deleted.** `services/eaqhm/functions.py` imports `eaqhm.structs`, `eaqhm.misc` and `eaqhm.SWIPE`, and `services/eaqhm/SWIPE.py:11` imports `eaqhm.misc`. The package moved from `eaqhm/` to `services/eaqhm/`, so these now fail with `ImportError`, and so does `test.py`. Switch to relative imports (`from .structs import ...`, `from .misc import ...`, `from .SWIPE import swipep`).
2. **No websocket library is installed.** The venv has plain `uvicorn==0.34.0` but neither `websockets` nor `wsproto`, so uvicorn will refuse websocket connections. Use `uvicorn[standard]==0.34.0` in `requirements.txt`, or add `websockets`.
3. **The router isn't registered.** `main.py` only includes `system_router`. Add `app.include_router(eaqhm_router)` and an "eaQHM" entry in `openapi_tags`.

## 1. Changes to `eaQHMAnalysisAndSynthesis`

### a) Report progress through a callback instead of `print`/`tqdm`

Add a `progress: Callable[[dict], None] | None = None` parameter and call it where the code currently prints or updates tqdm:

| Where | Event |
|---|---|
| after `swipep` (line 111) | `{"stage": "pitch", "done": True}` |
| after `voicedUnvoicedFrames` (line 125) | `{"stage": "frames"}` |
| analysis loop (line 176) | `{"stage": "analysis", "adaptation": a, "current": i, "total": No_ti}` |
| interpolation loop (line 346) | `{"stage": "interpolation", "adaptation": a, "current": k, "total": Kmax}` |
| after the SRER line (line 388) | `{"stage": "adaptation", "adaptation": a, "srer": float(SRER[a]), "time": ...}` |

**Throttle it.** `No_ti ≈ length / 15`, so 3 seconds of audio at 16 kHz is about 3,200 analysis steps per adaptation, times up to 11 adaptations. Only send when the integer percentage changes, or every N iterations.

The loop runs at most `maxAdpt + 1` times but may stop early when SRER stops improving. Base overall progress on `maxAdpt + 1` and send a final 100% when it finishes.

Then delete `printPrompts` and `loadingScreen`, or keep them only for CLI use. On a server, `print` should go to `LOGGER`.

### b) Make the run cancellable

If the client disconnects, the computation keeps going until it finishes, which wastes CPU. Pass in a `cancel` object (a `threading.Event` or `multiprocessing.Event`). Check `cancel.is_set()` at the top of each `for i, tith` / `for k` iteration and raise a custom `AnalysisCancelled`. The simplest version is to raise it from inside the progress callback itself.

### c) Accept audio data, not just a file path

Line 86 does `read(speechFile)`. `scipy.io.wavfile.read` also accepts a file-like object, so `io.BytesIO(uploaded_bytes)` works as is, and `swipep` never actually uses its `speechFile` argument. The cleaner option is to split the function:

- `eaQHMAnalysisAndSynthesis(speechFile, ...)`: a thin wrapper that reads the file, kept for `test.py`.
- `eaqhm_from_signal(s, fs, ...)`: the actual pipeline, used by the service.

### d) Validate the input

- **Stereo:** `transpose1dArray(s / normalize)` assumes the file is mono. Reject or downmix when `s.ndim > 1`.
- **Non-int16 formats:** `normalize = 32768` assumes int16. A float32 wav gets divided by 32768 and becomes near-silence, and int32 overflows the range. Scale by `s.dtype` instead.
- **Size limits:** set a maximum duration or file size for server use. Runtime grows with length × Kmax × adaptations.
- **`gender` from JSON:** a tuple arrives as a list, but the code only checks `isinstance(gender, tuple)`. Accept `list` as well.

### e) Don't change warning settings for the whole server

`filterwarnings("ignore")` on line 83 turns warnings off globally for the entire server process. Wrap the body in `with warnings.catch_warnings(): warnings.simplefilter("ignore")` instead.

### f) Make the return value serializable

- `s_recon` is a float ndarray, `SRER` holds numpy floats, and `DetComponents` holds arrays. None of these can be sent as JSON directly.
- **Existing bug:** line 409 sets `.amplitudes`, but `Deterministic` stores amplitudes as `ak`. So `ak` stays `[]` and a stray `amplitudes` attribute is created. Fix that, and add a `to_dict()` that calls `.tolist()`.
- **Sending the reconstruction:** `s_recon` has one value per sample, so don't put it in JSON. Either send it as a binary frame (`websocket.send_bytes` with WAV bytes written to a `BytesIO` through `scipy.io.wavfile.write`), or save it under `files/` (already in `.dockerignore`) or the DB and send back an id or URL.

## 2. `SWIPE.py`

Line 66 calls **`matplotlib.pyplot.specgram`**, and the file imports `pylab`. On a server that is a real problem:

- It draws an image onto the current pyplot figure on every call. That leaks memory in a long-running process, isn't thread-safe, and needs a GUI backend.
- Replace it with `matplotlib.mlab.specgram`, which returns the same `(spec, freqs, t)` and draws nothing, and drop the `im` output. Or use `scipy.signal.spectrogram`.
- Replace the `pylab` imports with their numpy equivalents (`numpy.linalg.norm`, `numpy.nan`, `numpy.fix`, `polyval`, `polyfit`). Then the service doesn't need matplotlib at all, which also makes the Alpine image smaller.

## 3. Running it from the websocket without blocking the server

The function is CPU-bound, mostly a pure-Python loop that holds the GIL. Calling it directly inside `async def` would freeze the whole server for minutes.

**Option A (simplest): a thread.**

```python
loop = asyncio.get_running_loop()
q: asyncio.Queue = asyncio.Queue()
cancel = threading.Event()
cb = lambda ev: loop.call_soon_threadsafe(q.put_nowait, ev)
task = loop.run_in_executor(
    None,
    partial(eaqhm_from_signal, s, fs, gender=..., progress=cb, cancel=cancel),
)
# loop: await q.get() → websocket.send_json(ev), until task.done()
```

The catch is the GIL. While a job runs, other requests slow down noticeably, health checks included.

**Option B (recommended): a process pool.** Use a `ProcessPoolExecutor(max_workers=N)` with a `multiprocessing.Manager().Queue()` for progress and a `Manager().Event()` for cancelling. On the async side, read the queue with `await asyncio.to_thread(q.get, timeout=...)`. The event loop stays responsive, and `max_workers` also caps how many analyses run at once.

Either way, **limit concurrency** (pool size or an `asyncio.Semaphore`). Otherwise anyone can start enough jobs to saturate the CPU.

## 4. The route (`routes/eaqhm.py`)

The current stub has no `websocket: WebSocket` parameter, so it can't do anything yet. A suggested protocol:

1. `await websocket.accept()`
2. The client sends JSON parameters: `{"gender": ..., "step": 15, "maxAdpt": 10, ...}`. Validate them with a Pydantic model in `models/`.
3. The client sends the wav as one binary frame (`receive_bytes`). Enforce the size limit here.
4. The server streams `{"type": "progress", ...}` messages, then sends `{"type": "result", "SRER": [...], "time": ...}` plus a binary frame with the reconstructed wav, then closes with code 1000.
5. Errors: send `{"type": "error", ...}` and close with 1011, or 1003/1008 for invalid input.
6. `except WebSocketDisconnect:` call `cancel.set()` so the worker stops.

Keep the job logic (executor, queue, serialization) in `services/eaqhm/` (for example `services/eaqhm/service.py`). The route should only handle the websocket protocol, the same split as between `routes/system.py` and `services/system.py`.

Also clean up:

- Drop the unused imports in the route file.
- Write the `/help` text. Websocket endpoints don't appear in `/help/docs` (OpenAPI), so `/help` is the only place the message protocol will be documented.

## 5. An alternative worth considering

Postgres and a scheduler are already in place, so the upload can be separated from the progress stream:

1. `POST /eaqhm/jobs` uploads the file and returns a `job_id`.
2. `WS /eaqhm/jobs/{id}` streams progress.
3. `GET /eaqhm/jobs/{id}/result` downloads the result.

A dropped connection then doesn't lose a long run: the client reconnects and keeps getting progress, and results are saved. It's more work. If that isn't needed, the single-websocket design above is fine.

## Suggested order

1. Fix the imports and the `uvicorn[standard]` requirement, then check that `test.py` runs.
2. Replace `pyplot.specgram` / `pylab` in `SWIPE.py`.
3. Add the progress callback and cancel check, the signal-based entry point, input validation, scoped warnings, and the `ak` fix.
4. Write the service (process pool, queue, serialization).
5. Write the websocket route, register the router, and document the protocol in `/help`.
