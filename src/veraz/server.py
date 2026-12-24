"""Local web interface. It listens on this computer only and keeps nothing on disk."""

import logging
import secrets
import threading
from collections import OrderedDict
from collections.abc import Awaitable, Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from fastapi import FastAPI, HTTPException, Request, Response, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from numpy.typing import NDArray
from pydantic import BaseModel
from starlette.middleware.trustedhost import TrustedHostMiddleware

from veraz.photo import Photo, UnsupportedImage, read_mask, read_photo, write_png
from veraz.pipeline import Engine, Options, analyse, restore
from veraz.priors import Cancelled, best_device
from veraz.report import describe, describe_analysis, difference_png, result_png
from veraz.weights import FACE_MODELS, WeightsError, is_installed

log = logging.getLogger("veraz")

MAX_UPLOAD = 100 * 1024 * 1024
_KEPT_PHOTOS = 4
_STATIC = Path(__file__).parent / "static"
_LOCAL = ("127.0.0.1", "localhost")


class RestoreRequest(BaseModel):
    noise: float | None = None
    jpeg: bool = True
    rebuild: float = 0.0
    invented: float = 1.0
    faces: bool = True
    repair: bool = False
    scale: int = 1
    blur: float = 0.0
    engine: Engine = "auto"


@dataclass
class Job:
    photo: Photo
    images: dict[str, bytes]
    mask: NDArray[np.bool_] | None = None
    state: Literal["ready", "working", "done", "failed"] = "ready"
    progress: float = 0.0
    error: str = ""
    report: dict[str, Any] | None = None
    cancel: threading.Event = field(default_factory=threading.Event)


class Workshop:
    """Holds the last few photos and restores them one at a time."""

    def __init__(self) -> None:
        self._jobs: OrderedDict[str, Job] = OrderedDict()
        self._lock = threading.Lock()
        self._worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="restore")

    def add(self, photo: Photo) -> tuple[str, Job]:
        job = Job(photo, {"before": write_png(photo)})
        key = secrets.token_urlsafe(12)
        with self._lock:
            self._jobs[key] = job
            while len(self._jobs) > _KEPT_PHOTOS:
                _, oldest = self._jobs.popitem(last=False)
                oldest.cancel.set()
        return key, job

    def get(self, key: str) -> Job:
        with self._lock:
            job = self._jobs.get(key)
        if job is None:
            raise HTTPException(404, "Esa foto ya no está abierta. Vuelve a cargarla.")
        return job

    def start(self, job: Job, options: Options, repair: bool) -> None:
        with self._lock:
            if job.state == "working":
                raise HTTPException(409, "Esa foto ya se está procesando.")
            job.state, job.progress, job.error, job.report = "working", 0.0, "", None
            job.cancel = threading.Event()
        self._worker.submit(self._run, job, options, job.mask if repair else None)

    def close(self) -> None:
        with self._lock:
            for job in self._jobs.values():
                job.cancel.set()
        self._worker.shutdown(cancel_futures=True)

    @staticmethod
    def _run(job: Job, options: Options, mask: NDArray[np.bool_] | None) -> None:
        def report_progress(done: float) -> None:
            if job.cancel.is_set():
                raise Cancelled
            job.progress = done

        try:
            result = restore(job.photo, options, mask, report_progress)
            job.images["after"] = result_png(result)
            job.images["difference"] = difference_png(result)
            job.report = describe(result)
            job.state = "done"
        except Cancelled:
            job.state = "ready"
        except (ValueError, WeightsError) as error:
            job.error, job.state = str(error), "failed"
        except (MemoryError, torch.cuda.OutOfMemoryError):
            job.error = "No hay memoria suficiente. Prueba con una ampliación menor o con el motor rápido."
            job.state = "failed"
        except Exception:
            log.exception("restoration failed")
            job.error = "Algo falló al procesar la foto. El detalle está en la ventana donde se ejecuta Veraz."
            job.state = "failed"


def read[T](file: UploadFile, parse: Callable[[bytes], T]) -> T:
    data = file.file.read(MAX_UPLOAD + 1)
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, f"El archivo supera los {MAX_UPLOAD >> 20} MB.")
    try:
        return parse(data)
    except UnsupportedImage as error:
        message = str(error)
        raise HTTPException(422, message[0].upper() + message[1:] + ".") from error


def create_app() -> FastAPI:
    app = FastAPI(title="Veraz", docs_url=None, redoc_url=None, openapi_url=None)
    workshop = Workshop()
    app.router.add_event_handler("shutdown", workshop.close)
    # Other web pages open in the browser must not reach this server.
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=list(_LOCAL))

    @app.middleware("http")
    async def only_this_page(request: Request, call_next: Callable[[Request], Awaitable[Response]]) -> Response:
        origin = request.headers.get("origin")
        if origin and origin != f"{request.url.scheme}://{request.headers.get('host')}":
            return Response("Origen no permitido", 403)
        response = await call_next(request)
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; img-src 'self' blob:; frame-ancestors 'none'"
        )
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Cache-Control"] = "no-store"
        return response

    @app.get("/api/system")
    def system() -> dict[str, Any]:
        device = best_device()
        gpu = torch.cuda.get_device_name() if device.type == "cuda" else None
        return {
            "gpu": gpu,
            "engines": [*(name for name in ("drunet", "ffdnet") if is_installed(name)), "tv"],
            "rebuild": is_installed("realesrgan"),
            "faces": all(map(is_installed, FACE_MODELS)),
        }

    @app.post("/api/photos")
    def upload(file: UploadFile) -> dict[str, Any]:
        photo = read(file, read_photo)
        key, _ = workshop.add(photo)
        height, width = photo.pixels.shape[:2]
        if photo.orientation >= 5:
            height, width = width, height
        return {"id": key, "width": width, "height": height, "analysis": describe_analysis(analyse(photo))}

    @app.post("/api/photos/{key}/mask", status_code=202)
    def mark_damage(key: str, file: UploadFile) -> None:
        job = workshop.get(key)
        job.mask = read(file, lambda data: read_mask(data, job.photo))

    @app.post("/api/photos/{key}/restore", status_code=202)
    def start(key: str, request: RestoreRequest) -> None:
        try:
            options = Options(**request.model_dump(exclude={"repair"}))
        except ValueError as error:
            raise HTTPException(422, str(error)) from error
        workshop.start(workshop.get(key), options, request.repair)

    @app.post("/api/photos/{key}/cancel", status_code=202)
    def cancel(key: str) -> None:
        workshop.get(key).cancel.set()

    @app.get("/api/photos/{key}")
    def status(key: str) -> dict[str, Any]:
        job = workshop.get(key)
        return {"state": job.state, "progress": job.progress, "error": job.error, "report": job.report}

    @app.get("/api/photos/{key}/{name}.png")
    def image(key: str, name: Literal["before", "after", "difference"]) -> Response:
        content = workshop.get(key).images.get(name)
        if content is None:
            raise HTTPException(404, "Todavía no hay resultado.")
        return Response(content, media_type="image/png")

    @app.get("/")
    def index() -> FileResponse:
        return FileResponse(_STATIC / "index.html")

    app.mount("/static", StaticFiles(directory=_STATIC), name="static")
    return app
