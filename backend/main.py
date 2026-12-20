import os
import sys
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

# Adjust Python path to allow root level imports
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(BASE_DIR)
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from backend.config import UPLOAD_DIR
from backend.core.ml.model_manager import load_model
from backend.core.security import image_link_is_valid
from backend.init_db import init_db
from backend.api.v1.router import api_router
from backend.services.draft_service import DRAFTER

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("chest_xray_backend")

STATIC_DIR = os.path.join(PROJECT_ROOT, "static")
FRONTEND_DIST_DIR = os.path.join(PROJECT_ROOT, "frontend", "dist")

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(STATIC_DIR, exist_ok=True)
os.makedirs(FRONTEND_DIST_DIR, exist_ok=True)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    FastAPI Lifespan Context Manager.
    Initializes SQLite Database & pre-loads the TorchXRayVision DenseNet-121 model.
    """
    logger.info("Application starting up... Initializing SQLite Database and pre-loading model.")
    try:
        init_db()
        load_model()
        logger.info("Database initialized and Model pre-loaded successfully during startup.")
    except Exception as e:
        logger.critical(f"Critical error during startup: {e}", exc_info=True)
        raise RuntimeError(f"Startup initialization failed: {e}") from e
    # Optional draft-report model: never fails startup, the draft page reports what is missing.
    DRAFTER.load()

    yield

    logger.info("Application shutting down...")


app = FastAPI(
    title="Chest X-ray AI Inference & Diagnostic Server",
    description=(
        "Backend Chest X-ray analysis service powered by TorchXRayVision DenseNet-121 (res224-all) "
        "and Grad-CAM visualization, with full web application integration.\n\n"
        "**Strict Clinical Safety Note**: Outputs raw model scores only. No arbitrary disease thresholds, "
        "positive/negative labels, or autonomous diagnostic decisions are provided. All outputs require "
        "interpretation by qualified medical professionals."
    ),
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc"
)

# No CORS: the page and the API share one origin (in development the Vite server proxies to this one)

# Mount statics
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

assets_dir = os.path.join(FRONTEND_DIST_DIR, "assets")
os.makedirs(assets_dir, exist_ok=True)
app.mount("/assets", StaticFiles(directory=assets_dir), name="assets")

# Mount modular API endpoints
app.include_router(api_router)


# Exception Handlers
@app.exception_handler(ValueError)
async def value_error_handler(request, exc: ValueError):
    """Map ValueErrors to HTTP 400 Bad Request."""
    logger.warning(f"Bad Request (400): {exc}")
    return JSONResponse(
        status_code=status.HTTP_400_BAD_REQUEST,
        content={"detail": str(exc)}
    )


@app.exception_handler(RequestValidationError)
async def validation_error_handler(request, exc: RequestValidationError):
    """The pages show `detail` as it is, so make it one line of text. The sent values are not repeated back."""
    problems = [f"{'.'.join(str(part) for part in e['loc'][1:])}: {e['msg']}" for e in exc.errors()]
    return JSONResponse(
        status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
        content={"detail": "Noto'g'ri ma'lumot. " + "; ".join(problems)}
    )


@app.exception_handler(Exception)
async def global_exception_handler(request, exc: Exception):
    """Catch-all exception handler to prevent leaking internal Python stack traces."""
    logger.error(f"Unhandled internal server error: {exc}", exc_info=True)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"detail": "An internal server error occurred during processing."}
    )


@app.get("/")
async def get_index():
    dist_index = os.path.join(FRONTEND_DIST_DIR, "index.html")
    if os.path.exists(dist_index):
        return FileResponse(dist_index)
    return HTMLResponse("<h1>Chest X-ray AI Backend Server is Running</h1><p>Visit <a href='/docs'>/docs</a> for API documentation.</p>")


@app.get("/uploads/{signature}/{filename}")
def get_scan_image(signature: str, filename: str):
    """A stored X-ray or heatmap. <img> cannot send the login token, so the link itself is signed."""
    if not image_link_is_valid(signature, filename):
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Rasm havolasi yaroqsiz yoki muddati o'tgan.")
    path = os.path.join(UPLOAD_DIR, filename)
    if not os.path.isfile(path):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Rasm fayli topilmadi")
    return FileResponse(path, headers={"Cache-Control": "private, max-age=3600"})


@app.get("/{file_path:path}")
async def serve_static_or_spa(file_path: str):
    """
    Serve static assets from frontend/dist (e.g., logo-icon.png, favicon.svg)
    and support Single Page Application (SPA) client-side routing fallback.
    """
    # Prevent intercepting API endpoints or documentation
    if file_path.startswith(("api/", "docs", "redoc", "openapi.json", "health", "predict", "gradcam", "analyze", "uploads", "static", "assets")):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Resource not found")

    # The path arrives decoded ("..%2f" is already "../"), so check where it really points
    dist_dir = os.path.realpath(FRONTEND_DIST_DIR)
    target_file = os.path.realpath(os.path.join(dist_dir, file_path))
    if target_file.startswith(dist_dir + os.sep) and os.path.isfile(target_file):
        return FileResponse(target_file)

    dist_index = os.path.join(FRONTEND_DIST_DIR, "index.html")
    if os.path.exists(dist_index):
        return FileResponse(dist_index)

    raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Page not found")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend.main:app", host="127.0.0.1", port=8000, reload=True)
