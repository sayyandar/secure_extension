"""
Secure Scan — Backend API (FastAPI)
=====================================
Wraps the existing `check_url.py` pipeline (URL parsing -> HTML fetch ->
WHOIS lookup -> feature scaling -> XGBoost inference) in a small REST API
that the Chrome extension calls.

Why FastAPI over Flask here:
    - Automatic interactive docs (Swagger UI at /docs, ReDoc at /redoc)
      for free, useful while wiring up the extension.
    - Native Pydantic request/response validation, so a malformed request
      from the extension gets a clean 422 instead of a raw traceback.
    - Every route below is defined as a regular (non-`async def`)
      function on purpose: `check_url()` does blocking I/O (requests.get,
      a WHOIS socket call) with no async variant. FastAPI automatically
      runs sync route handlers in a worker thread pool, so multiple scans
      can run concurrently without blocking the event loop or requiring
      check_url.py to be rewritten as async.

Run locally:
    uvicorn main:app --reload --port 8000

Interactive docs once running:
    http://localhost:8000/docs
"""

import time
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from check_url import load_model_artifacts, check_url, MODEL_DIR

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("secure_scan_api")

# --------------------------------------------------------------------------
# Model artifacts are loaded ONCE at startup (not per-request) and stashed
# on app.state, since loading model.json/scaler.joblib/label_encoder.joblib
# from disk on every scan would be wasteful and slow.
# --------------------------------------------------------------------------
@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info(f"Loading model artifacts from '{MODEL_DIR}'...")
    app.state.artifacts = load_model_artifacts(MODEL_DIR)
    logger.info("Model artifacts loaded successfully.")
    yield
    app.state.artifacts = None


app = FastAPI(
    title="Secure Scan API",
    description="Phishing URL detection API backing the Secure Scan Chrome extension.",
    version="1.0.0",
    lifespan=lifespan,
)

# --------------------------------------------------------------------------
# CORS
# --------------------------------------------------------------------------
# Chrome extensions call fetch() from a `chrome-extension://<id>` origin,
# which the browser treats as a normal cross-origin request subject to
# CORS. Extension IDs are effectively random per install unless you pin
# a `key` in manifest.json, so allowing "*" is the pragmatic default for
# an extension backend (there's no cookie/credential state to leak here).
# For a production deployment where you control the published extension
# ID, tighten this to:
#     allow_origins=["chrome-extension://<your-published-extension-id>"]
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


# --------------------------------------------------------------------------
# Request / response schemas
# --------------------------------------------------------------------------
class ScanRequest(BaseModel):
    url: str = Field(..., min_length=4, description="URL to check, e.g. https://example.com")


class ScanResponse(BaseModel):
    url: str
    prediction: str                 # "legitimate" or "phishing"
    is_phishing: bool
    phishing_probability: float     # 0.0 - 1.0
    confidence_percent: float       # 0-100, confidence in whichever verdict was made
    features: dict
    elapsed_seconds: float
    warnings: list[str] = []


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    model_dir: str


# --------------------------------------------------------------------------
# Routes
# --------------------------------------------------------------------------
@app.get("/health", response_model=HealthResponse, tags=["meta"])
def health():
    """Simple liveness/readiness check the extension can ping on startup."""
    artifacts = getattr(app.state, "artifacts", None)
    return HealthResponse(
        status="ok" if artifacts else "model not loaded",
        model_loaded=artifacts is not None,
        model_dir=MODEL_DIR,
    )


@app.post("/scan", response_model=ScanResponse, tags=["scan"])
def scan(request: ScanRequest):
    """
    Run the full pipeline (URL parsing -> HTML fetch -> WHOIS ->
    scaling -> XGBoost inference) on a single URL and return a verdict.

    Defined as a plain `def` (not `async def`) — see module docstring for
    why. FastAPI runs this in a thread pool automatically, so concurrent
    scan requests from the extension don't block each other.
    """
    url = request.url.strip()
    if not url:
        raise HTTPException(status_code=422, detail="URL must not be empty.")
    if "." not in url:
        raise HTTPException(
            status_code=422,
            detail="That doesn't look like a valid URL (e.g. https://example.com).",
        )

    artifacts = getattr(app.state, "artifacts", None)
    if artifacts is None:
        raise HTTPException(status_code=503, detail="Model is not loaded yet. Try again shortly.")

    start = time.perf_counter()
    try:
        result = check_url(url, artifacts)
    except Exception as e:
        logger.exception(f"Scan failed for url={url!r}")
        raise HTTPException(status_code=500, detail=f"Scan failed: {e}")
    elapsed = time.perf_counter() - start

    prob = float(result["phishing_probability"])
    is_phishing = str(result["prediction"]).lower() == "phishing"
    confidence = (prob if is_phishing else 1 - prob) * 100

    warnings = []
    feats = result["features"]
    if feats.get("domain_age") == -1 or feats.get("domain_registration_length") == -1:
        warnings.append(
            "WHOIS lookup failed or was unavailable for this domain — "
            "domain age/registration length were not used in this scan."
        )

    logger.info(
        f"Scanned {url} -> {result['prediction']} "
        f"({prob * 100:.1f}% phishing probability) in {elapsed:.2f}s"
    )

    return ScanResponse(
        url=result["url"],
        prediction=result["prediction"],
        is_phishing=is_phishing,
        phishing_probability=prob,
        confidence_percent=confidence,
        features=feats,
        elapsed_seconds=round(elapsed, 3),
        warnings=warnings,
    )


@app.get("/", tags=["meta"])
def root():
    return {
        "service": "Secure Scan API",
        "docs": "/docs",
        "health": "/health",
        "scan_endpoint": "POST /scan  { \"url\": \"https://example.com\" }",
    }
