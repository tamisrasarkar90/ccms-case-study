"""CCMS petition classifier: web page + API.

POST /api/classify   form field "file" = petition PDF  -> JSON verdict
GET  /               upload page for officers
GET  /health         liveness

Privacy: the PDF is read in memory and discarded. Nothing is written to disk and no
external AI service is called. Logs hold only a SHA-256 of the file and the verdict.
"""
import hashlib
import logging
import os
import time

from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse

from ccms.classifier import Classifier
from ccms.knowledge import DEPARTMENTS
from ccms.parse import parse_pdf

MAX_BYTES = int(os.environ.get("MAX_UPLOAD_MB", "20")) * 1024 * 1024
HERE = os.path.dirname(os.path.abspath(__file__))

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("ccms")

app = FastAPI(title="CCMS petition classifier", version="1.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET", "POST"], allow_headers=["*"])
clf = Classifier()


@app.middleware("http")
async def strip_platform_prefix(request, call_next):
    # Some serverless hosts forward requests as /api/index/<path>; serve them as /<path>.
    path = request.scope.get("path", "")
    if path.startswith("/api/index"):
        request.scope["path"] = path[len("/api/index"):] or "/"
    return await call_next(request)

PUBLIC_FIELDS = ("party", "department", "confidence", "needs_review", "evidence", "reason")


@app.get("/")
def index():
    return FileResponse(os.path.join(HERE, "static", "index.html"))


@app.get("/health")
def health():
    return {"status": "ok", "model": clf.version}


@app.get("/api/departments")
def departments():
    return DEPARTMENTS


@app.post("/api/classify")
async def classify(file: UploadFile = File(...), detail: bool = Query(False)):
    data = await file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "File larger than %d MB" % (MAX_BYTES // 1024 // 1024))
    if not data.lstrip()[:5].startswith(b"%PDF"):
        raise HTTPException(400, "Upload a PDF in the form field 'file'")
    digest = hashlib.sha256(data).hexdigest()[:16]
    t0 = time.time()
    try:
        pet = parse_pdf(data)
    except Exception as e:  # damaged or password-protected PDF
        log.info("file=%s unreadable: %s", digest, type(e).__name__)
        return JSONResponse({
            "party": "State", "department": None, "confidence": 0.0, "needs_review": True,
            "evidence": "", "reason": "Could not read the PDF (%s). Please check it manually." % type(e).__name__,
        })
    finally:
        del data
    out = clf.classify(pet)
    log.info("file=%s party=%s dept=%s conf=%.2f review=%s ms=%d", digest, out["party"], out["department"],
             out["confidence"], out["needs_review"], (time.time() - t0) * 1000)
    if detail:
        return out
    return {k: out[k] for k in PUBLIC_FIELDS}
