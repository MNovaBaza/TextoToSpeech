import io
import json
import logging
from pathlib import Path
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from engine import ChineseTTSEngine

app = FastAPI()
app.mount("/static", StaticFiles(directory="static"), name="static")

class EndpointFilter(logging.Filter):
    def filter(self, record: logging.LogRecord) -> bool:
        return "/api/status" not in record.getMessage()

logging.getLogger("uvicorn.access").addFilter(EndpointFilter())

tts_engine = ChineseTTSEngine()
PRESETS_PATH = Path("presets.json")

class TTSRequest(BaseModel):
    text: str
    model_id: str = "kokoro-v1.1-zh"
    speaker: str = "Vivian"
    instruct: str = ""
    speed: float = 1.0
    format: str = "wav"

@app.get("/")
def index():
    return FileResponse("static/index.html")

@app.get("/api/presets")
def get_presets():
    if not PRESETS_PATH.exists():
        raise HTTPException(status_code=404, detail="presets.json not found")
    return json.loads(PRESETS_PATH.read_text(encoding="utf-8"))

@app.get("/api/status")
def get_status():
    return {
        "status": tts_engine.status,
        "loaded_model": tts_engine.current_model_id
    }

@app.post("/api/tts")
def generate_tts(req: TTSRequest):
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty.")
    
    wav_bytes = tts_engine.synthesize_wav_bytes(
        req.text, req.model_id, req.speaker, req.instruct, req.speed
    )
    
    if req.format == "mp3":
        from pydub import AudioSegment
        audio = AudioSegment.from_wav(io.BytesIO(wav_bytes))
        mp3_buf = io.BytesIO()
        audio.export(mp3_buf, format="mp3", bitrate="192k")
        return Response(content=mp3_buf.getvalue(), media_type="audio/mpeg")
        
    return Response(content=wav_bytes, media_type="audio/wav")