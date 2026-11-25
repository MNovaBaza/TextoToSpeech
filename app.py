import io
from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.responses import Response, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from pydub import AudioSegment
from engine import ChineseTTSEngine

tts_engine = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global tts_engine
    tts_engine = ChineseTTSEngine()
    yield

app = FastAPI(lifespan=lifespan)
app.mount("/static", StaticFiles(directory="static"), name="static")

class TTSRequest(BaseModel):
    text: str
    speaker: str = "Vivian"
    instruct: str = ""
    format: str = "wav"  # "wav" or "mp3"

@app.get("/")
def index():
    return FileResponse("static/index.html")

@app.post("/api/tts")
def generate_tts(req: TTSRequest):
    if not req.text.strip():
        raise HTTPException(status_code=400, detail="Text cannot be empty.")
    
    wav_bytes = tts_engine.synthesize_wav_bytes(req.text, req.speaker, req.instruct)
    
    if req.format == "mp3":
        audio = AudioSegment.from_wav(io.BytesIO(wav_bytes))
        mp3_buf = io.BytesIO()
        audio.export(mp3_buf, format="mp3", bitrate="192k")
        return Response(content=mp3_buf.getvalue(), media_type="audio/mpeg")
        
    return Response(content=wav_bytes, media_type="audio/wav")