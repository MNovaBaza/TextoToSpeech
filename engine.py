import io
import torch
import soundfile as sf
from qwen_tts import Qwen3TTSModel

class ChineseTTSEngine:
    def __init__(self, model_id: str = "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"):
        self.model = Qwen3TTSModel.from_pretrained(
            model_id,
            device_map="cuda:0",
            dtype=torch.bfloat16,
        )

    def synthesize_wav_bytes(self, text: str, speaker: str = "Vivian", instruct: str = "") -> bytes:
        wavs, sr = self.model.generate_custom_voice(
            text=text,
            language="Chinese",
            speaker=speaker,
            instruct=instruct,
        )
        buf = io.BytesIO()
        sf.write(buf, wavs[0], sr, format="WAV")
        buf.seek(0)
        return buf.read()