import gc
import io
from pathlib import Path
import numpy as np

class ChineseTTSEngine:
    def __init__(self):
        self.model = None
        self.current_model_id = None
        self.status = "idle"

    def _ensure_model(self, model_id: str):
        if self.model is not None and self.current_model_id == model_id:
            return

        self.status = "loading_model"
        if self.model is not None:
            del self.model
            self.model = None
            gc.collect()

        if model_id == "sherpa-matcha-zh":
            import sherpa_onnx
            base = Path("models/matcha-icefall-zh-baker")
            tts_config = sherpa_onnx.OfflineTtsConfig(
                model=sherpa_onnx.OfflineTtsModelConfig(
                    matcha=sherpa_onnx.OfflineTtsMatchaModelConfig(
                        acoustic_model=str(base / "model-steps-3.onnx"),
                        vocoder="models/vocos-22khz-univ.onnx",
                        lexicon=str(base / "lexicon.txt"),
                        tokens=str(base / "tokens.txt"),
                        noise_scale=0.4,
                    ),
                    provider="cpu",
                    num_threads=4,
                ),
                rule_fsts=f"{base / 'phone.fst'},{base / 'date.fst'},{base / 'number.fst'}",
                max_num_sentences=1,
            )
            self.model = sherpa_onnx.OfflineTts(tts_config)

        elif model_id == "sherpa-vits-zh":
            import sherpa_onnx
            base = Path("models/sherpa-onnx-vits-zh-ll")
            tts_config = sherpa_onnx.OfflineTtsConfig(
                model=sherpa_onnx.OfflineTtsModelConfig(
                    vits=sherpa_onnx.OfflineTtsVitsModelConfig(
                        model=str(base / "model.onnx"),
                        lexicon=str(base / "lexicon.txt"),
                        tokens=str(base / "tokens.txt"),
                    ),
                    provider="cpu",
                    num_threads=4,
                ),
                rule_fsts=f"{base / 'phone.fst'},{base / 'date.fst'},{base / 'number.fst'}",
                max_num_sentences=1,
            )
            self.model = sherpa_onnx.OfflineTts(tts_config)

        else:
            import torch
            from qwen_tts import Qwen3TTSModel
            torch.cuda.empty_cache()
            self.model = Qwen3TTSModel.from_pretrained(
                model_id,
                device_map="cuda:0",
                dtype=torch.bfloat16,
            )

        self.current_model_id = model_id

    def synthesize_wav_bytes(
        self,
        text: str,
        model_id: str,
        speaker: str,
        instruct: str = "",
        speed: float = 1.0,
    ) -> bytes:
        import soundfile as sf

        self._ensure_model(model_id)
        self.status = "generating"
        try:
            if model_id.startswith("sherpa-"):
                sid = int(speaker) if speaker.isdigit() else 0
                audio = self.model.generate(text, sid=sid, speed=speed)
                samples = np.array(audio.samples, dtype=np.float32)
                sr = audio.sample_rate
            else:
                wavs, sr = self.model.generate_custom_voice(
                    text=text,
                    language="Chinese",
                    speaker=speaker,
                    instruct=instruct,
                )
                samples = wavs[0]

            buf = io.BytesIO()
            sf.write(buf, samples, sr, format="WAV")
            buf.seek(0)
            return buf.read()
        finally:
            self.status = "ready"