"""Desktop baselines; eager INT8 is diagnostic and is NOT the mobile artifact."""

from pathlib import Path


class KokoroBackend:
    def __init__(self, model_dir, device, precision, threads):
        import torch
        from kokoro import KModel, KPipeline

        if device == "mps" and not torch.backends.mps.is_available():
            raise RuntimeError("MPS unavailable; run this experiment natively on the Mac")
        if device == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable")
        if precision == "eager-int8" and device != "cpu":
            raise ValueError("Eager INT8 diagnostic requires CPU")
        torch.set_num_threads(threads)
        torch.set_num_interop_threads(1)
        self.torch, self.device = torch, device
        root = Path(model_dir)
        # Load exact local artifacts. Do not silently download a different revision.
        model = KModel(repo_id="hexgrad/Kokoro-82M", config=str(root / "config.json"),
                       model=str(root / "kokoro-v1_0.pth")).eval()
        self.quantized_modules = []
        if precision == "eager-int8":
            engines = torch.backends.quantized.supported_engines
            machine = __import__("platform").machine().lower()
            engine = "qnnpack" if machine in {"arm64", "aarch64"} else "x86"
            if engine not in engines:
                raise RuntimeError(f"Quantized engine {engine!r} unavailable: {engines}")
            torch.backends.quantized.engine = engine
            # Property KModel.device reads bert.device; leave the BERT encoder in FP32.
            # Quantize predictor + text encoder, where recurrent layers are supported.
            for name in ["predictor", "text_encoder"]:
                module = torch.ao.quantization.quantize_dynamic(
                    getattr(model, name), {torch.nn.Linear, torch.nn.LSTM}, dtype=torch.qint8)
                setattr(model, name, module)
                for child_name, child in module.named_modules():
                    if ".quantized.dynamic." in type(child).__module__:
                        self.quantized_modules.append(f"{name}.{child_name}")
                    if isinstance(child, torch.ao.nn.quantized.dynamic.LSTM):
                        # Upstream calls this nn.LSTM-only optimization. Quantized
                        # LSTMs already own packed weights and need no flattening.
                        child.flatten_parameters = lambda: None
            if not self.quantized_modules:
                raise RuntimeError("Quantization converted zero modules")
        self.model = model.to(device).eval()
        self.pipeline = KPipeline(lang_code="a", repo_id="hexgrad/Kokoro-82M", model=self.model)
        self.voice = torch.load(root / "voices" / "af_heart.pt", map_location="cpu", weights_only=True)
        self.pipeline.load_voice(self.voice)  # preload; G2P initialization is outside warm timing

    def sync(self):
        if self.device == "mps":
            self.torch.mps.synchronize()
        elif self.device == "cuda":
            self.torch.cuda.synchronize()

    def synthesize(self, text, on_first_chunk=None):
        chunks = []
        with self.torch.inference_mode():
            for result in self.pipeline(text, voice=self.voice, speed=1.0):
                if result.audio is None or result.audio.numel() == 0:
                    raise RuntimeError("Empty audio chunk")
                # Audio is returned on the host by upstream KModel.forward.
                self.sync()
                if not chunks and on_first_chunk:
                    on_first_chunk()
                chunks.append(result.audio.detach().float().cpu().numpy())
        if not chunks:
            raise RuntimeError("No audio generated")
        import numpy as np
        audio = np.concatenate(chunks)
        if not np.isfinite(audio).all():
            raise RuntimeError("Non-finite audio")
        return audio
