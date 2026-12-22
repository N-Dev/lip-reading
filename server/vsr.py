"""Visual speech recognition (lip reading) with the Auto-AVSR model.

Input: a sequence of grayscale 96x96 mouth crops sampled at 25 fps, aligned the
way Auto-AVSR's preprocessing aligns them (the browser does this part, see
web/mouth.js). Output: an English transcript.
"""

from __future__ import annotations

import os
import re
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
AVSR_DIR = Path(os.environ.get("LIPREAD_AVSR_DIR", ROOT / "third_party" / "auto_avsr"))
MODELS_DIR = ROOT / "models"

CROP = 96          # size of the crops the client sends
MODEL_INPUT = 88   # centre crop fed to the network
MEAN, STD = 0.421, 0.165
FPS = 25


def usable_cpus() -> int:
    """CPUs this process may really use. Containers (Hugging Face Spaces,
    Docker with --cpus) often see the host's CPU count but get a quota of a
    few cores; PyTorch then starts far too many threads that fight over them."""
    n = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else (os.cpu_count() or 1)
    try:  # cgroup v2, e.g. "200000 100000" = 2 CPUs
        quota, period = Path("/sys/fs/cgroup/cpu.max").read_text().split()
        if quota != "max":
            n = min(n, max(1, round(int(quota) / int(period))))
    except (OSError, ValueError):
        try:  # cgroup v1
            quota = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_quota_us").read_text())
            period = int(Path("/sys/fs/cgroup/cpu/cpu.cfs_period_us").read_text())
            if quota > 0:
                n = min(n, max(1, round(quota / period)))
        except (OSError, ValueError):
            pass
    return n


def _find_weights() -> Path | None:
    explicit = os.environ.get("LIPREAD_WEIGHTS")
    if explicit:
        return Path(explicit)
    # Prefer the most accurate model that is present.
    for name in (
        "vsr_trlrs2lrs3vox2avsp_base",
        "vsr_trlrs3vox2_base",
        "vsr_trlrs3_base",
    ):
        p = MODELS_DIR / f"{name}.pth"
        if p.exists():
            return p
    found = sorted(MODELS_DIR.glob("vsr_*.pth"))
    return found[0] if found else None


class Tokenizer:
    """SentencePiece unigram-5000 vocabulary used by Auto-AVSR."""

    def __init__(self, unigram_dir: Path):
        units = (unigram_dir / "unigram5000_units.txt").read_text(encoding="utf8").splitlines()
        # index 0 is the CTC blank, last index is <sos>/<eos>
        self.token_list = ["<blank>"] + [u.split()[0] for u in units] + ["<eos>"]

    def decode(self, ids: list[int]) -> str:
        text = "".join(self.token_list[i] for i in ids if 0 <= i < len(self.token_list))
        text = text.replace("<eos>", "").replace("<space>", " ").replace("\u2581", " ")
        return sentence_case(" ".join(text.split()))


def sentence_case(text: str) -> str:
    """The model emits UPPER CASE; make it readable."""
    text = re.sub(r"\bi\b", "I", text.lower())
    return text[:1].upper() + text[1:]


@dataclass
class Result:
    text: str
    frames: int
    seconds: float      # inference time


class LipReader:
    def __init__(self, weights: Path | None = None, device: str | None = None, beam_size: int | None = None):
        self.weights = weights or _find_weights()
        self.device = torch.device(device or os.environ.get("LIPREAD_DEVICE") or
                                   ("cuda" if torch.cuda.is_available() else
                                    "mps" if torch.backends.mps.is_available() else "cpu"))
        # On CPU a smaller beam is ~25% faster with the same accuracy (measured).
        default_beam = 40 if self.device.type == "cuda" else 5
        self.beam_size = int(beam_size or os.environ.get("LIPREAD_BEAM", default_beam))
        self.model = None
        self.tokenizer = None
        self.error: str | None = None
        self.int8 = False
        self._lock = threading.Lock()

    # ------------------------------------------------------------------ setup
    def load(self, allow_random_weights: bool = False) -> None:
        if not (AVSR_DIR / "espnet").is_dir():
            self.error = f"Auto-AVSR code not found in {AVSR_DIR}. Run ./scripts/setup.sh"
            return
        if not allow_random_weights and (self.weights is None or not Path(self.weights).exists()):
            self.error = "No model weights in models/. Run ./scripts/setup.sh"
            return

        if str(AVSR_DIR) not in sys.path:
            sys.path.insert(0, str(AVSR_DIR))
        threads = int(os.environ.get("LIPREAD_THREADS", 0)) or usable_cpus()
        if threads != torch.get_num_threads():
            print(f"[lipread] using {threads} CPU threads (PyTorch default was {torch.get_num_threads()})")
            torch.set_num_threads(threads)
        from espnet.nets.pytorch_backend.e2e_asr_conformer import E2E  # noqa: E402

        self.tokenizer = Tokenizer(AVSR_DIR / "spm" / "unigram")
        model = E2E(len(self.tokenizer.token_list), "video", ctc_weight=0.1)
        if not allow_random_weights:
            state = torch.load(self.weights, map_location="cpu", weights_only=True)
            if isinstance(state, dict) and "state_dict" in state:  # lightning checkpoint
                state = {k.removeprefix("model."): v for k, v in state["state_dict"].items()}
            model.load_state_dict(state)
        self.model = model.to(self.device).eval()
        if self.device.type == "cpu":
            self._optimize_for_cpu()
        self.error = None
        try:
            self.warm_up()
        except Exception as err:  # never block startup; the error shows in /api/status
            self.error = f"model test run failed: {err}"
            self.model = None

    @property
    def ready(self) -> bool:
        return self.model is not None

    def status(self) -> dict:
        return {
            "ready": self.ready,
            "error": self.error,
            "device": str(self.device) + ("" if self.device.type != "cuda" or torch.backends.cudnn.enabled else " (no cuDNN)"),
            "beam_size": self.beam_size,
            "int8": self.int8,
            "threads": torch.get_num_threads(),
            "weights": Path(self.weights).name if self.weights else None,
        }

    # -------------------------------------------------------------- inference
    def _beam_search(self, ctc_weight: float = 0.1):
        from espnet.nets.batch_beam_search import BatchBeamSearch
        from espnet.nets.scorers.length_bonus import LengthBonus

        token_list = self.tokenizer.token_list
        scorers = self.model.scorers()
        scorers["length_bonus"] = LengthBonus(len(token_list))
        weights = {"decoder": 1.0 - ctc_weight, "ctc": ctc_weight, "length_bonus": 0.0}
        eos = self.model.odim - 1
        return BatchBeamSearch(
            beam_size=self.beam_size,
            vocab_size=len(token_list),
            weights=weights,
            scorers=scorers,
            sos=eos,
            eos=eos,
            token_list=token_list,
            pre_beam_score_key="decoder",
        ).to(self.device).eval()

    @staticmethod
    def preprocess(frames: np.ndarray) -> torch.Tensor:
        """uint8 [T, 96, 96] -> normalised float [T, 1, 88, 88]."""
        if frames.ndim != 3:
            raise ValueError("expected frames of shape [T, H, W]")
        t, h, w = frames.shape
        top, left = (h - MODEL_INPUT) // 2, (w - MODEL_INPUT) // 2
        x = torch.from_numpy(np.ascontiguousarray(frames[:, top:top + MODEL_INPUT, left:left + MODEL_INPUT]))
        x = x.float().div_(255.0).sub_(MEAN).div_(STD)
        return x.unsqueeze(1)

    @torch.inference_mode()
    def _run(self, x: torch.Tensor) -> list[int]:
        x = x.to(self.device)
        feats = self.model.frontend(x.unsqueeze(0))
        feats = self.model.proj_encoder(feats)
        enc, _ = self.model.encoder(feats, None)
        hyps = self._beam_search()(enc.squeeze(0))
        return [int(i) for i in hyps[0].yseq[1:]] if hyps else []

    def _optimize_for_cpu(self) -> None:
        """int8 weights for the transformer layers: ~2x faster on CPU with
        practically the same accuracy (measured). Opt out: LIPREAD_INT8=0."""
        if os.environ.get("LIPREAD_INT8", "1") == "0":
            return
        float_model = self.model
        try:
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                quantized = torch.ao.quantization.quantize_dynamic(float_model, {torch.nn.Linear}, dtype=torch.qint8)
                # Some CPUs/builds (e.g. some ARM Macs) quantize fine but fail when run: test it.
                with torch.inference_mode():
                    x = torch.zeros(1, 8, 1, MODEL_INPUT, MODEL_INPUT)
                    quantized.encoder(quantized.proj_encoder(quantized.frontend(x)), None)
            self.model, self.int8 = quantized, True
        except Exception as err:  # unsupported here: keep float weights
            self.model, self.int8 = float_model, False
            print(f"[lipread] int8 speed-up unavailable ({err}); using float weights")

    def _fall_back(self, err: Exception) -> bool:
        """After a GPU failure, step down to something more compatible.

        First turn off cuDNN (its kernels don't support every card), then
        move to the CPU. Returns False when there is nothing left to try."""
        if self.device.type == "cpu":
            return False
        if self.device.type == "cuda" and torch.backends.cudnn.enabled:
            print(f"[lipread] GPU error ({err}); retrying without cuDNN")
            torch.backends.cudnn.enabled = False
        else:
            print(f"[lipread] GPU error ({err}); switching to the CPU")
            self.model = self.model.to("cpu")
            self.device = torch.device("cpu")
            self._optimize_for_cpu()
            if not os.environ.get("LIPREAD_BEAM"):
                self.beam_size = 5
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return True

    def transcribe(self, frames: np.ndarray) -> Result:
        if not self.ready:
            raise RuntimeError(self.error or "model not loaded")
        x = self.preprocess(frames)
        start = time.perf_counter()
        with self._lock:
            while True:
                try:
                    ids = self._run(x)
                    break
                except (RuntimeError, NotImplementedError) as err:  # incl. CUDA out of memory
                    if not self._fall_back(err):
                        raise
        return Result(self.tokenizer.decode(ids), len(frames), time.perf_counter() - start)

    def warm_up(self) -> None:
        """Run a short dummy clip so GPU problems show up (and are worked
        around) at startup rather than on the first real request."""
        if self.ready:
            self.transcribe(np.full((FPS, CROP, CROP), 128, dtype=np.uint8))
