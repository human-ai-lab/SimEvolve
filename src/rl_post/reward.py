from __future__ import annotations

import atexit
import json
import logging
import os
import subprocess
import threading
import time
from collections import deque
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .rollout import Rollout

logger = logging.getLogger(__name__)


def _mean(values: list[float] | list[int]) -> float:
    return float(sum(values) / len(values)) if values else 0.0


class RewardScorer:
    name = "reward"

    def score_rollouts(self, rollouts: list["Rollout"]) -> list[float]:
        return self.score_texts(
            [str(r.sample.get("source_text", "")) for r in rollouts],
            [r.hypothesis for r in rollouts],
            [str(r.sample.get("target_text", "")) for r in rollouts],
        )

    def score_texts(self, sources: list[str], hypotheses: list[str], references: list[str]) -> list[float]:
        raise NotImplementedError

    def close(self) -> None:
        pass

class XCometRewardScorer(RewardScorer):
    name = "xcomet"

    def __init__(self, cfg: dict[str, Any]) -> None:
        reward_cfg = cfg.get("reward", {})
        self.python = Path(str(reward_cfg.get("comet_python", ".comet-venv/bin/python")))
        self.model_name = str(reward_cfg.get("comet_model", "Unbabel/XCOMET-XL"))
        self.batch_size = int(reward_cfg.get("comet_batch_size", 8))
        self.gpus = int(reward_cfg.get("comet_gpus", 1))
        self.request_size = int(reward_cfg.get("comet_request_size", 128))
        self.visible_devices = reward_cfg.get("comet_visible_devices")
        self._process: subprocess.Popen[str] | None = None
        self._stderr_tail: deque[str] = deque(maxlen=50)
        self._stderr_thread: threading.Thread | None = None
        self._start_process()
        atexit.register(self.close)

    def score_texts(self, sources: list[str], hypotheses: list[str], references: list[str]) -> list[float]:
        if not (len(sources) == len(hypotheses) == len(references)):
            raise ValueError("XCOMET sources, hypotheses, and references must have the same length.")
        if not hypotheses:
            return []

        data = [
            {"src": src, "mt": hyp, "ref": ref}
            for src, hyp, ref in zip(sources, hypotheses, references)
        ]
        if self.request_size <= 0 or len(data) <= self.request_size:
            return self._score_with_process(data)

        logger.info(
            "XCOMET scoring %d example(s) in request chunks of %d.",
            len(data),
            self.request_size,
        )
        scores: list[float] = []
        started_at = time.monotonic()
        for offset in range(0, len(data), self.request_size):
            chunk = data[offset : offset + self.request_size]
            chunk_started_at = time.monotonic()
            logger.info(
                "XCOMET scoring request %d-%d/%d.",
                offset + 1,
                offset + len(chunk),
                len(data),
            )
            scores.extend(self._score_with_process(chunk, log_mean=False))
            logger.info(
                "XCOMET scoring request %d-%d/%d done elapsed=%.1fs.",
                offset + 1,
                offset + len(chunk),
                len(data),
                time.monotonic() - chunk_started_at,
            )
        logger.info("XCOMET mean score: %.6f elapsed=%.1fs", _mean(scores), time.monotonic() - started_at)
        return scores

    def close(self) -> None:
        process = self._process
        self._process = None
        if process is None or process.poll() is not None:
            return
        try:
            if process.stdin is not None:
                process.stdin.write(json.dumps({"cmd": "shutdown"}) + "\n")
                process.stdin.flush()
            process.wait(timeout=10)
        except Exception:
            process.terminate()

    def _start_process(self) -> None:
        python = self.python
        if not python.is_absolute():
            python = Path.cwd() / python
        if not python.is_file():
            raise RuntimeError(
                f"COMET Python interpreter not found: {python}. Run setup_comet_env.sh first, "
                "or set reward.comet_python to the .comet-venv Python path."
            )

        env = os.environ.copy()
        env.setdefault("MPLCONFIGDIR", "/tmp")
        if self.visible_devices is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(self.visible_devices)

        cmd = [
            str(python),
            "-u",
            "-c",
            _XCOMET_SERVER_SCRIPT,
            self.model_name,
            str(self.batch_size),
            str(self.gpus),
        ]
        logger.info(
            "Starting persistent XCOMET scorer: model=%s batch_size=%d gpus=%d visible_devices=%s.",
            self.model_name,
            self.batch_size,
            self.gpus,
            self.visible_devices if self.visible_devices is not None else "inherit",
        )
        self._process = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
            bufsize=1,
        )
        self._start_stderr_drain()
        ready = self._read_response()
        if ready.get("status") != "ready":
            raise RuntimeError(f"XCOMET scorer did not start correctly: {ready}")
        logger.info("XCOMET scorer diagnostics: %s", ready.get("diagnostics", {}))

    def _start_stderr_drain(self) -> None:
        process = self._process
        if process is None or process.stderr is None:
            return

        def drain_stderr() -> None:
            assert process.stderr is not None
            for line in process.stderr:
                text = line.rstrip()
                if text:
                    self._stderr_tail.append(text)
                    logger.debug("XCOMET stderr: %s", text)

        self._stderr_thread = threading.Thread(target=drain_stderr, name="xcomet-stderr", daemon=True)
        self._stderr_thread.start()

    def _score_with_process(self, data: list[dict[str, str]], *, log_mean: bool = True) -> list[float]:
        process = self._process
        if process is None or process.poll() is not None:
            raise RuntimeError("Persistent XCOMET scorer is not running.")
        if process.stdin is None:
            raise RuntimeError("Persistent XCOMET scorer stdin is closed.")

        process.stdin.write(json.dumps({"data": data}, ensure_ascii=False) + "\n")
        process.stdin.flush()
        response = self._read_response()
        if "error" in response:
            raise RuntimeError(f"XCOMET scorer failed: {response['error']}")
        scores = [float(score) for score in response["scores"]]
        if len(scores) != len(data):
            raise RuntimeError(f"XCOMET returned {len(scores)} score(s) for {len(data)} example(s).")
        if log_mean:
            logger.info("XCOMET mean score: %.6f", _mean(scores))
        return scores

    def _read_response(self) -> dict[str, Any]:
        process = self._process
        if process is None or process.stdout is None:
            raise RuntimeError("Persistent XCOMET scorer stdout is closed.")
        line = process.stdout.readline()
        if not line:
            stderr = "\n".join(self._stderr_tail)
            raise RuntimeError(f"Persistent XCOMET scorer exited unexpectedly. stderr:\n{stderr}")
        return json.loads(line)


_XCOMET_SERVER_SCRIPT = '\nimport json\nimport os\nimport sys\nimport traceback\nimport torch\nfrom comet import download_model, load_from_checkpoint\n\n\ndef to_float(value):\n    if hasattr(value, "item"):\n        value = value.item()\n    return float(value)\n\n\nmodel_name, batch_size, gpus = sys.argv[1:]\nmodel_path = download_model(model_name)\nmodel = load_from_checkpoint(model_path)\ndiagnostics = {\n    "cuda_available": torch.cuda.is_available(),\n    "cuda_device_count": torch.cuda.device_count(),\n    "cuda_current_device": torch.cuda.current_device() if torch.cuda.is_available() else None,\n    "cuda_device_name": torch.cuda.get_device_name(torch.cuda.current_device()) if torch.cuda.is_available() else None,\n    "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),\n    "model_device": str(next(model.parameters()).device) if hasattr(model, "parameters") else None,\n}\nprint(json.dumps({"status": "ready", "diagnostics": diagnostics}), flush=True)\n\nfor line in sys.stdin:\n    try:\n        request = json.loads(line)\n        if request.get("cmd") == "shutdown":\n            break\n        data = request["data"]\n        output = model.predict(data, batch_size=int(batch_size), gpus=int(gpus))\n        scores = getattr(output, "scores", None)\n        if scores is None:\n            scores = [getattr(output, "system_score")] * len(data)\n        print(json.dumps({"scores": [to_float(score) for score in scores]}), flush=True)\n    except Exception:\n        print(json.dumps({"error": traceback.format_exc()}), flush=True)\n'
