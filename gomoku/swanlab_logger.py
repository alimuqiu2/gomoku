"""Small optional SwanLab wrapper with a durable local JSONL mirror."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any


class SwanLabLogger:
    def __init__(self, config: dict[str, Any], resolved_config: dict[str, Any]) -> None:
        self.enabled = bool(config.get("enabled", False))
        self.logdir = Path(config.get("logdir", "swanlog"))
        self.logdir.mkdir(parents=True, exist_ok=True)
        self.local_path = self.logdir / "gomoku_ppo_metrics.jsonl"
        self.swanlab = None
        if not self.enabled:
            return
        try:
            import swanlab
        except ImportError as exc:
            raise RuntimeError(
                "SwanLab logging was requested; install the 'swanlab' package first"
            ) from exc
        api_key = os.getenv("SWANLAB_API_KEY")
        if api_key:
            try:
                swanlab.login(api_key=api_key)
            except TypeError:  # compatibility with older SwanLab releases
                swanlab.login(api_key)
        kwargs = {
            "project": config.get("project", "gomoku"),
            "experiment_name": config.get("experiment_name", "ppo-warmup"),
            "description": config.get("description", "Gomoku PPO warmup"),
            "config": resolved_config,
            "logdir": str(self.logdir),
            "mode": config.get("mode", "online"),
        }
        tags = config.get("tags")
        if tags:
            # YAML intentionally preserves scalar types, while SwanLab requires
            # every tag to be a string (for example, an unquoted 5090 is int).
            kwargs["tags"] = [str(tag) for tag in tags]
        swanlab.init(**kwargs)
        self.swanlab = swanlab

    def log(self, metrics: dict[str, float | int], iteration: int) -> None:
        payload = {"iteration": int(iteration), **metrics}
        with self.local_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, ensure_ascii=False, allow_nan=True) + "\n")
        if self.swanlab is not None:
            try:
                self.swanlab.log(metrics, step=int(iteration))
            except Exception as exc:  # pragma: no cover - remote failures are external
                print(f"[swanlab] log failed: {exc}", file=sys.stderr, flush=True)

    def finish(self) -> None:
        if self.swanlab is not None:
            try:
                self.swanlab.finish()
            except Exception as exc:  # pragma: no cover
                print(f"[swanlab] finish failed: {exc}", file=sys.stderr, flush=True)
