"""External agent interfaces used by evaluation and the GUI."""

from __future__ import annotations

import re
import secrets
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from .game import candidate_mask
from .search import ProgressiveMinimaxAgent


class RandomAgent:
    def __init__(self, candidate_radius: int = 2, seed: int = 0) -> None:
        self.candidate_radius = candidate_radius
        self.rng = np.random.default_rng(seed)

    def select_moves(self, boards, players: int | Sequence[int]):
        tensor = torch.as_tensor(boards, dtype=torch.int8)
        single = tensor.ndim == 2
        if single:
            tensor = tensor.unsqueeze(0)
        elif tensor.ndim == 4:
            tensor = tensor[:, 0]
        masks = candidate_mask(tensor, self.candidate_radius).cpu().numpy()
        moves = []
        for mask, board in zip(masks, tensor.cpu().numpy()):
            candidates = np.argwhere(mask)
            if not len(candidates):
                candidates = np.argwhere(board == 0)
            if not len(candidates):
                moves.append((-1, -1))
            else:
                moves.append(tuple(int(value) for value in candidates[self.rng.integers(len(candidates))]))
        result = np.asarray(moves, dtype=np.int64)
        return tuple(result[0]) if single else result


class RuleSearchAgent:
    def __init__(
        self,
        search: ProgressiveMinimaxAgent,
        parallel_roots: int = 1,
    ) -> None:
        self.search = search
        self.parallel_roots = max(1, int(parallel_roots))

    def select_moves(self, boards, players: int | Sequence[int]):
        input_is_tensor = isinstance(boards, torch.Tensor)
        input_device = boards.device if input_is_tensor else None
        array = (
            boards.detach().cpu().numpy()
            if input_is_tensor
            else np.asarray(boards)
        )
        single = array.ndim == 2
        if single or len(array) <= self.parallel_roots:
            return self.search.select_moves(boards, players)
        if isinstance(players, (int, np.integer)):
            player_array = np.full(len(array), int(players), dtype=np.int8)
        else:
            player_array = np.asarray(players, dtype=np.int8).reshape(-1)
        results = []
        for start in range(0, len(array), self.parallel_roots):
            results.append(
                np.asarray(
                    self.search.select_moves(
                        array[start : start + self.parallel_roots],
                        player_array[start : start + self.parallel_roots],
                    )
                )
            )
        combined = np.concatenate(results, axis=0)
        if input_is_tensor:
            return torch.as_tensor(combined, device=input_device)
        return combined

    def select_moves_with_scores(self, boards, players: int | Sequence[int]):
        """Return moves plus root scores/masks while preserving chunked search."""
        array = boards.detach().cpu().numpy() if isinstance(boards, torch.Tensor) else np.asarray(boards)
        single = array.ndim == 2
        if single:
            array = array[None]
        if isinstance(players, (int, np.integer)):
            player_array = np.full(len(array), int(players), dtype=np.int8)
        else:
            player_array = np.asarray(players, dtype=np.int8).reshape(-1)
        moves_parts = []
        score_parts = []
        mask_parts = []
        for start in range(0, len(array), self.parallel_roots):
            stop = min(start + self.parallel_roots, len(array))
            moves = self.search.select_moves(array[start:stop], player_array[start:stop])
            moves_parts.append(np.asarray(moves, dtype=np.int64).reshape(-1, 2))
            score_parts.extend(self.search.last_root_scores)
            mask_parts.extend(self.search.last_root_masks)
        moves = np.concatenate(moves_parts, axis=0)
        scores = np.stack(score_parts)
        masks = np.stack(mask_parts)
        if single:
            return tuple(int(value) for value in moves[0]), scores[:1], masks[:1]
        return moves, scores, masks


def latest_model_checkpoint(directory: str | Path) -> Path | None:
    """Return the checkpoint with the greatest iteration number in ``directory``."""

    root = Path(directory)
    if not root.exists():
        return None
    candidates = [
        path
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in {".pt", ".pth", ".ckpt"}
    ]
    if not candidates:
        return None

    def key(path: Path) -> tuple[int, int, int]:
        matches = re.findall(r"(?:iteration|iter|step)[-_]?(\d+)", path.stem, re.I)
        iteration = max((int(value) for value in matches), default=-1)
        return iteration, path.stat().st_mtime_ns, len(path.name)

    return max(candidates, key=key)


class ModelAgent:
    """PPO actor inference using the same frozen 20-channel feature pipeline."""

    uses_last_moves = True

    def __init__(
        self,
        evaluator=None,
        checkpoint: str | Path | None = None,
        *,
        sample: bool = True,
        temperature: float = 1.0,
        seed: int | None = None,
    ) -> None:
        self.evaluator = evaluator
        self.checkpoint: Path | None = None
        self.actor = None
        self.extractor = None
        self.sample = bool(sample)
        self.temperature = max(float(temperature), 1.0e-8)
        self.seed = None if seed is None else int(seed)
        self.generator: torch.Generator | None = None
        self.iteration: int | None = None
        self.forbidden_enabled: bool | None = None
        if checkpoint is not None:
            self.load_checkpoint(checkpoint)

    def configure_sampling(self, *, sample: bool, seed: int | None) -> None:
        self.sample = bool(sample)
        self.seed = None if seed is None else int(seed)
        self.reset_rng()

    def reset_rng(self) -> None:
        """Restart the model-local RNG, randomly or from the configured seed."""

        if self.evaluator is None:
            return
        device = torch.device(self.evaluator.device)
        self.generator = torch.Generator(device=device)
        resolved = self.seed if self.seed is not None else secrets.randbits(63)
        self.generator.manual_seed(resolved)

    @property
    def loaded(self) -> bool:
        return self.actor is not None

    def unload(self) -> None:
        self.checkpoint = None
        self.actor = None
        self.extractor = None
        self.iteration = None
        self.forbidden_enabled = None

    def load_checkpoint(self, checkpoint: str | Path) -> None:
        if self.evaluator is None:
            raise RuntimeError("a board evaluator is required for model inference")
        from .ppo_features import PPOFeatureExtractor
        from .ppo_model import GomokuActor

        path = Path(checkpoint).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"model checkpoint not found: {path}")
        device = torch.device(self.evaluator.device)
        payload = torch.load(path, map_location=device, weights_only=False)
        if not isinstance(payload, dict) or "actor_state_dict" not in payload:
            raise ValueError(f"checkpoint has no actor_state_dict: {path}")
        metadata = payload.get("metadata") or {}
        channels = int(metadata.get("input_channels", 20))
        actor = GomokuActor(channels).to(device)
        actor.load_state_dict(payload["actor_state_dict"], strict=True)
        actor.eval()
        extractor = PPOFeatureExtractor(self.evaluator).to(device)
        extractor.eval()
        self.actor = actor
        self.extractor = extractor
        self.checkpoint = path
        self.iteration = (
            int(payload["iteration"]) if payload.get("iteration") is not None else None
        )
        forbidden = metadata.get("forbidden_enabled")
        self.forbidden_enabled = None if forbidden is None else bool(forbidden)
        self.reset_rng()

    @torch.inference_mode()
    def select_moves(self, boards, players, last_moves=None):
        if not self.loaded:
            raise RuntimeError("no PPO model checkpoint is loaded")
        input_is_tensor = isinstance(boards, torch.Tensor)
        input_device = boards.device if input_is_tensor else None
        tensor = torch.as_tensor(boards, dtype=torch.int8)
        single = tensor.ndim == 2
        if single:
            tensor = tensor.unsqueeze(0)
        elif tensor.ndim == 4:
            tensor = tensor[:, 0]
        player_tensor = torch.as_tensor(players, dtype=torch.int8).reshape(-1)
        if player_tensor.numel() == 1:
            player_tensor = player_tensor.expand(len(tensor))
        if last_moves is None:
            last_tensor = torch.full((len(tensor), 2), -1, dtype=torch.long)
        else:
            last_tensor = torch.as_tensor(last_moves, dtype=torch.long).reshape(-1, 2)
            if len(last_tensor) == 1 and len(tensor) > 1:
                last_tensor = last_tensor.expand(len(tensor), -1)
        device = torch.device(self.evaluator.device)
        board_device = tensor.to(device)
        features = self.extractor(
            board_device,
            player_tensor.to(device),
            last_tensor.to(device),
        ).float()
        logits = self.actor(features, board_device.eq(0)).float()
        if self.sample:
            probabilities = torch.softmax(logits / self.temperature, dim=1)
            flat = torch.multinomial(
                probabilities,
                num_samples=1,
                generator=self.generator,
            ).squeeze(1)
        else:
            flat = logits.argmax(1)
        n = tensor.shape[-1]
        moves = torch.stack((flat // n, flat % n), dim=1)
        if input_is_tensor:
            moves = moves.to(input_device)
        else:
            moves = moves.cpu().numpy()
        if single:
            return tuple(int(value) for value in moves[0])
        return moves
