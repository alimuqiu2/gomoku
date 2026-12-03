"""Pattern table and the small network used by the feature evaluator."""

from __future__ import annotations

from pathlib import Path
from typing import Mapping

import torch
from torch import nn


# This is the authoritative table from fake_cnn/main.py.
INITIAL_SCORES: dict[str, float] = {
    "000011": 0.04, "000101": 0.04, "000110": 0.04, "000111": 3.0,
    "000112": 0.02, "001001": 0.01, "001010": 0.04, "001011": 3.0,
    "001012": 0.02, "001100": 0.04, "001101": 3.0, "001102": 0.04,
    "001110": 3.0, "001111": 20.0, "001112": 0.04, "010001": 0.01,
    "010010": 0.01, "010011": 0.04, "010012": 0.01, "010100": 0.04,
    "010101": 0.04, "010102": 0.04, "010110": 3.0, "010111": 4.0,
    "010112": 0.04, "011000": 0.04, "011001": 0.04, "011002": 0.04,
    "011010": 3.0, "011011": 4.0, "011012": 0.04, "011100": 3.0,
    "011101": 4.0, "011102": 3.0, "011110": 20.0, "011111": 1000.0,
    "011112": 4.0, "100001": 0.01, "100010": 0.01, "100011": 0.04,
    "100012": 0.01, "100100": 0.01, "100101": 0.04, "100102": 0.01,
    "100110": 0.04, "100111": 3.0, "100112": 0.04, "101000": 0.04,
    "101001": 0.04, "101002": 0.04, "101010": 0.04, "101011": 3.0,
    "101012": 0.04, "101100": 3.0, "101101": 3.0, "101102": 3.0,
    "101110": 4.0, "101111": 20.0, "101112": 4.0, "110000": 0.04,
    "110001": 0.04, "110002": 0.04, "110010": 0.04, "110011": 0.04,
    "110012": 0.04, "110100": 3.0, "110101": 3.0, "110102": 3.0,
    "110110": 4.0, "110111": 5.0, "110112": 4.0, "111000": 3.0,
    "111001": 3.0, "111002": 3.0, "111010": 4.0, "111011": 5.0,
    "111012": 4.0, "111100": 20.0, "111101": 20.0, "111102": 20.0,
    "111110": 1000.0, "111111": 1000.0, "111112": 1000.0,
    "200011": 0.04, "200101": 0.04, "200110": 0.04, "200111": 3.0,
    "201001": 0.01, "201010": 0.04, "201011": 3.0, "201100": 0.04,
    "201101": 3.0, "201110": 3.0, "201111": 20.0, "210001": 0.01,
    "210010": 0.01, "210011": 0.04, "210100": 0.02, "210101": 0.04,
    "210110": 0.04, "210111": 4.0, "211000": 0.02, "211001": 0.04,
    "211010": 0.04, "211011": 4.0, "211100": 0.04, "211101": 4.0,
    "211110": 4.0, "211111": 1000.0,
}


class PatternNet(nn.Module):
    """The compact trained 6 -> 8 -> 4 -> 1 pattern regressor."""

    def __init__(self, negative_slope: float = 0.1) -> None:
        super().__init__()
        self.fc1 = nn.Linear(6, 8)
        self.fc2 = nn.Linear(8, 4)
        self.fc3 = nn.Linear(4, 1)
        self.negative_slope = negative_slope

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.nn.functional.leaky_relu(
            self.fc1(x), negative_slope=self.negative_slope
        )
        x = torch.nn.functional.leaky_relu(
            self.fc2(x), negative_slope=self.negative_slope
        )
        return self.fc3(x)


def resolve_checkpoint(path: str | Path) -> Path:
    """Resolve a checkpoint relative to either the CWD or project root."""
    candidate = Path(path)
    if candidate.is_file():
        return candidate.resolve()
    project_candidate = Path(__file__).resolve().parents[1] / candidate
    if project_candidate.is_file():
        return project_candidate
    raise FileNotFoundError(f"Pattern checkpoint not found: {path}")


def load_pattern_checkpoint(
    checkpoint: str | Path,
    device: torch.device | str = "cpu",
) -> tuple[PatternNet, int, list[float]]:
    """Load the fitted network without importing the training script."""
    checkpoint_path = resolve_checkpoint(checkpoint)
    payload = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
    )
    state_dict: Mapping[str, torch.Tensor] = payload.get(
        "model_state_dict", payload
    )
    model = PatternNet().to(device)
    model.load_state_dict(state_dict)
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    score_levels = list(payload.get("score_levels", sorted(set(INITIAL_SCORES.values()))))
    max_rank = int(payload.get("max_rank", len(score_levels) - 1))
    return model, max_rank, score_levels


def pattern_is_valuable(pattern: str) -> bool:
    """Return the exact rule-gated value class for a six-cell pattern."""
    return (
        pattern.count("1") >= 2
        and pattern.count("2") <= 1
        and "2" not in pattern[1:5]
    )


def encode_pattern(pattern: str) -> list[float]:
    mapping = {"0": 0.0, "1": 1.0, "2": -1.0}
    return [mapping[value] for value in pattern]
