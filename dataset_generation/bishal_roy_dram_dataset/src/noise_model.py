from dataclasses import asdict, dataclass

import cv2
import numpy as np


EFFECT_NAMES = (
    "gaussian_noise",
    "blur",
    "charging_bands",
    "intensity_drift",
    "edge_brightening",
    "line_dropout",
    "scanlines",
    "local_contrast",
)


@dataclass(frozen=True)
class SearchEffects:
    noise_difficulty: str
    active_noise_effects: str
    gaussian_noise_std: float = 0.0
    blur_sigma: float = 0.0
    charging_strength: float = 0.0
    charging_axis: str = "none"
    intensity_drift_strength: float = 0.0
    scanline_strength: float = 0.0
    dropout_strength: float = 0.0
    edge_brightening_strength: float = 0.0
    local_contrast_percent: float = 0.0
    charging_period: float = 1.0
    charging_phase: float = 0.0

    def csv_values(self) -> dict[str, object]:
        values = asdict(self)
        values.pop("charging_period")
        values.pop("charging_phase")
        return values


def _difficulty_and_count(local_index: int) -> tuple[str, int]:
    position = local_index % 45
    if position < 15:
        return "easy", 1
    if position < 30:
        return "medium", 2
    return "hard", 3


def _range_for_difficulty(difficulty: str, easy: tuple[float, float], medium: tuple[float, float], hard: tuple[float, float]) -> tuple[float, float]:
    if difficulty == "easy":
        return easy
    if difficulty == "medium":
        return medium
    return hard


def create_search_effects(rng: np.random.Generator, local_index: int) -> SearchEffects:
    """Build a unique, bounded search-only noise recipe for each sample."""
    difficulty, effect_count = _difficulty_and_count(local_index)
    start = (local_index * 3) % len(EFFECT_NAMES)
    selected = tuple(EFFECT_NAMES[(start + offset) % len(EFFECT_NAMES)] for offset in range(effect_count))
    values: dict[str, float | str] = {
        "noise_difficulty": difficulty,
        "active_noise_effects": "|".join(selected),
        "charging_axis": "vertical" if local_index % 2 == 0 else "horizontal",
        "charging_period": float(rng.uniform(90.0, 260.0)),
        "charging_phase": float(rng.uniform(0.0, 2.0 * np.pi)),
    }

    if "gaussian_noise" in selected:
        values["gaussian_noise_std"] = float(rng.uniform(*_range_for_difficulty(difficulty, (4, 8), (8, 15), (13, 22))))
    if "blur" in selected:
        values["blur_sigma"] = float(rng.uniform(*_range_for_difficulty(difficulty, (0.3, 0.6), (0.55, 1.0), (0.9, 1.5))))
    if "charging_bands" in selected:
        values["charging_strength"] = float(rng.uniform(*_range_for_difficulty(difficulty, (2, 5), (4, 9), (7, 14))))
    if "intensity_drift" in selected:
        values["intensity_drift_strength"] = float(rng.uniform(*_range_for_difficulty(difficulty, (2, 5), (4, 9), (7, 14))))
    if "edge_brightening" in selected:
        values["edge_brightening_strength"] = float(rng.uniform(*_range_for_difficulty(difficulty, (0.04, 0.08), (0.07, 0.13), (0.10, 0.18))))
    if "line_dropout" in selected:
        values["dropout_strength"] = float(rng.uniform(*_range_for_difficulty(difficulty, (1, 3), (3, 6), (5, 9))))
    if "scanlines" in selected:
        values["scanline_strength"] = float(rng.uniform(*_range_for_difficulty(difficulty, (1, 3), (2, 5), (4, 8))))
    if "local_contrast" in selected:
        values["local_contrast_percent"] = float(rng.uniform(*_range_for_difficulty(difficulty, (3, 7), (6, 12), (10, 18))))
    return SearchEffects(**values)


def apply_search_capture(image: np.ndarray, rng: np.random.Generator, effects: SearchEffects) -> np.ndarray:
    """Apply only the selected capture artifacts to a search image."""
    styled = image.astype(np.float32)
    active = set(effects.active_noise_effects.split("|"))

    if "edge_brightening" in active:
        edges = cv2.Laplacian(styled, cv2.CV_32F, ksize=3)
        styled += effects.edge_brightening_strength * np.maximum(edges, 0.0)
    if "blur" in active:
        styled = cv2.GaussianBlur(styled, (0, 0), effects.blur_sigma)
    if "charging_bands" in active:
        length = styled.shape[1] if effects.charging_axis == "vertical" else styled.shape[0]
        bands = effects.charging_strength * np.sin(
            np.arange(length, dtype=np.float32) / effects.charging_period + effects.charging_phase
        )
        styled += bands[np.newaxis, :] if effects.charging_axis == "vertical" else bands[:, np.newaxis]
    if "intensity_drift" in active:
        height, width = styled.shape
        x = np.linspace(-1.0, 1.0, width, dtype=np.float32)
        y = np.linspace(-1.0, 1.0, height, dtype=np.float32)
        drift = effects.intensity_drift_strength * (0.65 * x[np.newaxis, :] + 0.35 * y[:, np.newaxis])
        styled += drift
    if "local_contrast" in active:
        alpha = 1.0 + effects.local_contrast_percent / 100.0
        styled = (styled - 128.0) * alpha + 128.0
    if "scanlines" in active:
        height = styled.shape[0]
        phase = rng.uniform(0.0, 2.0 * np.pi)
        stripes = effects.scanline_strength * np.sin(np.arange(height, dtype=np.float32) * np.pi / 3.0 + phase)
        styled += stripes[:, np.newaxis]
    if "line_dropout" in active:
        line_count = max(1, int(round(effects.dropout_strength)))
        for row in rng.choice(styled.shape[0], size=line_count, replace=False):
            styled[row : row + 1, :] *= rng.uniform(0.55, 0.82)
    if "gaussian_noise" in active:
        styled += rng.normal(0.0, effects.gaussian_noise_std, styled.shape).astype(np.float32)
    return np.clip(styled, 0, 255).astype(np.uint8)
