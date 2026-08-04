import cv2
import numpy as np


def apply_sem_style(
    image: np.ndarray,
    rng: np.random.Generator,
    noise_std: float,
    blur_sigma: float,
    charging_strength: float,
    edge_strength: float,
) -> np.ndarray:
    """Apply independent SEM-like blur, edge contrast, charging, and noise."""
    styled = image.astype(np.float32)
    edges = cv2.Laplacian(styled, cv2.CV_32F, ksize=3)
    styled += edge_strength * np.maximum(edges, 0.0)
    styled = cv2.GaussianBlur(styled, (0, 0), blur_sigma)

    height, width = styled.shape
    phase = rng.uniform(0.0, 2.0 * np.pi)
    period = rng.uniform(170.0, 360.0)
    charging = charging_strength * np.sin(np.arange(width, dtype=np.float32) / period + phase)
    styled += charging[np.newaxis, :]
    styled += rng.normal(0.0, noise_std, (height, width)).astype(np.float32)
    return np.clip(styled, 0, 255).astype(np.uint8)
