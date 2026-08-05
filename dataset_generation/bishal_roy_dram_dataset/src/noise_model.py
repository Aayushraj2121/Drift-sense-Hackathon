from dataclasses import asdict, dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class SearchEffects:
    gaussian_noise_std: float
    charging_strength: float
    charging_axis: str
    charging_period: float
    charging_phase: float
    blur_sigma: float
    distortion_strength: float
    rotation_degrees: float
    polygon_scale_percent: float
    perspective_offsets: tuple[float, float, float, float, float, float, float, float]

    def csv_values(self) -> dict[str, object]:
        values = asdict(self)
        values.pop("charging_period")
        values.pop("charging_phase")
        values.pop("perspective_offsets")
        return values


def create_search_effects(rng: np.random.Generator, sample_index: int) -> SearchEffects:
    """Create one independent search-capture recipe without altering the reference."""
    _ = sample_index
    return SearchEffects(
        gaussian_noise_std=float(rng.uniform(7.0, 20.0)),
        charging_strength=float(rng.uniform(4.0, 14.0)),
        charging_axis="horizontal" if sample_index % 2 else "vertical",
        charging_period=float(rng.uniform(90.0, 260.0)),
        charging_phase=float(rng.uniform(0.0, 2.0 * np.pi)),
        blur_sigma=float(rng.uniform(0.55, 1.45)),
        distortion_strength=0.0,
        rotation_degrees=0.0,
        polygon_scale_percent=0.0,
        perspective_offsets=(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0),
    )


def transform_point(point: tuple[float, float], matrix: np.ndarray) -> tuple[float, float]:
    transformed = cv2.perspectiveTransform(np.array([[[point[0], point[1]]]], dtype=np.float32), matrix)
    return float(transformed[0, 0, 0]), float(transformed[0, 0, 1])


def apply_physical_layout_effects(
    image: np.ndarray,
    target_center: tuple[int, int],
    effects: SearchEffects,
    background_intensity: int,
) -> tuple[np.ndarray, tuple[float, float]]:
    """Transform the shared physical layout before reference/search crops are made."""
    height, width = image.shape
    center = (width / 2.0, height / 2.0)
    rotation_scale = cv2.getRotationMatrix2D(
        center,
        effects.rotation_degrees,
        1.0 + effects.polygon_scale_percent / 100.0,
    )
    transformed = cv2.warpAffine(
        image,
        rotation_scale,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=background_intensity,
    )
    target_homography = np.vstack((rotation_scale, [0.0, 0.0, 1.0])).astype(np.float32)
    target_after_rotation = transform_point(target_center, target_homography)

    source = np.float32(((0, 0), (width - 1, 0), (width - 1, height - 1), (0, height - 1)))
    offsets = np.array(effects.perspective_offsets, dtype=np.float32).reshape(4, 2)
    destination = source + offsets
    perspective = cv2.getPerspectiveTransform(source, destination)
    transformed = cv2.warpPerspective(
        transformed,
        perspective,
        (width, height),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=background_intensity,
    )
    return transformed, transform_point(target_after_rotation, perspective)


def apply_search_capture(image: np.ndarray, rng: np.random.Generator, effects: SearchEffects, edge_strength: float) -> np.ndarray:
    """Apply capture noise only to a search image; references remain clean."""
    styled = image.astype(np.float32)
    edges = cv2.Laplacian(styled, cv2.CV_32F, ksize=3)
    styled += edge_strength * np.maximum(edges, 0.0)
    styled = cv2.GaussianBlur(styled, (0, 0), effects.blur_sigma)

    length = styled.shape[1] if effects.charging_axis == "vertical" else styled.shape[0]
    charging = effects.charging_strength * np.sin(
        np.arange(length, dtype=np.float32) / effects.charging_period + effects.charging_phase
    )
    if effects.charging_axis == "vertical":
        styled += charging[np.newaxis, :]
    else:
        styled += charging[:, np.newaxis]
    styled += rng.normal(0.0, effects.gaussian_noise_std, styled.shape).astype(np.float32)
    return np.clip(styled, 0, 255).astype(np.uint8)
