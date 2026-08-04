import math

import cv2
import numpy as np

from config import BACKGROUND_INTENSITY, SEARCH_PHYSICAL_SIZE


PATTERN_FAMILIES = (
    "orthogonal_staggered_array",
    "diagonal_capacitor_array",
    "dense_via_band_array",
    "segmented_bitline_array",
    "isolated_subarray_grid",
)

TARGET_TYPES = (
    "enlarged_contact_cluster",
    "bridged_diagonal_capacitors",
    "missing_via_with_bright_ring",
    "cross_routing_interruption",
    "expanded_isolation_contact",
)


def _positions(limit: int, pitch: float, start: int = 120) -> list[int]:
    return list(range(start, limit - start, max(40, int(round(pitch)))))


def _horizontal_line(image: np.ndarray, y: int, slope: float, intensity: int, width: int) -> None:
    end_y = int(round(y + slope * image.shape[1]))
    cv2.line(image, (0, y), (image.shape[1] - 1, end_y), intensity, width, cv2.LINE_AA)


def _base_image() -> np.ndarray:
    return np.full((SEARCH_PHYSICAL_SIZE, SEARCH_PHYSICAL_SIZE), BACKGROUND_INTENSITY, dtype=np.uint8)


def _draw_orthogonal(image: np.ndarray, rng: np.random.Generator, center: tuple[int, int]) -> None:
    scale = rng.uniform(0.96, 1.04)
    slope = math.tan(math.radians(rng.uniform(-1.2, 1.2)))
    xs = _positions(image.shape[1], 235 * scale)
    ys = _positions(image.shape[0], 255 * scale)
    for y in ys:
        _horizontal_line(image, y, slope, 160, int(rng.integers(18, 25)))
    for x in xs:
        cv2.line(image, (x, 0), (x, image.shape[0] - 1), 96, int(rng.integers(15, 22)), cv2.LINE_AA)
    for row, y in enumerate(ys):
        for col, x in enumerate(xs):
            if (row + col) % 2 == 0:
                cy = int(y + slope * x)
                cv2.circle(image, (x, cy), 23, 218, -1, cv2.LINE_AA)
                cv2.circle(image, (x, cy), 11, 175, -1, cv2.LINE_AA)
    cx, cy = center
    for dx, dy in ((-70, -70), (70, -70), (-70, 70), (70, 70), (0, 0)):
        cv2.circle(image, (cx + dx, cy + dy), 52, 242, -1, cv2.LINE_AA)
        cv2.circle(image, (cx + dx, cy + dy), 24, 182, -1, cv2.LINE_AA)


def _draw_diagonal_capacitor(image: np.ndarray, rng: np.random.Generator, center: tuple[int, int]) -> None:
    scale = rng.uniform(0.95, 1.05)
    slope = math.tan(math.radians(rng.uniform(-1.5, 1.5)))
    xs = _positions(image.shape[1], 310 * scale)
    ys = _positions(image.shape[0], 300 * scale)
    for y in ys:
        _horizontal_line(image, y, slope, 136, 20)
    for x in xs:
        cv2.line(image, (x, 0), (x, image.shape[0] - 1), 82, 15, cv2.LINE_AA)
    for row, y in enumerate(ys):
        for col, x in enumerate(xs):
            cy = int(y + slope * x)
            angle = 55 if (row + col) % 2 == 0 else -55
            cv2.ellipse(image, (x, cy), (28, 73), angle, 0, 360, 188, -1, cv2.LINE_AA)
            cv2.circle(image, (x, cy), 14, 230, -1, cv2.LINE_AA)
    cx, cy = center
    cv2.line(image, (cx - 135, cy - 95), (cx + 135, cy + 95), 240, 45, cv2.LINE_AA)
    cv2.line(image, (cx - 135, cy + 95), (cx + 135, cy - 95), 240, 45, cv2.LINE_AA)
    cv2.circle(image, (cx, cy), 70, 250, -1, cv2.LINE_AA)
    cv2.circle(image, (cx, cy), 31, 120, -1, cv2.LINE_AA)


def _draw_dense_via_bands(image: np.ndarray, rng: np.random.Generator, center: tuple[int, int]) -> None:
    scale = rng.uniform(0.97, 1.03)
    xs = _positions(image.shape[1], 185 * scale)
    ys = _positions(image.shape[0], 190 * scale)
    for row, y in enumerate(ys):
        width = 42 if row % 5 == 0 else 13
        _horizontal_line(image, y, 0.0, 145 if row % 5 == 0 else 104, width)
    for x in xs:
        cv2.line(image, (x, 0), (x, image.shape[0] - 1), 94, 11, cv2.LINE_AA)
    for y in ys:
        for x in xs:
            cv2.circle(image, (x, y), 27, 205, -1, cv2.LINE_AA)
            cv2.circle(image, (x, y), 13, 104, -1, cv2.LINE_AA)
    cx, cy = center
    cv2.circle(image, (cx, cy), 100, 244, 20, cv2.LINE_AA)
    cv2.circle(image, (cx, cy), 50, 48, -1, cv2.LINE_AA)
    for angle in range(0, 360, 45):
        x = int(cx + 105 * math.cos(math.radians(angle)))
        y = int(cy + 105 * math.sin(math.radians(angle)))
        cv2.circle(image, (x, y), 24, 242, -1, cv2.LINE_AA)


def _draw_segmented_bitlines(image: np.ndarray, rng: np.random.Generator, center: tuple[int, int]) -> None:
    scale = rng.uniform(0.95, 1.05)
    xs = _positions(image.shape[1], 270 * scale)
    ys = _positions(image.shape[0], 285 * scale)
    for y in ys:
        _horizontal_line(image, y, math.tan(math.radians(rng.uniform(-0.6, 0.6))), 155, 19)
    for column, x in enumerate(xs):
        for segment in range(0, image.shape[0], 950):
            start = segment + 55
            end = min(segment + 780, image.shape[0] - 1)
            cv2.line(image, (x, start), (x, end), 96, 22, cv2.LINE_AA)
            if column % 3 == 0:
                cv2.rectangle(image, (x - 38, start + 250), (x + 38, start + 350), 176, -1)
    for y in ys:
        for x in xs:
            cv2.circle(image, (x, y), 20, 220, -1, cv2.LINE_AA)
    cx, cy = center
    cv2.rectangle(image, (cx - 115, cy - 42), (cx + 115, cy + 42), 244, -1)
    cv2.rectangle(image, (cx - 42, cy - 115), (cx + 42, cy + 115), 244, -1)
    cv2.rectangle(image, (cx - 36, cy - 36), (cx + 36, cy + 36), 78, -1)


def _draw_isolated_subarrays(image: np.ndarray, rng: np.random.Generator, center: tuple[int, int]) -> None:
    scale = rng.uniform(0.96, 1.04)
    xs = _positions(image.shape[1], 205 * scale)
    ys = _positions(image.shape[0], 215 * scale)
    for x in range(0, image.shape[1], 2000):
        cv2.rectangle(image, (x, 0), (x + 78, image.shape[0]), 180, -1)
    for y in range(0, image.shape[0], 2000):
        cv2.rectangle(image, (0, y), (image.shape[1], y + 78), 180, -1)
    for y in ys:
        _horizontal_line(image, y, 0.0, 132, 14)
    for x in xs:
        cv2.line(image, (x, 0), (x, image.shape[0] - 1), 88, 13, cv2.LINE_AA)
    for row, y in enumerate(ys):
        for col, x in enumerate(xs):
            if (row + col) % 2 == 0:
                cv2.circle(image, (x, y), 21, 218, -1, cv2.LINE_AA)
    cx, cy = center
    cv2.rectangle(image, (cx - 155, cy - 155), (cx + 155, cy + 155), 210, -1)
    cv2.circle(image, (cx, cy), 120, 246, -1, cv2.LINE_AA)
    cv2.circle(image, (cx, cy), 54, 105, -1, cv2.LINE_AA)
    cv2.rectangle(image, (cx - 215, cy - 28), (cx + 215, cy + 28), 240, -1)


_DRAWERS = (_draw_orthogonal, _draw_diagonal_capacitor, _draw_dense_via_bands, _draw_segmented_bitlines, _draw_isolated_subarrays)


def create_dram_layout(family_index: int, seed: int, target_center: tuple[int, int]) -> tuple[np.ndarray, str, str]:
    """Create one physical 10x search field with an embedded DRAM landmark."""
    image = _base_image()
    family_index %= len(PATTERN_FAMILIES)
    _DRAWERS[family_index](image, np.random.default_rng(seed), target_center)
    image = cv2.GaussianBlur(image, (0, 0), 0.45)
    return image, PATTERN_FAMILIES[family_index], TARGET_TYPES[family_index]
