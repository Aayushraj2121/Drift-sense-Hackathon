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
    "open_bitline_paired_columns",
    "folded_wordline_array",
    "hierarchical_routing_blocks",
    "capacitor_cell_sense_bands",
    "checkerboard_trench_array",
)

TARGET_TYPES = (
    "enlarged_contact_cluster",
    "bridged_diagonal_capacitors",
    "missing_via_with_bright_ring",
    "cross_routing_interruption",
    "expanded_isolation_contact",
    "paired_column_contact_bridge",
    "folded_wordline_defect",
    "routing_corridor_landmark",
    "capacitor_cluster_variation",
    "checkerboard_isolation_gap",
)


def _positions(limit: int, pitch: float, start: int = 120) -> list[int]:
    return list(range(start, limit - start, max(40, int(round(pitch)))))


def _base_image() -> np.ndarray:
    return np.full((SEARCH_PHYSICAL_SIZE, SEARCH_PHYSICAL_SIZE), BACKGROUND_INTENSITY, dtype=np.uint8)


def _line(image: np.ndarray, start: tuple[int, int], end: tuple[int, int], intensity: int, width: int) -> None:
    cv2.line(image, start, end, intensity, width, cv2.LINE_AA)


def _grid(image: np.ndarray, x_pitch: float, y_pitch: float, line_x: int, line_y: int, width_x: int, width_y: int) -> tuple[list[int], list[int]]:
    xs = _positions(image.shape[1], x_pitch)
    ys = _positions(image.shape[0], y_pitch)
    if width_x > 0:
        for x in xs:
            _line(image, (x, 0), (x, image.shape[0] - 1), line_x, width_x)
    if width_y > 0:
        for y in ys:
            _line(image, (0, y), (image.shape[1] - 1, y), line_y, width_y)
    return xs, ys


def _draw_orthogonal(image: np.ndarray, rng: np.random.Generator, center: tuple[int, int]) -> None:
    xs, ys = _grid(image, rng.uniform(220, 260), rng.uniform(240, 280), 96, 160, 18, 22)
    for row, y in enumerate(ys):
        for col, x in enumerate(xs):
            if (row + col) % 2 == 0:
                cv2.circle(image, (x, y), 23, 218, -1, cv2.LINE_AA)
                cv2.circle(image, (x, y), 11, 175, -1, cv2.LINE_AA)
    cx, cy = center
    for dx, dy in ((-70, -70), (70, -70), (-70, 70), (70, 70), (0, 0)):
        cv2.circle(image, (cx + dx, cy + dy), 52, 242, -1, cv2.LINE_AA)
        cv2.circle(image, (cx + dx, cy + dy), 24, 182, -1, cv2.LINE_AA)


def _draw_diagonal_capacitor(image: np.ndarray, rng: np.random.Generator, center: tuple[int, int]) -> None:
    xs, ys = _grid(image, rng.uniform(285, 330), rng.uniform(280, 320), 82, 136, 15, 20)
    for row, y in enumerate(ys):
        for col, x in enumerate(xs):
            angle = 55 if (row + col) % 2 == 0 else -55
            cv2.ellipse(image, (x, y), (28, 73), angle, 0, 360, 188, -1, cv2.LINE_AA)
            cv2.circle(image, (x, y), 14, 230, -1, cv2.LINE_AA)
    cx, cy = center
    _line(image, (cx - 135, cy - 95), (cx + 135, cy + 95), 240, 45)
    _line(image, (cx - 135, cy + 95), (cx + 135, cy - 95), 240, 45)
    cv2.circle(image, (cx, cy), 70, 250, -1, cv2.LINE_AA)
    cv2.circle(image, (cx, cy), 31, 120, -1, cv2.LINE_AA)


def _draw_dense_via_bands(image: np.ndarray, rng: np.random.Generator, center: tuple[int, int]) -> None:
    xs = _positions(image.shape[1], rng.uniform(170, 200))
    ys = _positions(image.shape[0], rng.uniform(175, 205))
    for row, y in enumerate(ys):
        _line(image, (0, y), (image.shape[1] - 1, y), 145 if row % 5 == 0 else 104, 42 if row % 5 == 0 else 13)
    for x in xs:
        _line(image, (x, 0), (x, image.shape[0] - 1), 94, 11)
    for y in ys:
        for x in xs:
            cv2.circle(image, (x, y), 27, 205, -1, cv2.LINE_AA)
            cv2.circle(image, (x, y), 13, 104, -1, cv2.LINE_AA)
    cx, cy = center
    cv2.circle(image, (cx, cy), 100, 244, 20, cv2.LINE_AA)
    cv2.circle(image, (cx, cy), 50, 48, -1, cv2.LINE_AA)
    for angle in range(0, 360, 45):
        cv2.circle(image, (int(cx + 105 * math.cos(math.radians(angle))), int(cy + 105 * math.sin(math.radians(angle)))), 24, 242, -1, cv2.LINE_AA)


def _draw_segmented_bitlines(image: np.ndarray, rng: np.random.Generator, center: tuple[int, int]) -> None:
    xs, ys = _grid(image, rng.uniform(250, 295), rng.uniform(265, 305), 0, 155, 0, 19)
    for column, x in enumerate(xs):
        for segment in range(0, image.shape[0], 950):
            _line(image, (x, segment + 55), (x, min(segment + 780, image.shape[0] - 1)), 96, 22)
            if column % 3 == 0:
                cv2.rectangle(image, (x - 38, segment + 250), (x + 38, segment + 350), 176, -1)
    for y in ys:
        for x in xs:
            cv2.circle(image, (x, y), 20, 220, -1, cv2.LINE_AA)
    cx, cy = center
    cv2.rectangle(image, (cx - 115, cy - 42), (cx + 115, cy + 42), 244, -1)
    cv2.rectangle(image, (cx - 42, cy - 115), (cx + 42, cy + 115), 244, -1)
    cv2.rectangle(image, (cx - 36, cy - 36), (cx + 36, cy + 36), 78, -1)


def _draw_isolated_subarrays(image: np.ndarray, rng: np.random.Generator, center: tuple[int, int]) -> None:
    xs, ys = _grid(image, rng.uniform(195, 220), rng.uniform(205, 230), 88, 132, 13, 14)
    for x in range(0, image.shape[1], 2000):
        cv2.rectangle(image, (x, 0), (x + 78, image.shape[0]), 180, -1)
    for y in range(0, image.shape[0], 2000):
        cv2.rectangle(image, (0, y), (image.shape[1], y + 78), 180, -1)
    for row, y in enumerate(ys):
        for col, x in enumerate(xs):
            if (row + col) % 2 == 0:
                cv2.circle(image, (x, y), 21, 218, -1, cv2.LINE_AA)
    cx, cy = center
    cv2.rectangle(image, (cx - 155, cy - 155), (cx + 155, cy + 155), 210, -1)
    cv2.circle(image, (cx, cy), 120, 246, -1, cv2.LINE_AA)
    cv2.circle(image, (cx, cy), 54, 105, -1, cv2.LINE_AA)
    cv2.rectangle(image, (cx - 215, cy - 28), (cx + 215, cy + 28), 240, -1)


def _draw_open_bitline(image: np.ndarray, rng: np.random.Generator, center: tuple[int, int]) -> None:
    pair_pitch = rng.uniform(390, 450)
    ys = _positions(image.shape[0], rng.uniform(250, 290))
    for base in _positions(image.shape[1], pair_pitch):
        for offset in (-48, 48):
            _line(image, (base + offset, 0), (base + offset, image.shape[0] - 1), 108, 18)
            for y in ys:
                cv2.circle(image, (base + offset, y), 20, 222, -1, cv2.LINE_AA)
    for y in ys:
        _line(image, (0, y), (image.shape[1] - 1, y), 150, 17)
    cx, cy = center
    _line(image, (cx - 125, cy - 70), (cx + 125, cy - 70), 242, 34)
    _line(image, (cx - 125, cy + 70), (cx + 125, cy + 70), 242, 34)
    for x in (cx - 55, cx + 55):
        cv2.circle(image, (x, cy), 64, 248, -1, cv2.LINE_AA)
        cv2.circle(image, (x, cy), 27, 120, -1, cv2.LINE_AA)


def _draw_folded_wordline(image: np.ndarray, rng: np.random.Generator, center: tuple[int, int]) -> None:
    pitch = int(rng.uniform(330, 385))
    xs = _positions(image.shape[1], rng.uniform(235, 270))
    for x in xs:
        _line(image, (x, 0), (x, image.shape[0] - 1), 92, 14)
    for row, y in enumerate(range(160, image.shape[0] - 160, pitch)):
        direction = 1 if row % 2 == 0 else -1
        points = np.array(((0, y), (2600, y), (2750, y + direction * 95), (7250, y + direction * 95), (7400, y), (image.shape[1] - 1, y)), dtype=np.int32)
        cv2.polylines(image, [points], False, 168, 22, cv2.LINE_AA)
        for x in xs[::2]:
            cv2.circle(image, (x, y), 18, 220, -1, cv2.LINE_AA)
    cx, cy = center
    cv2.rectangle(image, (cx - 150, cy - 70), (cx + 150, cy + 70), 244, -1)
    cv2.rectangle(image, (cx - 62, cy - 165), (cx + 62, cy + 165), 244, -1)
    cv2.circle(image, (cx, cy), 42, 82, -1, cv2.LINE_AA)


def _draw_hierarchical_blocks(image: np.ndarray, rng: np.random.Generator, center: tuple[int, int]) -> None:
    block = int(rng.uniform(1450, 1750))
    for x in range(0, image.shape[1], block):
        cv2.rectangle(image, (x, 0), (x + 94, image.shape[0]), 180, -1)
    for y in range(0, image.shape[0], block):
        cv2.rectangle(image, (0, y), (image.shape[1], y + 94), 180, -1)
    xs, ys = _grid(image, rng.uniform(175, 205), rng.uniform(185, 215), 88, 136, 10, 12)
    for y in ys:
        for x in xs:
            if (x // 200 + y // 200) % 2 == 0:
                cv2.rectangle(image, (x - 16, y - 16), (x + 16, y + 16), 216, -1)
    cx, cy = center
    cv2.rectangle(image, (cx - 205, cy - 72), (cx + 205, cy + 72), 245, -1)
    cv2.rectangle(image, (cx - 72, cy - 205), (cx + 72, cy + 205), 245, -1)
    cv2.circle(image, (cx, cy), 54, 86, -1, cv2.LINE_AA)


def _draw_capacitor_sense_bands(image: np.ndarray, rng: np.random.Generator, center: tuple[int, int]) -> None:
    xs = _positions(image.shape[1], rng.uniform(205, 235))
    ys = _positions(image.shape[0], rng.uniform(205, 235))
    for row, y in enumerate(ys):
        _line(image, (0, y), (image.shape[1] - 1, y), 170 if row % 8 == 0 else 92, 38 if row % 8 == 0 else 11)
    for x in xs:
        _line(image, (x, 0), (x, image.shape[0] - 1), 88, 11)
    for row, y in enumerate(ys):
        for col, x in enumerate(xs):
            radius = 27 if (row + col) % 2 == 0 else 19
            cv2.circle(image, (x, y), radius, 200, 4, cv2.LINE_AA)
            cv2.circle(image, (x, y), 8, 234, -1, cv2.LINE_AA)
    cx, cy = center
    for dx, dy in ((-95, 0), (0, -95), (95, 0), (0, 95), (0, 0)):
        cv2.circle(image, (cx + dx, cy + dy), 67, 246, 14, cv2.LINE_AA)
    cv2.rectangle(image, (cx - 145, cy - 35), (cx + 145, cy + 35), 238, -1)


def _draw_checkerboard_trenches(image: np.ndarray, rng: np.random.Generator, center: tuple[int, int]) -> None:
    pitch = int(rng.uniform(255, 300))
    xs, ys = _grid(image, pitch, pitch, 102, 142, 15, 15)
    for row, y in enumerate(ys):
        for col, x in enumerate(xs):
            if (row + col) % 2 == 0:
                cv2.rectangle(image, (x - 35, y - 35), (x + 35, y + 35), 208, -1)
                cv2.circle(image, (x, y), 16, 100, -1, cv2.LINE_AA)
            else:
                cv2.circle(image, (x, y), 25, 220, -1, cv2.LINE_AA)
    for x in range(0, image.shape[1], pitch * 4):
        cv2.rectangle(image, (x, 0), (x + 52, image.shape[0]), 174, -1)
    cx, cy = center
    cv2.rectangle(image, (cx - 135, cy - 135), (cx + 135, cy + 135), 246, -1)
    cv2.rectangle(image, (cx - 70, cy - 70), (cx + 70, cy + 70), 74, -1)
    cv2.rectangle(image, (cx - 210, cy - 24), (cx + 210, cy + 24), 242, -1)


_DRAWERS = (
    _draw_orthogonal,
    _draw_diagonal_capacitor,
    _draw_dense_via_bands,
    _draw_segmented_bitlines,
    _draw_isolated_subarrays,
    _draw_open_bitline,
    _draw_folded_wordline,
    _draw_hierarchical_blocks,
    _draw_capacitor_sense_bands,
    _draw_checkerboard_trenches,
)


def create_dram_layout(family_index: int, seed: int, target_center: tuple[int, int]) -> tuple[np.ndarray, str, str]:
    """Create one physical 10x search field with an embedded DRAM landmark."""
    image = _base_image()
    family_index %= len(PATTERN_FAMILIES)
    _DRAWERS[family_index](image, np.random.default_rng(seed), target_center)
    return cv2.GaussianBlur(image, (0, 0), 0.35), PATTERN_FAMILIES[family_index], TARGET_TYPES[family_index]
