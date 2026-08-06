import argparse
import csv

import cv2
import numpy as np

from config import (
    DEBUG_PREVIEW_DIR,
    DEFAULT_SAMPLES,
    DEFAULT_SEED,
    FINAL_SCALE,
    LABELS_CSV,
    LABELS_DIR,
    REFERENCE_DIR,
    REFERENCE_SIZE,
    SEARCH_DIR,
    SEARCH_OUTPUT_SIZE,
    SEARCH_PHYSICAL_SIZE,
    TRAIN_FRACTION,
    VALIDATION_FRACTION,
)
from dram_pattern import PATTERN_FAMILIES, create_dram_layout
from noise_model import apply_search_capture, create_search_effects


CSV_COLUMNS = (
    "filename",
    "split",
    "pattern_family",
    "target_type",
    "reference_x_in_search",
    "reference_y_in_search",
    "reference_width_in_search",
    "reference_height_in_search",
    "target_x_in_reference",
    "target_y_in_reference",
    "noise_difficulty",
    "active_noise_effects",
    "gaussian_noise_std",
    "blur_sigma",
    "charging_strength",
    "charging_axis",
    "intensity_drift_strength",
    "scanline_strength",
    "dropout_strength",
    "edge_brightening_strength",
    "local_contrast_percent",
    "distortion_strength",
    "rotation_degrees",
    "polygon_scale_percent",
)


def prepare_output_folders() -> None:
    """Create output folders without removing earlier generated samples."""
    for folder in (REFERENCE_DIR, SEARCH_DIR, LABELS_DIR, DEBUG_PREVIEW_DIR):
        folder.mkdir(parents=True, exist_ok=True)


def load_existing_labels() -> list[dict[str, str]]:
    if not LABELS_CSV.exists():
        return []
    with LABELS_CSV.open("r", newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def next_sample_index() -> int:
    indices: list[int] = []
    for path in REFERENCE_DIR.glob("sample_*.png"):
        try:
            indices.append(int(path.stem.split("_")[1]))
        except (IndexError, ValueError):
            continue
    return max(indices, default=-1) + 1


def split_for_index(index: int, total: int) -> str:
    if total < 3:
        return "train" if index == 0 else "validation"
    train_count = max(1, int(total * TRAIN_FRACTION))
    validation_count = max(1, int(total * VALIDATION_FRACTION))
    if train_count + validation_count >= total:
        validation_count = max(1, total - train_count - 1)
    if index < train_count:
        return "train"
    if index < train_count + validation_count:
        return "validation"
    return "test"


def save_debug_preview(
    filename: str,
    reference: np.ndarray,
    search: np.ndarray,
    reference_box: tuple[float, float],
    target_in_reference: tuple[int, int],
) -> None:
    """Save an annotated inspection image; raw dataset images remain grayscale."""
    preview = cv2.hconcat((cv2.cvtColor(reference, cv2.COLOR_GRAY2BGR), cv2.cvtColor(search, cv2.COLOR_GRAY2BGR)))
    target_x, target_y = target_in_reference
    cv2.drawMarker(preview, (target_x, target_y), (0, 255, 0), cv2.MARKER_CROSS, 62, 3)
    box_x, box_y = reference_box
    left = int(round(SEARCH_OUTPUT_SIZE + box_x))
    top = int(round(box_y))
    cv2.rectangle(preview, (left, top), (left + 100, top + 100), (0, 220, 255), 3)
    cv2.circle(preview, (int(round(SEARCH_OUTPUT_SIZE + box_x + target_x * FINAL_SCALE)), int(round(box_y + target_y * FINAL_SCALE))), 7, (0, 0, 255), 2)
    cv2.imwrite(str(DEBUG_PREVIEW_DIR / filename.replace(".png", "_preview.png")), preview)


def generate_dataset(samples: int, seed: int) -> None:
    if samples < 1:
        raise ValueError("--samples must be at least 1")

    prepare_output_folders()
    labels: list[dict[str, object]] = list(load_existing_labels())
    start_index = next_sample_index()

    for local_index in range(samples):
        index = start_index + local_index
        sample_rng = np.random.default_rng(seed * 10_007 + index)
        family_index = index % len(PATTERN_FAMILIES)
        target_center = (int(sample_rng.integers(3500, 6501)), int(sample_rng.integers(3500, 6501)))
        physical_search, pattern_family, target_type = create_dram_layout(
            family_index, int(sample_rng.integers(0, 2**31 - 1)), target_center
        )
        effect_rng = np.random.default_rng(seed * 100_003 + index + 1)
        effects = create_search_effects(effect_rng, local_index)

        # The target stays well inside the reference crop and is also present
        # in the larger physical search image before that image is downsampled.
        target_x_in_reference = int(sample_rng.integers(320, 681))
        target_y_in_reference = int(sample_rng.integers(320, 681))
        reference_x = target_center[0] - target_x_in_reference
        reference_y = target_center[1] - target_y_in_reference
        reference_x = max(0, min(reference_x, SEARCH_PHYSICAL_SIZE - REFERENCE_SIZE))
        reference_y = max(0, min(reference_y, SEARCH_PHYSICAL_SIZE - REFERENCE_SIZE))
        clean_reference = physical_search[
            reference_y : reference_y + REFERENCE_SIZE,
            reference_x : reference_x + REFERENCE_SIZE,
        ]
        clean_search = cv2.resize(
            physical_search,
            (SEARCH_OUTPUT_SIZE, SEARCH_OUTPUT_SIZE),
            interpolation=cv2.INTER_AREA,
        )

        reference = clean_reference.copy()
        search_rng = np.random.default_rng(seed * 1_000_003 + index + 1)
        search = apply_search_capture(clean_search, search_rng, effects)
        filename = f"sample_{index:05d}.png"
        if not cv2.imwrite(str(REFERENCE_DIR / filename), reference):
            raise RuntimeError(f"Could not save reference image: {filename}")
        if not cv2.imwrite(str(SEARCH_DIR / filename), search):
            raise RuntimeError(f"Could not save search image: {filename}")

        box_x = reference_x * FINAL_SCALE
        box_y = reference_y * FINAL_SCALE
        save_debug_preview(filename, reference, search, (box_x, box_y), (target_x_in_reference, target_y_in_reference))
        labels.append(
            {
                "filename": filename,
                "split": split_for_index(local_index, samples),
                "pattern_family": pattern_family,
                "target_type": target_type,
                "reference_x_in_search": f"{box_x:.3f}",
                "reference_y_in_search": f"{box_y:.3f}",
                "reference_width_in_search": f"{REFERENCE_SIZE * FINAL_SCALE:.3f}",
                "reference_height_in_search": f"{REFERENCE_SIZE * FINAL_SCALE:.3f}",
                "target_x_in_reference": target_x_in_reference,
                "target_y_in_reference": target_y_in_reference,
                **{
                    key: value if isinstance(value, str) else f"{value:.3f}"
                    for key, value in effects.csv_values().items()
                },
            }
        )
        print(
            f"Created {local_index + 1}/{samples}: sample_{index:05d}.png, {pattern_family}, "
            f"{effects.noise_difficulty} search noise ({effects.active_noise_effects})"
        )

    with LABELS_CSV.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(labels)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate diverse synthetic DRAM SEM image pairs.")
    parser.add_argument("--samples", type=int, default=DEFAULT_SAMPLES, help="Number of image pairs to generate.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="Fixed random seed for reproducible data.")
    args = parser.parse_args()
    generate_dataset(args.samples, args.seed)


if __name__ == "__main__":
    main()
