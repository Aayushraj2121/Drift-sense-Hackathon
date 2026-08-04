import argparse
import csv
import shutil

import cv2
import numpy as np

from config import (
    DEBUG_PREVIEW_DIR,
    DEFAULT_SAMPLES,
    DEFAULT_SEED,
    EDGE_BRIGHTENING,
    FINAL_SCALE,
    LABELS_CSV,
    LABELS_DIR,
    REFERENCE_BLUR_SIGMA,
    REFERENCE_CHARGING,
    REFERENCE_DIR,
    REFERENCE_NOISE_STD,
    REFERENCE_SIZE,
    SEARCH_BLUR_SIGMA,
    SEARCH_CHARGING,
    SEARCH_DIR,
    SEARCH_NOISE_STD,
    SEARCH_OUTPUT_SIZE,
    SEARCH_PHYSICAL_SIZE,
    TRAIN_FRACTION,
    VALIDATION_FRACTION,
)
from dram_pattern import PATTERN_FAMILIES, create_dram_layout
from noise_model import apply_sem_style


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
)


def prepare_output_folders() -> None:
    """Clear only previous generated data, never the environment or documentation."""
    for folder in (REFERENCE_DIR, SEARCH_DIR, LABELS_DIR, DEBUG_PREVIEW_DIR):
        folder.mkdir(parents=True, exist_ok=True)
        for item in folder.iterdir():
            if item.is_file():
                item.unlink()
            elif item.is_dir():
                shutil.rmtree(item)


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
    rng = np.random.default_rng(seed)
    labels: list[dict[str, object]] = []

    for index in range(samples):
        family_index = index % len(PATTERN_FAMILIES)
        target_center = (int(rng.integers(3500, 6501)), int(rng.integers(3500, 6501)))
        physical_search, pattern_family, target_type = create_dram_layout(
            family_index, int(rng.integers(0, 2**31 - 1)), target_center
        )

        # The target stays well inside the reference crop and is also present
        # in the larger physical search image before that image is downsampled.
        target_x_in_reference = int(rng.integers(320, 681))
        target_y_in_reference = int(rng.integers(320, 681))
        reference_x = target_center[0] - target_x_in_reference
        reference_y = target_center[1] - target_y_in_reference
        clean_reference = physical_search[
            reference_y : reference_y + REFERENCE_SIZE,
            reference_x : reference_x + REFERENCE_SIZE,
        ]
        clean_search = cv2.resize(
            physical_search,
            (SEARCH_OUTPUT_SIZE, SEARCH_OUTPUT_SIZE),
            interpolation=cv2.INTER_AREA,
        )

        reference = apply_sem_style(
            clean_reference, rng, REFERENCE_NOISE_STD, REFERENCE_BLUR_SIGMA, REFERENCE_CHARGING, EDGE_BRIGHTENING
        )
        search = apply_sem_style(
            clean_search, rng, SEARCH_NOISE_STD, SEARCH_BLUR_SIGMA, SEARCH_CHARGING, EDGE_BRIGHTENING
        )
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
                "split": split_for_index(index, samples),
                "pattern_family": pattern_family,
                "target_type": target_type,
                "reference_x_in_search": f"{box_x:.3f}",
                "reference_y_in_search": f"{box_y:.3f}",
                "reference_width_in_search": f"{REFERENCE_SIZE * FINAL_SCALE:.3f}",
                "reference_height_in_search": f"{REFERENCE_SIZE * FINAL_SCALE:.3f}",
                "target_x_in_reference": target_x_in_reference,
                "target_y_in_reference": target_y_in_reference,
            }
        )
        print(f"Created {index + 1}/{samples}: {pattern_family} ({target_type})")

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
