from pathlib import Path

from config import (
    REFERENCE_DIR,
    LABELS_CSV,
)

from utils import load_image_pair
from template_matching import find_template
from evaluation import load_ground_truth, calculate_error


def main():

    image_files = sorted(REFERENCE_DIR.glob("*.png"))

    if len(image_files) == 0:
        print("No images found!")
        return

    total_error = 0.0
    total_score = 0.0

    min_error = float("inf")
    max_error = 0.0

    print("=" * 70)
    print("Batch Localization Test")
    print("=" * 70)

    for image_path in image_files:

        filename = image_path.name

        reference, search = load_image_pair(filename)

        reference_small, location, score, result = find_template(
            reference,
            search,
        )

        predicted = (
            location[0],
            location[1],
        )

        ground_truth = load_ground_truth(
            LABELS_CSV,
            filename,
        )

        if ground_truth is None:

            print(f"{filename} -> Ground Truth Not Found")
            continue

        error = calculate_error(
            predicted,
            ground_truth,
        )

        total_error += error
        total_score += score

        min_error = min(min_error, error)
        max_error = max(max_error, error)

        print("-" * 70)
        print(f"Image           : {filename}")
        print(f"Prediction      : ({predicted[0]}, {predicted[1]})")
        print(f"Ground Truth    : ({ground_truth[0]:.2f}, {ground_truth[1]:.2f})")
        print(f"Similarity      : {score:.4f}")
        print(f"Error           : {error:.2f} pixels")

    image_count = len(image_files)

    average_error = total_error / image_count
    average_score = total_score / image_count

    print("\n")
    print("=" * 70)
    print("Final Report")
    print("=" * 70)

    print(f"Total Images        : {image_count}")
    print(f"Average Error       : {average_error:.2f} pixels")
    print(f"Minimum Error       : {min_error:.2f} pixels")
    print(f"Maximum Error       : {max_error:.2f} pixels")
    print(f"Average Similarity  : {average_score:.4f}")

    print("=" * 70)


if __name__ == "__main__":
    main()