import cv2

from config import LABELS_CSV
from utils import load_image_pair, show_image
from template_matching import find_template
from evaluation import load_ground_truth, calculate_error


def main():

    # ==========================================
    # Select Image
    # ==========================================

    filename = "sample_00001.png"

    # ==========================================
    # Load Images
    # ==========================================

    reference, search = load_image_pair(filename)

    print("=" * 50)
    print(" Image Loaded Successfully!")
    print("=" * 50)

    print(f"Reference Shape : {reference.shape}")
    print(f"Search Shape    : {search.shape}")

    # ==========================================
    # Template Matching
    # ==========================================

    reference_small, location, score, result = find_template(
        reference,
        search,
    )

    predicted = (location[0], location[1])

    print("\n" + "=" * 50)
    print(" Localization Result")
    print("=" * 50)

    print(f"Predicted X Coordinate : {predicted[0]}")
    print(f"Predicted Y Coordinate : {predicted[1]}")
    print(f"Similarity Score       : {score:.4f}")

    # ==========================================
    # Evaluation
    # ==========================================

    ground_truth = load_ground_truth(
        LABELS_CSV,
        filename,
    )

    if ground_truth is not None:

        error = calculate_error(
            predicted,
            ground_truth,
        )

        print("\n" + "=" * 50)
        print(" Evaluation")
        print("=" * 50)

        print(f"Ground Truth X : {ground_truth[0]:.2f}")
        print(f"Ground Truth Y : {ground_truth[1]:.2f}")
        print(f"Localization Error : {error:.2f} pixels")

    else:

        print("Ground Truth not found!")

    # ==========================================
    # Draw Prediction
    # ==========================================

    search_display = search.copy()

    x, y = predicted

    h, w = reference_small.shape

    # Draw bounding box
    cv2.rectangle(
        search_display,
        (x, y),
        (x + w, y + h),
        255,
        2,
    )

    # Center point
    center_x = x + w // 2
    center_y = y + h // 2

    cv2.circle(
        search_display,
        (center_x, center_y),
        5,
        255,
        -1,
    )

    # Show predicted coordinates
    cv2.putText(
        search_display,
        f"({center_x}, {center_y})",
        (center_x + 10, center_y - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        255,
        1,
    )

    # Show similarity score
    cv2.putText(
        search_display,
        f"Score: {score:.3f}",
        (20, 30),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        255,
        2,
    )

    # Show ground truth (for testing only)
    if ground_truth is not None:

        gt_x = int(ground_truth[0] + w // 2)
        gt_y = int(ground_truth[1] + h // 2)

        cv2.drawMarker(
            search_display,
            (gt_x, gt_y),
            200,
            cv2.MARKER_CROSS,
            18,
            2,
        )

        cv2.putText(
            search_display,
            "GT",
            (gt_x + 8, gt_y - 8),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            200,
            1,
        )

    # ==========================================
    # Display Images
    # ==========================================

    print("\nDisplaying Images...")

    show_image(
        "Reference Image",
        reference,
    )

    show_image(
        "Localization Result",
        search_display,
    )


if __name__ == "__main__":
    main()