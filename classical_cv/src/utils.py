import cv2
from pathlib import Path

from config import (
    REFERENCE_DIR,
    SEARCH_DIR,
)


def load_grayscale_image(image_path: Path):
    """
    Load an image in grayscale.
    """

    image = cv2.imread(str(image_path), cv2.IMREAD_GRAYSCALE)

    if image is None:
        raise FileNotFoundError(f"Could not load image: {image_path}")

    return image


def load_image_pair(filename: str):
    """
    Load the matching reference and search images.
    """

    reference_path = REFERENCE_DIR / filename
    search_path = SEARCH_DIR / filename

    reference = load_grayscale_image(reference_path)
    search = load_grayscale_image(search_path)

    return reference, search


def show_image(title: str, image):
    """
    Display an image.
    """

    cv2.imshow(title, image)
    cv2.waitKey(0)
    cv2.destroyAllWindows()