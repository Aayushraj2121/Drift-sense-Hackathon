import cv2

from config import (
    MATCH_METHOD,
    RESIZED_TEMPLATE_SIZE,
)


def find_template(reference, search):
    """
    Find the best matching location of the reference
    inside the search image using NCC.
    """

    # Resize the reference image to match the search scale
    reference_small = cv2.resize(
        reference,
        RESIZED_TEMPLATE_SIZE,
        interpolation=cv2.INTER_AREA,
    )

    # Compute similarity map
    result = cv2.matchTemplate(
        search,
        reference_small,
        MATCH_METHOD,
    )

    # Find the highest similarity
    _, max_value, _, max_location = cv2.minMaxLoc(result)

    return (
        reference_small,
        max_location,
        max_value,
        result,
    )