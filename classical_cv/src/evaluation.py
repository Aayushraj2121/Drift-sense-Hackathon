import csv
import math


def load_ground_truth(csv_path, filename):
    """
    Read the ground truth coordinates for one image from labels.csv.
    """

    with csv_path.open("r", newline="", encoding="utf-8") as file:

        reader = csv.DictReader(file)

        for row in reader:

            if row["filename"] == filename:

                x = float(row["reference_x_in_search"])
                y = float(row["reference_y_in_search"])

                return (x, y)

    return None


def calculate_error(predicted, ground_truth):
    """
    Calculate Euclidean distance between predicted and ground truth coordinates.
    """

    predicted_x, predicted_y = predicted
    ground_truth_x, ground_truth_y = ground_truth

    error = math.sqrt(
        (predicted_x - ground_truth_x) ** 2
        + (predicted_y - ground_truth_y) ** 2
    )

    return error