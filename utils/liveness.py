import numpy as np

# store previous face positions
previous_positions = {}

# minimum movement threshold (pixels)
MOVEMENT_THRESHOLD = 3


def check_liveness(name, box):

    """
    box = (x1, y1, x2, y2)
    """

    x1, y1, x2, y2 = box

    center = ((x1 + x2) // 2, (y1 + y2) // 2)

    if name not in previous_positions:

        previous_positions[name] = center
        return False

    prev_center = previous_positions[name]

    movement = np.linalg.norm(
        np.array(center) - np.array(prev_center)
    )

    previous_positions[name] = center

    if movement > MOVEMENT_THRESHOLD:

        return True

    return False