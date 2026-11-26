"""Per-pair photometric evidence supplied to a trained neural refiner."""
import cv2
import numpy as np

MATCHING_OFFSETS = tuple(range(-8, 9, 2))

def matching_costs(left, right, physical):
    height, width = left.shape
    yy, xx = np.mgrid[:height, :width].astype(np.float32)
    costs = []
    for offset in MATCHING_OFFSETS:
        warped = cv2.remap(right, xx - physical - offset, yy,
                           cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        error = np.abs(left - warped)
        costs.append(cv2.boxFilter(error, -1, (3, 3), borderType=cv2.BORDER_REPLICATE))
    return np.stack(costs).astype(np.float32)
