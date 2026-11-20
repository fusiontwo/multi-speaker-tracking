import numpy as np
import tqdm
from numpy.linalg import norm


def normalize(vec: np.ndarray) -> np.ndarray:
    # Get a unit vector.
    vec = vec / norm(vec)
    vec = vec / norm(vec)
    assert np.isclose(norm(vec), 1), 'norm of vec is not close to 1'
    return vec


def circular_array_geometry(radius: float, mic_num: int) -> np.ndarray:
    # Generate a circular array centered at the origin.
    # Its placement can later be changed by rotating it or shifting its center.
    pos_rcv = np.empty((mic_num, 3))
    v1 = np.array([1, 0, 0])  # Position of the first microphone (must be a unit vector)
    v1 = normalize(v1)  # Unit vector
    # Rotate v1 horizontally around the origin by each angle to generate the other microphone positions.
    angles = np.arange(0, 2 * np.pi, 2 * np.pi / mic_num)
    for idx, angle in enumerate(angles):
        x = v1[0] * np.cos(angle) - v1[1] * np.sin(angle)
        y = v1[0] * np.sin(angle) + v1[1] * np.cos(angle)
        pos_rcv[idx, :] = normalize(np.array([x, y, 0]))
    # Set the radius.
    pos_rcv *= radius
    return pos_rcv


def linear_array_geometry(radius: float, mic_num: int) -> np.ndarray:
    xs = np.arange(start=0, stop=radius * mic_num, step=radius)
    xs -= np.mean(xs)  # Move the center to the origin.
    pos_rcv = np.zeros((mic_num, 3))
    pos_rcv[:, 0] = xs
    return pos_rcv


def chime3_array_geometry() -> np.ndarray:
    # TODO: Add microphone orientation vectors and omnidirectional or hemispherical pickup patterns.
    pos_rcv = np.zeros((6, 3))
    pos_rcv[0, :] = np.array([-0.1, 0.095, 0])
    pos_rcv[1, :] = np.array([0, 0.095, 0])
    pos_rcv[2, :] = np.array([0.1, 0.095, 0])
    pos_rcv[3, :] = np.array([-0.1, -0.095, 0])
    pos_rcv[4, :] = np.array([0, -0.095, 0])
    pos_rcv[5, :] = np.array([0.1, -0.095, 0])

    # Verify that the side lengths are correct and adjacent sides are perpendicular.
    assert np.isclose(np.linalg.norm(pos_rcv[0, :] - pos_rcv[1, :]), 0.1), 'distance between #1 and #2 is wrong'
    assert np.isclose(np.linalg.norm(pos_rcv[1, :] - pos_rcv[2, :]), 0.1), 'distance between #2 and #3 is wrong'
    assert np.isclose(np.linalg.norm(pos_rcv[0, :] - pos_rcv[3, :]), 0.19), 'distance between #1 and #4 is wrong'
    assert np.isclose(np.linalg.norm(pos_rcv[2, :] - pos_rcv[5, :]), 0.19), 'distance between #3 and #6 is wrong'
    assert np.isclose(np.linalg.norm(pos_rcv[3, :] - pos_rcv[4, :]), 0.1), 'distance between #4 and #5 is wrong'
    assert np.isclose(np.linalg.norm(pos_rcv[4, :] - pos_rcv[5, :]), 0.1), 'distance between #5 and #6 is wrong'
    assert np.isclose(np.dot(pos_rcv[0, :] - pos_rcv[1, :], pos_rcv[0, :] - pos_rcv[3, :]), 0), 'not vertical'
    assert np.isclose(np.dot(pos_rcv[2, :] - pos_rcv[5, :], pos_rcv[4, :] - pos_rcv[5, :]), 0), 'not vertical'
    return pos_rcv


def libricss_array_geometry() -> np.ndarray:
    pos_rcv = np.zeros((7, 3))
    pos_rcv_c = circular_array_geometry(radius=0.0425, mic_num=6)
    pos_rcv[1:, :] = pos_rcv_c
    return pos_rcv