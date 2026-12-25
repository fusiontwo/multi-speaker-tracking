# Copyright 2026 Google LLC
# Adapted for AMI Encoder Lab. Local names and imports changed. See licenses/SOURCES.md.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

"""Original microphone geometry helpers shared by the two implementations."""

import numpy as np


def mpe_modulation(
    r: float,
    theta: float,
    phi: float,
    embedding_dim: int = 256,
    alpha: float = 7.0,
    beta: float = 4.0,
    modulation_type: str = "phase_modulation",
) -> np.ndarray:
    """Phase or frequency modulation of a Microphone Positional Encoding (MPE).

    This is based on equations 2 and 3 of the source paper:
    "DNN-Based Geometry-Invariant DOA Estimation With Microphone Positional
    Encoding and Complexity Gradual Training",
    https://ieeexplore.ieee.org/abstract/document/11027482
    The function takes in the spherical coordinates of the microphone and returns
    the MPE. The paper proposes two approaches for the modulation, phase and
    frequency modulation. We implement both here.

    Args:
        r: Distance of the microphone from the origin (spherical coordinates).
        theta: Elevation of the microphone in radians (spherical coordinates).
        phi: Azimuth of the microphone in radians (spherical coordinates).
        embedding_dim: The latent feature size of the model.
        alpha: The amplitude scaling factor.
        beta: The frequency scaling factor.
        modulation_type: The type of modulation to use, either "phase_modulation"
          or "frequency_modulation".

    Returns:
        A NumPy array of shape (M,) representing the positional encoding.
    """
    # Eq. (2): Create the base vector v, uniformly sampled from [0, 1)
    if embedding_dim % 4 != 0:
        raise ValueError(f"embedding_dim must be divisible by 4, got {embedding_dim}")
    v = (4 / embedding_dim) * np.arange(embedding_dim / 4)

    # Eq. (3): Calculate the four M/4-dimensional components
    match modulation_type:
        case "phase_modulation":
            elevation_cos = np.cos(2 * np.pi * beta * v + theta)
            elevation_sin = np.sin(2 * np.pi * beta * v + theta)
            azimuth_cos = np.cos(2 * np.pi * beta * v + phi)
            azimuth_sin = np.sin(2 * np.pi * beta * v + phi)
        case "frequency_modulation":
            elevation_cos = np.cos(theta * beta * v)
            elevation_sin = np.sin(theta * beta * v)
            azimuth_cos = np.cos(phi * beta * v)
            azimuth_sin = np.sin(phi * beta * v)
        case _:
            raise ValueError(f"Unsupported modulation type: {modulation_type}")

    # Concatenate the components to form the embedding_dim sized vector
    p_c = np.concatenate((elevation_cos, elevation_sin, azimuth_cos, azimuth_sin))

    # Apply amplitude scaling
    return alpha * r * p_c


def arbitrary_mic_geometry_embeddings(
    mics_coord_cartesian: np.ndarray,
    embedding_dim: int = 256,
    position_modulation_type: str = "phase_modulation",
) -> np.ndarray:
    """Calculates the Microphone Positional Encoding (MPE) for arbitrary mics.

    This function takes in the cartesian coordinates of the microphones and
    returns the MPE.

    Args:
        mics_coord_cartesian: A NumPy array of shape (num_mics, 3) representing
          the cartesian coordinates of the microphones.
        embedding_dim: The latent feature size of the model. Should be divisible
          by 4.
        position_modulation_type: The type of modulation to use, either
          "phase_modulation" or "frequency_modulation".

    Returns:
        A NumPy array of shape (num_mics, embedding_dim) representing the
        positional encoding for each mic.
    """
    num_mics = mics_coord_cartesian.shape[0]
    spherical_mics = convert_mics_to_spherical_coordinates(mics_coord_cartesian)
    pm_encoding = np.zeros((num_mics, embedding_dim))
    i = 0
    for mic in spherical_mics:
        pm_encoding[i] = mpe_modulation(
            r=mic[0],
            theta=mic[1],
            phi=mic[2],
            embedding_dim=embedding_dim,
            modulation_type=position_modulation_type,
        )
        i += 1

    return pm_encoding


def find_centroid_of_mics(
    mics_coord_cartesian: np.ndarray,
) -> tuple[float, float, float]:
    """Finds the centroid of the microphone array.

    Args:
      mics_coord_cartesian: A NumPy array of shape (num_mics, 3) representing the
        cartesian coordinates of the microphones.

    Returns:
      A tuple of the centroid coordinates (x, y, z).
    """
    centroid_x = np.mean(mics_coord_cartesian[:, 0])
    centroid_y = np.mean(mics_coord_cartesian[:, 1])
    centroid_z = np.mean(mics_coord_cartesian[:, 2])
    return centroid_x, centroid_y, centroid_z


def convert_mics_to_spherical_coordinates(receiver_loc) -> np.ndarray:
    """Converts the microphone cartesian coordinates to spherical coordinates.

    Args:
      receiver_loc: A NumPy array of shape (num_mics, 3) representing the
        cartesian coordinates of the microphones.

    Returns:
      A NumPy array of shape (num_mics, 3) representing the spherical coordinates
      (r, theta, phi). - distance, elevation, azimuth.
    """
    xc, yc, zc = find_centroid_of_mics(receiver_loc)
    num_mics = receiver_loc.shape[0]
    spherical_coordinates = np.zeros((num_mics, 3))

    for i in range(num_mics):
        mic_x = receiver_loc[i][0] - xc
        mic_y = receiver_loc[i][1] - yc
        mic_z = receiver_loc[i][2] - zc

        distance = np.sqrt(mic_x**2 + mic_y**2 + mic_z**2)
        # At the centroid the radial multiplier is zero for every angle.
        if distance < 1e-8:
            continue
        theta = np.acos(np.clip(mic_z / distance, -1., 1.))  # elevation
        phi = np.arctan2(mic_y, mic_x)  # azimuth

        spherical_coordinates[i, 0] = distance
        spherical_coordinates[i, 1] = theta
        spherical_coordinates[i, 2] = phi

    return spherical_coordinates
