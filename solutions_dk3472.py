from typing import List, Tuple, Union

import numpy as np

# --------------------------------------------------------------------------
# Academic Honesty Policy
# --------------------------------------------------------------------------

# The below credentials are equivalent to signing the academic honesty policy
STUDENT_NAME = "Daanish Khan"  # TODO: Fill in your name
STUDENT_UNI = "dk3472"  # TODO: Fill in your UNI


def sign_academic_honesty_policy():
    assert (
        STUDENT_NAME is not None and STUDENT_UNI is not None
    ), "Please fill in your STUDENT_NAME and STUDENT_UNI at the top of solutions_UNI.py"

    print(
        f"I, {STUDENT_NAME} ({STUDENT_UNI}), certify that I have read and agree to the"
        " Code of Academic Integrity."
    )


# --------------------------------------------------------------------------
# Challenge 1: Photometric Stereo
# --------------------------------------------------------------------------
def find_sphere(
    img: np.ndarray,
) -> Union[Tuple[Tuple[float, float], float], Tuple[None, None]]:
    """
    Locate the center of a (single) sphere in an image and compute its radius.

    Args:
        img (np.ndarray): Input image.

    Returns:
        Union[Tuple[Tuple[float, float], float], Tuple[None, None]]: The center and radius of the sphere, where the center
            is a 2 element tuple (x, y) representing the indices of the sphere center, and radius is the pixel radius of
            of the sphere. Return (None, None) if no sphere is located in the image.
    """
    fg = img > 0

    if not np.any(fg):
        return None, None

    ys, xs = np.where(fg)
    cx = float(xs.mean())
    cy = float(ys.mean())
    center = (cx, cy)

    area = float(np.count_nonzero(fg))
    radius = float(np.sqrt(area / np.pi))

    return center, radius


def compute_light_directions(
    center: Tuple[float, float], radius: float, imgs: List[np.ndarray]
) -> np.ndarray:
    """
    Compute the direction to the light source.

    Args:
        center (Tuple[float, float]): Set of (x, y) coordinates to the sphere center.
        radius (float): Radius of the circle produced by the sphere on the image plane.
        imgs (List[np.ndarray]): An iterable of images of an object.

    Returns:
        np.ndarray: Nx3 array, where N=len(imgs), containing the normal vector to the brightest surface spot on
            the sphere in each image in imgs.
    """
    cx, cy = center
    light_dirs = []

    for img in imgs:
        yb, xb = np.unravel_index(np.argmax(img), img.shape)
        I = float(img[yb, xb])

        # 2. Convert to sphere-centered coordinates
        X = xb - cx
        Y = yb - cy

        # 3. Solve for Z using sphere equation
        # r^2 = X^2 + Y^2 + Z^2
        inside = radius**2 - (X**2 + Y**2)
        if inside < 0:
            Z = 0.0   # numerical safety
        else:
            Z = np.sqrt(inside)

        # 4. Compute normal (unit vector)
        n = np.array([X, Y, Z], dtype=float) / radius

        # 5. Scale by intensity
        light_vec = I * n
        light_dirs.append(light_vec)

    return np.vstack(light_dirs)


def compute_mask(imgs: List[np.ndarray]) -> np.ndarray:
    """
    Compute a binary foreground mask for the object.

    Args:
        imgs (List[np.ndarray]): An iterable of images of an object.

    Returns:
        np.ndarray: A binary mask where 1=object, 0=background.
    """
    raise NotImplementedError()


def compute_normals(
    light_dirs: np.ndarray, imgs: List[np.ndarray], mask: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Compute the normals and albedo to an object's surface.

    Args:
        light_dirs (np.ndarray): 5x3 lighting direction matrix from
            compute_light_directions.
        imgs (List[np.ndarray]): An iterable of images of an object.
        mask (np.ndarray): Binary foreground mask of an object.

    Returns:
        Tuple[np.ndarray, np.ndarray]: The surface normals and albedo of the object.
    """
    raise NotImplementedError()


def scene_relighting(
    mask: np.ndarray,
    normals: np.ndarray,
    albedo_img: np.ndarray,
    pointcloud: np.ndarray,
    point_source_xyz: np.ndarray,
    point_source_intensity: float,
) -> np.ndarray:
    """
    Compute the surface radiance at each point on the vase under the given
    illumination. Assume the vase is lambertian.

    The relit image will be scaled to [0, 1] using the lambertian shading
    equation. Before returning the image, you should scale it to a uint8 in
    the range [0, 255].

    Args:
        mask (np.ndarray): A binary mask where 1=object, 0=background.
        normals (np.ndarray): The normal vector at each point on the object image.
        albedo_img (np.ndarray): The albedo image of the object.
        pointcloud (np.ndarray): A the xyz location of each point in the image.
        point_source_xyz (np.ndarray): The xyz location of the point source illuminating the object.
        point_source_intensity (np.ndarray): The intensity location of the point source illuminating the object.

    Returns:
        np.ndarray: A relit image of the vase.
    """
    raise NotImplementedError()
