"""
leg_detection.py — Stage 1 of the people-avoidance pipeline.

Input : sensor_msgs/LaserScan
Output: List[LegMeasurement]

Students implement:
  - segment_scan()   : split the point cloud into contiguous clusters
  - detect_legs()    : identify leg-pair candidates and assign covariance R
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np
from sensor_msgs.msg import LaserScan


@dataclass
class LegMeasurement:
    """
    One detected person expressed as a 2-D position with observation covariance.

    Coordinate frame: the laser frame (x forward, y left).

    The symmetric 2x2 measurement covariance matrix R is stored as three
    independent entries so the Kalman filter can use them directly:

        R = [[Rxx, Rxy],
             [Rxy, Ryy]]

    Fields
    ------
    x, y  : Person position in the laser frame (metres).
    Rxx   : Variance along x (m²).
    Rxy   : Cross-covariance term (m²).
    Ryy   : Variance along y (m²).
    """
    x:   float
    y:   float
    Rxx: float
    Rxy: float
    Ryy: float


# ---------------------------------------------------------------------------
# Utility (provided — students do not need to modify this)
# ---------------------------------------------------------------------------

def scan_to_cartesian(scan: LaserScan) -> np.ndarray:
    """
    Convert LaserScan polar readings to (x, y) Cartesian points in the laser frame.

    Invalid ranges (inf, nan, out-of-bounds) are dropped.

    Returns:
        Array of shape (N, 2).  May be empty (shape (0, 2)) if no valid readings.
    """
    angles = np.linspace(scan.angle_min, scan.angle_max, len(scan.ranges))
    ranges = np.array(scan.ranges, dtype=float)

    valid = (
        np.isfinite(ranges)
        & (ranges > scan.range_min)
        & (ranges < scan.range_max)
    )
    r = ranges[valid]
    a = angles[valid]
    return np.column_stack((r * np.cos(a), r * np.sin(a)))  # (N, 2)


# ---------------------------------------------------------------------------
# TODO Stage 1a — segmentation
# ---------------------------------------------------------------------------

def segment_scan(
    points: np.ndarray,
    distance_threshold: float = 0.1,
) -> List[np.ndarray]:
    """
    Split a sorted point cloud into contiguous clusters.

    Two consecutive points belong to the same segment when their Euclidean
    distance is below *distance_threshold* (metres).

    Args:
        points:             (N, 2) array of Cartesian scan points, in scan order.
        distance_threshold: Maximum gap between consecutive points in a segment (m).

    Returns:
        List of (K_i, 2) arrays, one per segment.  Empty list if points is empty.

    TODO(student): implement FH-style segmentation.
        Pseudocode:
            current_segment = [points[0]]
            for i in range(1, len(points)):
                if dist(points[i], points[i-1]) > distance_threshold:
                    yield current_segment
                    current_segment = []
                current_segment.append(points[i])
            yield current_segment
    """
    if points.shape[0] == 0:
        return []

    segments = []
    current_segment = [points[0]]
    for i in range(1, points.shape[0]):
        if np.linalg.norm(points[i] - points[i-1]) > distance_threshold:
            segments.append(np.array(current_segment))
            current_segment = []
        current_segment.append(points[i])

    segments.append(np.array(current_segment))
    return segments


def circle_fit_features(segment: np.ndarray):
    """
    Fit a circle to a segment and return center, radius, and radial fit errors.
    """
    if segment.shape[0] < 3:
        return None

    x = segment[:, 0]
    y = segment[:, 1]
    a = np.column_stack((2.0 * x, 2.0 * y, np.ones(segment.shape[0])))
    b = x**2 + y**2

    try:
        center_x, center_y, constant = np.linalg.lstsq(a, b, rcond=None)[0]
    except np.linalg.LinAlgError:
        return None

    center = np.array([center_x, center_y])
    radius_squared = constant + center_x**2 + center_y**2
    if radius_squared <= 0.0:
        return None

    fitted_radius = np.sqrt(radius_squared)
    radial_residuals = np.linalg.norm(segment - center, axis=1) - fitted_radius
    epsilon = np.mean(radial_residuals**2)
    rms_radial_error = np.sqrt(epsilon)
    perimeter_fraction = np.mean(np.abs(radial_residuals) <= 0.02)

    return center, fitted_radius, epsilon, rms_radial_error, perimeter_fraction


# ---------------------------------------------------------------------------
# TODO Stage 1b — leg detection and covariance assignment
# ---------------------------------------------------------------------------

def detect_legs(
    scan: LaserScan,
    distance_threshold: float = 0.1,
    leg_radius: float = 0.10,
    max_leg_width: float = 0.25,
) -> List[LegMeasurement]:
    """
    Detect people from a LaserScan using geometric leg-pair matching (FH style).

    Pipeline
    --------
    1. Convert scan to Cartesian via scan_to_cartesian()  [provided].
    2. Segment the point cloud into contiguous clusters via segment_scan()  [TODO].
    3. For each segment whose width matches a single leg (≈ leg_radius), mark
       it as a leg candidate.
    4. Pair leg candidates whose midpoint separation is ≤ max_leg_width; the
       person position is the midpoint of the two leg centres.
    5. Assign observation covariance R for each detected person:
       a simple range-dependent isotropic model works as a starting point —
       Rxx = Ryy = σ², Rxy = 0, where σ grows with distance from the sensor.

    Args:
        scan:               Incoming LaserScan message.
        distance_threshold: Segmentation gap threshold (m).
        leg_radius:         Expected radius of a single leg segment (m).
        max_leg_width:      Maximum distance between the centres of two paired
                            leg segments (m).

    Returns:
        List of LegMeasurement.  Returns [] until students implement the body.
    """
    # Single Leg detection #######################################33
    points = scan_to_cartesian(scan)
    if points.shape[0] == 0:
        return []

    segments = segment_scan(points, distance_threshold=distance_threshold)

    leg_centroids = []

    for segment in segments:
        centered_segment = segment - np.mean(segment, axis=0)
        covariance = centered_segment.T @ centered_segment / segment.shape[0]
        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        eigenvalue_1 = eigenvalues[1]
        eigenvalue_2 = eigenvalues[0]
        principal_axis = eigenvectors[:, 1]
        projections = segment @ principal_axis
        width = np.max(projections) - np.min(projections)

        c_shape_score = 0.0
        if eigenvalue_1 > 0.0:
            c_shape_score = 1.0 - (eigenvalue_2 / eigenvalue_1)

        has_leg_width = width >= 0.08 and width <= 0.3
        has_min_points = segment.shape[0] > 3
        has_circularity = c_shape_score >= 0.4

        if has_leg_width and has_min_points: #and has_circularity:
            leg_centroids.append(np.mean(segment, axis=0))

    # Single Leg detection #######################################33

    detections = []
    sigma = 0.1

    for i in range(len(leg_centroids)):
        for j in range(i + 1, len(leg_centroids)):
            leg_distance = np.linalg.norm(leg_centroids[i] - leg_centroids[j])
            if leg_distance > 2*max_leg_width:
                continue

            person = (leg_centroids[i] + leg_centroids[j]) / 2.0
            range_to_person = np.linalg.norm(person)
            variance = max((sigma * range_to_person) ** 2, 1e-4)

            detections.append(LegMeasurement(
                x=float(person[0]),
                y=float(person[1]),
                Rxx=float(variance),
                Rxy=0.0,
                Ryy=float(variance),
            ))

    return detections
