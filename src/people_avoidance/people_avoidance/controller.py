"""
controller.py — Stage 3 of the people-avoidance pipeline.

Input : List[Track], robot pose (x, y, theta)
Output: geometry_msgs/Twist  published on /cmd_vel

Students implement:
  - obstacle_radius()    : derive a safety radius from track covariance
  - compute_velocity()   : avoidance policy → linear + angular velocity command
"""
from __future__ import annotations

import math
from typing import List

import numpy as np
from geometry_msgs.msg import Twist
import osqp
from scipy import sparse

from .tracking import Track


def cbf_qp_osqp(
    u_nom: np.ndarray,
    tracks: List[Track],
    max_linear_speed: float = 0.2,
    max_angular_speed: float = 1.0,
    obstacle_radius_scale: float = 2.0,
    gamma: float = 2.0,
    L: float = 0.3,
    w_w: float = 0.1,
    robot_radius: float = 0.25,
    person_radius: float = 0.1,
    safety_margin: float = 0.20,
) -> np.ndarray:
    """
    OSQP implementation of the Dubins lookahead CBF-QP safety filter.

    Input:
        u_nom = [v_nom, omega_nom]

    Output:
        u_safe = [v_safe, omega_safe]
    """

    # Decision variable:
    # u = [v, omega]

    # Objective:
    # min (v - v_nom)^2 + w_w * (omega - omega_nom)^2
    P = sparse.csc_matrix(np.diag([2.0, 2.0 * w_w]))
    q = np.array([
        -2.0 * float(u_nom[0]),
        -2.0 * w_w * float(u_nom[1]),
    ])

    A_rows = []
    upper_bounds = []

    # ------------------------------------------------------------
    # Multiple CBF constraints, one per tracked person
    # ------------------------------------------------------------
    for track in tracks:
        px = float(track.m[0])  # person x in robot/LiDAR frame: forward
        py = float(track.m[1])  # person y in robot/LiDAR frame: left

        dist = math.hypot(px, py)

        # Ignore people behind unless very close
        if px < -0.2 and dist > 0.6:
            continue

        r_uncertainty = obstacle_radius(track, obstacle_radius_scale)

        r_safe = (
            robot_radius
            + person_radius
            + safety_margin
            + r_uncertainty
        )

        # Robot frame:
        # robot pose is x = [0, 0, 0]
        # lookahead point is P = [L, 0]
        #
        # p_obs = [px, py]
        # e = robot_position - p_obs = [-px, -py]
        #
        # heading = [1, 0]
        # lateral = [0, 1]
        #
        # s = e dot heading = -px
        # q = e dot lateral = -py
        s = -px
        q_lat = -py

        # h_L = ||P - p_obs||^2 - (r_safe + L)^2
        hL = (L - px) ** 2 + (0.0 - py) ** 2 - (r_safe + L) ** 2

        # CBF:
        # 2(s+L)v + 2Lq omega >= -gamma hL
        #
        # OSQP upper-bound form:
        # -2(s+L)v - 2Lq omega <= gamma hL
        A_cbf = [
            -2.0 * (s + L),
            -2.0 * L * q_lat,
        ]

        b_cbf = gamma * hL

        A_rows.append(A_cbf)
        upper_bounds.append(b_cbf)

    # ------------------------------------------------------------
    # Input box constraints
    # 0 <= v <= max_linear_speed
    # -max_angular_speed <= omega <= max_angular_speed
    # ------------------------------------------------------------
    A_box = np.array([
        [1.0, 0.0],
        [0.0, 1.0],
    ])

    lower_box = np.array([
        -max_linear_speed,
        -max_angular_speed,
    ])

    upper_box = np.array([
        max_linear_speed,
        max_angular_speed,
    ])

    if len(A_rows) > 0:
        A_cbf_all = np.array(A_rows, dtype=float)
        A = sparse.csc_matrix(np.vstack([A_cbf_all, A_box]))

        lower = np.concatenate([
            -np.inf * np.ones(len(A_rows)),
            lower_box,
        ])

        upper = np.concatenate([
            np.array(upper_bounds, dtype=float),
            upper_box,
        ])
    else:
        A = sparse.csc_matrix(A_box)
        lower = lower_box
        upper = upper_box

    solver = osqp.OSQP()
    solver.setup(
        P=P,
        q=q,
        A=A,
        l=lower,
        u=upper,
        verbose=False,
        polish=True,
    )

    result = solver.solve()

    if result.info.status_val not in (1, 2):  # solved or solved inaccurate
        return np.array([0.0, 0.0], dtype=float)

    u_safe = np.array(result.x, dtype=float)

    u_safe[0] = float(np.clip(u_safe[0], 0.0, max_linear_speed))
    u_safe[1] = float(np.clip(u_safe[1], -max_angular_speed, max_angular_speed))

    return u_safe
# ---------------------------------------------------------------------------
# TODO Stage 3a — uncertainty-aware obstacle radius
# ---------------------------------------------------------------------------
def obstacle_radius(track: Track, sigma_scale: float) -> float:
    pos_cov = track.P[:2, :2]
    eigenvals = np.linalg.eigvalsh(pos_cov)
    lambda_max = float(eigenvals[-1])
    return sigma_scale * math.sqrt(max(lambda_max, 0.0))

def angle_wrap(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))
# ---------------------------------------------------------------------------
# TODO Stage 3b — avoidance policy
# ---------------------------------------------------------------------------

def compute_velocity(
    tracks: List[Track],
    v_nom: float,
    w_nom: float,
    robot_x: float,
    robot_y: float,
    robot_theta: float,
    max_linear_speed: float = 0.2,
    max_angular_speed: float = 1.0,
    obstacle_radius_scale: float = 2.0,
) -> Twist:

    cmd = Twist()

    # Temporary nominal input:
    # move forward. Later this will come from the goal-navigation controller.
    u_nom = np.array([v_nom, w_nom], dtype=float)

    u_safe = cbf_qp_osqp(
        u_nom=u_nom,
        tracks=tracks,
        max_linear_speed=max_linear_speed,
        max_angular_speed=max_angular_speed,
        obstacle_radius_scale=obstacle_radius_scale,
        gamma=2.0,
        L=0.3,
        w_w=0.1,
    )

    cmd.linear.x = float(u_safe[0])
    cmd.angular.z = float(u_safe[1])

    return cmd