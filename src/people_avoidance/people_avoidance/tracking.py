"""
tracking.py — Stage 2 of the people-avoidance pipeline.

Input : List[LegMeasurement]  (one per scan, from leg_detection.py)
Output: List[Track]           (maintained across scans)

Each track i models one person as a Gaussian:
    X^i_t ~ N(m^i_t, P^i_t)

State vector  m = [x, y, vx, vy]   (position + velocity in odom frame)
Covariance    P is 4 × 4.

Students implement:
  - KalmanTracker.__init__()   : define F and Q
  - KalmanTracker.predict()    : constant-velocity propagation
  - KalmanTracker.associate()  : measurement-to-track matching
  - KalmanTracker.update()     : KF update + track lifecycle management
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Tuple

import numpy as np

from .leg_detection import LegMeasurement


# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------

@dataclass
class Track:
    """
    Single-person track: state X^i_t ~ N(m^i_t, P^i_t).

    Attributes
    ----------
    m        : Mean state vector [x, y, vx, vy], shape (4,).
    P        : State covariance matrix, shape (4, 4).
    track_id : Unique integer identifier assigned at track creation.
    misses   : Number of consecutive scans without a matched measurement.
               The tracker deletes a track when misses > max_misses.

    Observation model
    -----------------
    Only position is observed.  The measurement matrix H projects the 4-D
    state to a 2-D observation:

        H = [[1, 0, 0, 0],
             [0, 1, 0, 0]]

    so that  z = H @ m + noise,  noise ~ N(0, R).
    """
    m:        np.ndarray   # shape (4,): [x, y, vx, vy]
    P:        np.ndarray   # shape (4, 4)
    track_id: int
    misses:   int = 0
    hits: int = 1
    confirmed: bool = False

# ---------------------------------------------------------------------------
# Kalman tracker
# ---------------------------------------------------------------------------

class KalmanTracker:
    """
    Multi-target constant-velocity Kalman filter with data association.

    Lifecycle of each call to update()
    -----------------------------------
    1. predict()    — propagate all tracks forward by dt.
    2. associate()  — match measurements to tracks.
    3. KF update    — correct matched tracks with measurements.
    4. Spawn        — create new tracks for unmatched measurements.
    5. Prune        — delete tracks that have been missed too many times.

    Typical usage
    -------------
    tracker = KalmanTracker(dt=0.1)
    for measurements in scan_stream:          # measurements: List[LegMeasurement]
        tracker.update(measurements)
        active_tracks = tracker.get_tracks()  # List[Track]
    """

    # Observation matrix H: extracts (x, y) from the 4-D state.
    H: np.ndarray = np.array(
        [[1, 0, 0, 0],
         [0, 1, 0, 0]],
        dtype=float,
    )

    def __init__(self, dt: float = 0.1, min_hits = 3, max_misses: int = 10, min_speed: float = 0.1) -> None:
        """
        Args:
            dt:         Time step between scans (seconds).
            max_misses: Delete a track after this many consecutive missed frames.
        """
        self.dt = dt
        self.max_misses = max_misses
        self.min_hits = min_hits
        self.tracks: List[Track] = []
        self._next_id: int = 0
        self.min_speed = min_speed

        # TODO(student): define the motion-model matrices here.
        #
        # Constant-velocity state transition (F):
        #
        self.F = np.array(
            [[1, 0, dt, 0],
             [0, 1, 0, dt],
             [0, 0, 1, 0],
             [0, 0, 0, 1]],
            dtype=float,
        )
        # self.Q = np.diag([0.05 ** 2, 0.05 ** 2, 0.1 ** 2, 0.1 ** 2])
        
        # Process noise covariance (Q) — tune experimentally:
        #
        #     A diagonal initialisation is a good starting point:
        #     Q = diag([σ_pos², σ_pos², σ_vel², σ_vel²])
        #     where σ_pos ≈ 0.05 m,  σ_vel ≈ 0.1 m/s.
        #
        # Store them as:
        #     self.F = ...   (shape 4×4)
        #     self.Q = ...   (shape 4×4)

        sigma_pos = 0.1
        sigma_vel = 0.25
        dt2 = dt*dt
        dt3 = dt2*dt

        self.Q = np.array(([[sigma_pos*dt3/3, 0, sigma_pos*dt2/2, 0],
                            [0, sigma_vel*dt3/3, 0, sigma_vel*dt2/2],
                            [sigma_pos*dt2/2, 0, sigma_pos*dt, 0],
                            [0, sigma_vel*dt2/2, 0, sigma_vel*dt]]))

    def predict(self) -> None:
        """
        Propagate every active track forward one time step.

        For each track i apply the constant-velocity model:

            m^i_t|t-1  =  F  @  m^i_t-1
            P^i_t|t-1  =  F  @  P^i_t-1  @  F.T  +  Q

        This is called automatically at the start of every update() cycle.
        """
        F = self.F
        FT = F.T
        Q = self.Q
        for track in self.tracks:
            track.m = F @ track.m
            track.P = F @ track.P @ FT + Q

    def associate(
        self,
        measurements: List[LegMeasurement],
    ) -> List[Tuple[int, int]]:
        """
        Match measurements to existing tracks (global nearest-neighbour).

        Args:
            measurements: LegMeasurement list from the current scan.

        Returns:
            List of (track_index, measurement_index) pairs where
            track_index  indexes into self.tracks and
            meas_index   indexes into measurements.

            Unmatched measurements → passed to update() for track spawning.
            Unmatched tracks       → miss counter incremented in update().

        Implementation steps
        --------------------
        1. Build a cost matrix  C  of shape (n_tracks, n_measurements).
           A simple Euclidean distance between the track's predicted position
           (track.m[:2]) and each measurement's (x, y) is a correct first step.
           A more principled approach uses Mahalanobis distance:

               d²_ij = innovation.T @ inv(S_ij) @ innovation
               where innovation = [meas.x - m[0], meas.y - m[1]]
                     S_ij       = H @ P @ H.T + R_j

        2. Solve the linear assignment problem:

               from scipy.optimize import linear_sum_assignment
               row_ind, col_ind = linear_sum_assignment(C)

        3. Gate: reject any assignment (i, j) where C[i, j] > gate_threshold
           to prevent associating a track with a far-away measurement.
           A typical gate for Euclidean cost: 1.0–2.0 m.

        If there are no tracks or no measurements, return [].
        """
        if not self.tracks or not measurements:
            return []

        from scipy.optimize import linear_sum_assignment

        n_tracks = len(self.tracks)
        n_measurements = len(measurements)
        costs = np.empty((n_tracks, n_measurements), dtype=float)

        for ti, track in enumerate(self.tracks):
            predicted_pos = track.m[:2]
            position_cov = track.P[:2, :2]
            for mi, meas in enumerate(measurements):
                innovation = np.array([meas.x, meas.y], dtype=float) - predicted_pos
                R = np.array(
                    [[meas.Rxx, meas.Rxy],
                     [meas.Rxy, meas.Ryy]],
                    dtype=float,
                )
                S = position_cov + R
                costs[ti, mi] = innovation @ np.linalg.solve(S, innovation)

        track_idxs, meas_idxs = linear_sum_assignment(costs)
        gate_threshold = 5.991
        return [
            (int(ti), int(mi))
            for ti, mi in zip(track_idxs, meas_idxs)
            if costs[ti, mi] <= gate_threshold
        ]

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _spawn_track(self, meas: LegMeasurement) -> None:
        """Initialise a new Track from an unmatched measurement."""
        m = np.array([meas.x, meas.y, 0.0, 0.0], dtype=float)

        # TODO(student): set a sensible initial covariance P0.
        #   A common diagonal initialisation:
        #   P0 = diag([Rxx, Ryy, σ_vel², σ_vel²])
        #   using the measurement's own Rxx, Ryy as position uncertainty seeds.
        P = np.eye(4, dtype=float)*0.3   # placeholder — replace in your implementation

        self.tracks.append(Track(m=m, P=P, track_id=self._next_id))
        self._next_id += 1

    # ------------------------------------------------------------------
    # TODO Stage 2c — full update cycle
    # ------------------------------------------------------------------

    def update(self, measurements: List[LegMeasurement]) -> None:
        """
        Run one complete tracking cycle: predict → associate → KF update.

        Steps
        -----
        1. Call self.predict() to propagate all tracks.
        2. Call self.associate(measurements) to get matched pairs.
        3. For each matched (track_index, meas_index) pair, apply the KF
           update equations:

               z   =  np.array([meas.x, meas.y])
               R   =  np.array([[meas.Rxx, meas.Rxy],
                                 [meas.Rxy, meas.Ryy]])
               y   =  z  -  H @ m              # innovation
               S   =  H  @  P  @  H.T  +  R   # innovation covariance
               K   =  P  @  H.T  @  np.linalg.inv(S)   # Kalman gain
               m   =  m  +  K  @  y            # updated mean
               P   =  (I  -  K  @  H)  @  P   # updated covariance
                                               # (Joseph form is numerically safer)

        4. For matched tracks: reset track.misses = 0.
           For unmatched tracks: increment track.misses by 1.

        5. Spawn a new Track (via self._spawn_track) for every measurement
           that was NOT matched to any existing track.

        6. Remove tracks from self.tracks where track.misses > self.max_misses.

        The stub below performs steps 1–2 and identifies the matched/unmatched
        sets so students can fill in steps 3–6 without having to re-derive those
        sets themselves.
        """
        self.predict()
        assignments = self.associate(measurements)

        matched_track_idxs = {ti for ti, _ in assignments}
        matched_meas_idxs  = {mi for _, mi in assignments}

        # TODO(student): step 3 — apply KF update for each (ti, mi) in assignments
        for ti, mi in assignments:

            z   =  np.array([measurements[mi].x, measurements[mi].y])
            R   =  np.array([[measurements[mi].Rxx, measurements[mi].Rxy],
                             [measurements[mi].Rxy, measurements[mi].Ryy]])
            y   =  z  -  self.H @ self.tracks[ti].m                                     # innovation
            S   =  self.H  @  self.tracks[ti].P  @  self.H.T  +  R                      # innovation covariance
            K   =  self.tracks[ti].P  @  self.H.T  @  np.linalg.inv(S)                  # Kalman gain
            self.tracks[ti].m   =  self.tracks[ti].m  +  K  @  y                        # updated mean
            self.tracks[ti].P   =  (np.eye(4)  -  K  @  self.H)  @  self.tracks[ti].P   # updated covariance
                                                                                        # (Joseph form is numerically safer)

        # TODO(student): step 4 — update miss counters
        for i in range(len(self.tracks)):
            if i not in matched_track_idxs:
                self.tracks[i].misses += 1
            else:
                self.tracks[i].hits += 1
                self.tracks[i].misses = 0

                speed = np.hypot(self.tracks[i].m[2], self.tracks[i].m[3])

                self.tracks[i].confirmed = True

                # if not self.tracks[i].confirmed:
                #     if self.tracks[i].hits >= self.min_hits and speed >= self.min_speed:
                #         self.tracks[i].confirmed = True

        # TODO(student): step 5 — spawn tracks for unmatched measurements
        for mi, meas in enumerate(measurements):
            if mi not in matched_meas_idxs:
                self._spawn_track(meas)

        # TODO(student): step 6 — prune stale tracks
        self.tracks = [t for t in self.tracks if t.misses <= self.max_misses]

    # ------------------------------------------------------------------
    # Read-only access
    # ------------------------------------------------------------------

    def get_tracks(self) -> List[Track]:
        return [track for track in self.tracks if track.confirmed]