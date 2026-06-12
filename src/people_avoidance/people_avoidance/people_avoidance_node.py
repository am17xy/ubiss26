"""
people_avoidance_node.py — ROS 2 node that wires the pipeline together.

Tracking data flow (triggered by each incoming /scan message):
    /scan  ──► detect_legs()      ──► List[LegMeasurement]
                                           │
                                    tracker.update()
                                           │
                                     List[Track]

Control data flow (triggered by each incoming /cmd_vel message):
    /cmd_vel ──► compute_velocity(latest tracks, nominal cmd, robot pose)
                                           │
                                     /cmd_vel_safe

The node wires the stages; the stage bodies are stubs until students fill them in.
With all stubs in place the node publishes a zero Twist on /cmd_vel_safe — safe
to run from day one without any implementation.

Robot pose source
-----------------
Pose is read from nav_msgs/Odometry on the `odom_topic` parameter (default: /odom).
Odometry provides the robot pose in the odom frame, which is also the frame in
which the robot pose is reported. Track messages are stamped with the incoming
scan frame because detections and tracker state are expressed in the LiDAR frame.

For deployment beyond the simulator (e.g. with SLAM), replace the odometry
subscription with a TF lookup:

    import tf2_ros
    self.tf_buffer   = tf2_ros.Buffer()
    self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)
    # In _scan_cb:
    t = self.tf_buffer.lookup_transform(odom_frame, base_frame, rclpy.time.Time())
    robot_x     = t.transform.translation.x
    robot_y     = t.transform.translation.y
    robot_theta = _yaw_from_quaternion(t.transform.rotation.{x,y,z,w})

ROS 2 Parameters (tune at launch; no code changes required)
-----------------------------------------------------------
scan_topic              str    /scan          LaserScan input topic
cmd_vel_topic_nom       str    /cmd_vel       Twist nominal input topic
cmd_vel_topic_safe      str    /cmd_vel_safe  Twist safe output topic
measurements_topic      str    /detections    PoseArray output topic for raw detections
tracks_topic            str    /people_tracks PeopleTrack output topic for tracked people
odom_topic              str    /odom          Odometry pose topic
laser_frame             str    base_scan      Laser sensor frame id (reference only)
odom_frame              str    odom           Odometry/world frame id (reference only)
dt                      float  0.1            KF time step (s); match to scan rate
max_misses              int    5              Frames before a track is deleted
distance_threshold      float  0.1            Segmentation gap (m)
leg_radius              float  0.10           Expected single-leg radius (m)
max_leg_width           float  0.25           Max leg-pair separation (m)
max_linear_speed        float  0.2            Forward speed cap (m/s)
max_angular_speed       float  1.0            Rotation rate cap (rad/s)
obstacle_radius_scale   float  2.0            Uncertainty inflation factor k
"""
from __future__ import annotations

import math
from typing import Sequence

import rclpy
from rclpy.node import Node
from geometry_msgs.msg import Pose, PoseArray, PoseWithCovariance, Twist
from nav_msgs.msg import Odometry
from people_msgs.msg import PeopleTracks, PersonTrack
from sensor_msgs.msg import LaserScan

from .leg_detection import LegMeasurement, detect_legs
from .tracking import KalmanTracker, Track
from .controller import compute_velocity


class PeopleAvoidanceNode(Node):

    def __init__(self) -> None:
        super().__init__('people_avoidance_node')

        # ── Declare all tunable parameters ───────────────────────────────────
        self.declare_parameter('scan_topic',            '/scan')
        self.declare_parameter('cmd_vel_topic_nom',     '/cmd_vel_nom')
        self.declare_parameter('cmd_vel_topic_safe',    '/cmd_vel')
        self.declare_parameter('measurements_topic',    '/detections')
        self.declare_parameter('tracks_topic',          '/people_tracks')
        self.declare_parameter('odom_topic',            '/odom')
        self.declare_parameter('laser_frame',           'rplidar_link')
        self.declare_parameter('odom_frame',            'odom')
        self.declare_parameter('dt',                    0.1)
        self.declare_parameter('max_misses',            5)
        self.declare_parameter('distance_threshold',    0.1)
        self.declare_parameter('leg_radius',            0.10)
        self.declare_parameter('max_leg_width',         0.25)
        self.declare_parameter('max_linear_speed',      0.2)
        self.declare_parameter('max_angular_speed',     1.0)
        self.declare_parameter('obstacle_radius_scale', 2.0)

        p = self._params()

        # ── Kalman tracker (shared state across scans) ────────────────────────
        self.tracker = KalmanTracker(
            dt=p['dt'],
            max_misses=p['max_misses'],
        )

        # ── Latest robot pose — updated from /odom, consumed by safety filter ─
        self._robot_x:     float = 0.0
        self._robot_y:     float = 0.0
        self._robot_theta: float = 0.0
        self._latest_tracks: list[Track] = []

        # ── Subscriptions ─────────────────────────────────────────────────────
        self.create_subscription(LaserScan, p['scan_topic'], self._scan_cb, 10)
        self.create_subscription(Twist, p['cmd_vel_topic_nom'], self._cmd_vel_cb, 10)
        self.create_subscription(Odometry, p['odom_topic'], self._odom_cb, 10)

        # ── Publisher ─────────────────────────────────────────────────────────
        self._cmd_pub = self.create_publisher(Twist, p['cmd_vel_topic_safe'], 10)
        self._measurements_pub = self.create_publisher(
            PoseArray,
            p['measurements_topic'],
            10,
        )
        self._tracks_pub = self.create_publisher(PeopleTracks, p['tracks_topic'], 10)

        self.get_logger().info(
            f"PeopleAvoidanceNode ready — "
            f"listening on '{p['scan_topic']}' and '{p['cmd_vel_topic_nom']}', "
            f"publishing to '{p['cmd_vel_topic_safe']}'"
        )

    # ── Callbacks ─────────────────────────────────────────────────────────────

    def _odom_cb(self, msg: Odometry) -> None:
        """Cache the latest robot pose from odometry."""
        self._robot_x = msg.pose.pose.position.x
        self._robot_y = msg.pose.pose.position.y
        self._robot_theta = _yaw_from_quaternion(
            msg.pose.pose.orientation.x,
            msg.pose.pose.orientation.y,
            msg.pose.pose.orientation.z,
            msg.pose.pose.orientation.w,
        )

    def _scan_cb(self, scan: LaserScan) -> None:
        """Detection and tracking callback — fires on every incoming LaserScan."""
        p = self._params()

        # ── Stage 1: leg detection ────────────────────────────────────────────
        measurements = detect_legs(
            scan,
            distance_threshold=p['distance_threshold'],
            leg_radius=p['leg_radius'],
            max_leg_width=p['max_leg_width'],
        )
        self._publish_measurements(measurements, scan)

        # ── Stage 2: Kalman tracking ──────────────────────────────────────────
        self.tracker.update(measurements)
        self._latest_tracks = list(self.tracker.get_tracks())
        self._publish_tracks(self._latest_tracks, scan)

        self.get_logger().debug(
            f"{len(measurements)} detections  {len(self._latest_tracks)} tracks"
        )

    def _cmd_vel_cb(self, nominal_cmd: Twist) -> None:
        """Safety-filter callback — fires on every incoming nominal Twist."""
        p = self._params()

        cmd = compute_velocity(
            self._latest_tracks,
            v_nom=nominal_cmd.linear.x,
            w_nom=nominal_cmd.angular.z,
            robot_x=self._robot_x,
            robot_y=self._robot_y,
            robot_theta=self._robot_theta,
            max_linear_speed=p['max_linear_speed'],
            max_angular_speed=p['max_angular_speed'],
            obstacle_radius_scale=p['obstacle_radius_scale'],
        )

        self._cmd_pub.publish(cmd)

        self.get_logger().debug(
            f"{len(self._latest_tracks)} tracks  "
            f"nominal v={nominal_cmd.linear.x:.2f} m/s  "
            f"ω={nominal_cmd.angular.z:.2f} rad/s  "
            f"→  v={cmd.linear.x:.2f} m/s  ω={cmd.angular.z:.2f} rad/s"
        )

    # ── Helper ────────────────────────────────────────────────────────────────

    def _publish_measurements(
        self,
        measurements: Sequence[LegMeasurement],
        scan: LaserScan,
    ) -> None:
        """Publish raw leg detections as a PoseArray in the laser frame."""
        poses = PoseArray()
        poses.header.stamp = scan.header.stamp
        poses.header.frame_id = scan.header.frame_id or self._params()['laser_frame']

        for measurement in measurements:
            pose = Pose()
            pose.position.x = measurement.x
            pose.position.y = measurement.y
            pose.position.z = 0.0
            pose.orientation.w = 1.0
            poses.poses.append(pose)

        self._measurements_pub.publish(poses)

    def _publish_tracks(self, tracks: Sequence[Track], scan: LaserScan) -> None:
        """Publish active tracks in the same frame as the source LaserScan."""
        msg = PeopleTracks()
        msg.header.stamp = scan.header.stamp
        msg.header.frame_id = scan.header.frame_id or self._params()['laser_frame']

        for track in tracks:
            person = PersonTrack()
            person.id = int(track.track_id)

            person.pose = PoseWithCovariance()
            person.pose.covariance = [0.0] * 36
            person.pose.pose.position.x = float(track.m[0])
            person.pose.pose.position.y = float(track.m[1])
            person.pose.pose.position.z = 0.0
            person.pose.pose.orientation.w = 1.0
            person.pose.covariance[0] = float(track.P[0, 0])
            person.pose.covariance[1] = float(track.P[0, 1])
            person.pose.covariance[6] = float(track.P[1, 0])
            person.pose.covariance[7] = float(track.P[1, 1])
            person.pose.covariance[35] = 0.0

            person.vel = PoseWithCovariance()
            person.vel.covariance = [0.0] * 36
            person.vel.pose.position.x = float(track.m[2])
            person.vel.pose.position.y = float(track.m[3])
            person.vel.pose.position.z = 0.0
            person.vel.pose.orientation.w = 1.0
            person.vel.covariance[0] = float(track.P[2, 2])
            person.vel.covariance[1] = float(track.P[2, 3])
            person.vel.covariance[6] = float(track.P[3, 2])
            person.vel.covariance[7] = float(track.P[3, 3])
            person.vel.covariance[35] = 0.0

            msg.tracks.append(person)

        self._tracks_pub.publish(msg)

    def _params(self) -> dict:
        return {
            'scan_topic':            self.get_parameter('scan_topic').value,
            'cmd_vel_topic_nom':     self.get_parameter('cmd_vel_topic_nom').value,
            'cmd_vel_topic_safe':    self.get_parameter('cmd_vel_topic_safe').value,
            'measurements_topic':    self.get_parameter('measurements_topic').value,
            'tracks_topic':          self.get_parameter('tracks_topic').value,
            'odom_topic':            self.get_parameter('odom_topic').value,
            'laser_frame':           self.get_parameter('laser_frame').value,
            'odom_frame':            self.get_parameter('odom_frame').value,
            'dt':                    self.get_parameter('dt').value,
            'max_misses':            self.get_parameter('max_misses').value,
            'distance_threshold':    self.get_parameter('distance_threshold').value,
            'leg_radius':            self.get_parameter('leg_radius').value,
            'max_leg_width':         self.get_parameter('max_leg_width').value,
            'max_linear_speed':      self.get_parameter('max_linear_speed').value,
            'max_angular_speed':     self.get_parameter('max_angular_speed').value,
            'obstacle_radius_scale': self.get_parameter('obstacle_radius_scale').value,
        }


# ---------------------------------------------------------------------------
# Utility
# ---------------------------------------------------------------------------

def _yaw_from_quaternion(qx: float, qy: float, qz: float, qw: float) -> float:
    """Extract yaw (rotation about Z) from a unit quaternion."""
    siny_cosp = 2.0 * (qw * qz + qx * qy)
    cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz)
    return math.atan2(siny_cosp, cosy_cosp)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = PeopleAvoidanceNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
