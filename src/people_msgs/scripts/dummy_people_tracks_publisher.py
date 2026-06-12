#!/usr/bin/env python3
import math
import random

import rclpy
from geometry_msgs.msg import PoseWithCovariance
from people_msgs.msg import PeopleTracks, PersonTrack
from rclpy.node import Node


class DummyPeopleTracksPublisher(Node):
    def __init__(self):
        super().__init__('dummy_people_tracks_publisher')
        self.declare_parameter('topic', '/people_tracks')
        self.declare_parameter('radius', 2.0)
        self.declare_parameter('angular_speed', 0.35)
        self.declare_parameter('publish_rate', 20.0)

        self._topic = self.get_parameter('topic').value
        self._radius = float(self.get_parameter('radius').value)
        self._angular_speed = float(self.get_parameter('angular_speed').value)
        publish_rate = float(self.get_parameter('publish_rate').value)

        self._publisher = self.create_publisher(PeopleTracks, self._topic, 10)
        self._start_time = self.get_clock().now()
        self._rng = random.Random(7)
        self.create_timer(1.0 / publish_rate, self._publish_tracks)

        self.get_logger().info(f"Publishing dummy PeopleTracks on '{self._topic}'")

    def _publish_tracks(self):
        elapsed = (self.get_clock().now() - self._start_time).nanoseconds * 1.0e-9
        msg = PeopleTracks()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'map'

        for person_id in range(4):
            angle = elapsed * self._angular_speed + person_id * math.tau / 4.0
            tangent_yaw = angle + math.pi / 2.0

            track = PersonTrack()
            track.id = person_id
            track.pose = PoseWithCovariance()
            track.pose.pose.position.x = self._radius * math.cos(angle)
            track.pose.pose.position.y = self._radius * math.sin(angle)
            track.pose.pose.position.z = 0.0
            track.pose.pose.orientation.z = math.sin(tangent_yaw * 0.5)
            track.pose.pose.orientation.w = math.cos(tangent_yaw * 0.5)
            track.pose.covariance = self._xy_covariance()

            speed = self._radius * self._angular_speed
            track.vel = PoseWithCovariance()
            track.vel.pose.position.x = speed * math.cos(tangent_yaw)
            track.vel.pose.position.y = speed * math.sin(tangent_yaw)
            track.vel.pose.position.z = 0.0
            track.vel.pose.orientation.z = math.sin(tangent_yaw * 0.5)
            track.vel.pose.orientation.w = math.cos(tangent_yaw * 0.5)
            track.vel.covariance = [0.0] * 36

            msg.tracks.append(track)

        self._publisher.publish(msg)

    def _xy_covariance(self):
        sigma_a = self._rng.uniform(0.08, 0.35)
        sigma_b = self._rng.uniform(0.08, 0.25)
        angle = self._rng.uniform(0.0, math.pi)
        ca = math.cos(angle)
        sa = math.sin(angle)
        var_a = sigma_a * sigma_a
        var_b = sigma_b * sigma_b

        xx = ca * ca * var_a + sa * sa * var_b
        yy = sa * sa * var_a + ca * ca * var_b
        xy = ca * sa * (var_a - var_b)

        covariance = [0.0] * 36
        covariance[0] = xx
        covariance[1] = xy
        covariance[6] = xy
        covariance[7] = yy
        covariance[35] = 0.0
        return covariance


def main(args=None):
    rclpy.init(args=args)
    node = DummyPeopleTracksPublisher()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
