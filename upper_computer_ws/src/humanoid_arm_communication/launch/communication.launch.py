"""Launch file for the communication node (standalone, for hardware check)."""

from pathlib import Path

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    communication_share = Path(get_package_share_directory("humanoid_arm_communication"))
    config_path = communication_share / "config" / "communication.yaml"

    return LaunchDescription([
        Node(
            package="humanoid_arm_communication",
            executable="communication_node",
            name="communication_node",
            output="screen",
            parameters=[str(config_path)],
            emulate_tty=True,
        ),
    ])
