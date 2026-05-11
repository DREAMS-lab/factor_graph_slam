"""Bring up the trike multimodal SLAM stack.

Static TFs from extrinsics.yaml + the three nodes (lidar_odom, semantic, backend).
RViz is optional via launch arg.
"""
import os
import yaml

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory


def _rviz_env() -> dict:
    """Build a clean env for rviz2: force X11 backend and strip the project
    venv from PATH/LD_LIBRARY_PATH/PYTHONPATH so cu13 / cu12 NVIDIA wheels
    in the venv don't shadow the system NVIDIA driver during Ogre GL init.

    Venv location: TRIKE_VENV env var, falling back to <ws>/.venv where
    <ws> is the parent of this launch file's source tree.
    """
    here = os.path.dirname(os.path.realpath(__file__))
    default_venv = os.path.normpath(os.path.join(here, '..', '..', '..', '..', '.venv'))
    venv = os.environ.get('TRIKE_VENV', default_venv)

    def strip(varname: str) -> str:
        v = os.environ.get(varname, '')
        if not v:
            return v
        parts = [p for p in v.split(':') if p and not p.startswith(venv)]
        return ':'.join(parts)

    env = {
        'QT_QPA_PLATFORM': 'xcb',
        'PATH': strip('PATH') or '/usr/local/bin:/usr/bin:/bin',
        'LD_LIBRARY_PATH': strip('LD_LIBRARY_PATH'),
        'PYTHONPATH': strip('PYTHONPATH'),
        # Make sure rviz2 doesn't accidentally pull torch's cuDNN.
        'OGRE_RTT_MODE': 'Copy',
    }
    return env


def make_static_tf(parent: str, child: str, t):
    tx, ty, tz, qx, qy, qz, qw = t
    return Node(
        package='tf2_ros',
        executable='static_transform_publisher',
        name=f'static_tf_{parent}_to_{child}',
        arguments=[
            str(tx), str(ty), str(tz),
            str(qx), str(qy), str(qz), str(qw),
            parent, child,
        ],
    )


def generate_launch_description():
    bringup_share = get_package_share_directory('trike_bringup')
    extr_path = os.path.join(bringup_share, 'config', 'extrinsics.yaml')
    # User-saved layout takes priority over the bare default rviz.rviz.
    _trike_cfg = os.path.join(bringup_share, 'config', 'trike.rviz')
    _bare_cfg = os.path.join(bringup_share, 'config', 'rviz.rviz')
    rviz_cfg = _trike_cfg if os.path.exists(_trike_cfg) else _bare_cfg

    with open(extr_path, 'r') as f:
        extr = yaml.safe_load(f) or {}
    frames = (extr or {}).get('frames', {})

    # NOTE: `map → odom` is now broadcast dynamically by `backend_node` so
    # the SLAM-corrected pose chain feeds the occupancy mapper. We must NOT
    # publish a static identity here or the two will fight in tf2.
    tfs = []
    if 'base_link_to_velodyne' in frames:
        tfs.append(make_static_tf('base_link', 'velodyne',
                                  frames['base_link_to_velodyne']))
    if 'base_link_to_stereo_left' in frames:
        tfs.append(make_static_tf('base_link', 'stereo_left',
                                  frames['base_link_to_stereo_left']))

    use_rviz = LaunchConfiguration('use_rviz')
    use_landmarks = LaunchConfiguration('use_landmarks')
    use_imu = LaunchConfiguration('use_imu')

    nodes = [
        Node(
            package='trike_lidar_odom',
            executable='lidar_odom_node',
            name='lidar_odom_node',
            output='screen',
        ),
        Node(
            package='trike_semantic',
            executable='semantic_node',
            name='semantic_node',
            output='screen',
            parameters=[{
                'confidence': 0.10,
                'infer_every_n': 1,
                'imgsz': 1280,
                'half': True,
            }],
        ),
        Node(
            package='trike_backend',
            executable='backend_node',
            name='backend_node',
            output='screen',
            parameters=[{
                'use_landmarks': use_landmarks,
                'use_imu': use_imu,
            }],
        ),
        Node(
            package='trike_backend',
            executable='viz_node',
            name='viz_node',
            output='screen',
        ),
        Node(
            package='trike_backend',
            executable='occupancy_node',
            name='occupancy_node',
            output='screen',
        ),
        Node(
            package='trike_backend',
            executable='drift_eval_node',
            name='drift_eval_node',
            output='screen',
        ),
    ]

    from launch.conditions import IfCondition
    rviz_node = Node(
        package='rviz2',
        executable='rviz2',
        name='rviz2',
        arguments=['-d', rviz_cfg],
        # Sanitise env: strip the trike_ws venv off LD/PYTHON/PATH so the
        # NVIDIA driver libGL can load cleanly (cu12 wheels in the venv
        # otherwise shadow it and Ogre segfaults during GL init).
        additional_env=_rviz_env(),
        condition=IfCondition(use_rviz),
        output='log',
    )

    return LaunchDescription([
        DeclareLaunchArgument('use_rviz', default_value='true'),
        DeclareLaunchArgument('use_landmarks', default_value='true'),
        DeclareLaunchArgument('use_imu', default_value='true'),
        *tfs,
        *nodes,
        rviz_node,
    ])
