"""Standalone drift-overlay window.

Runs a second rviz2 with `trike_drift.rviz` showing only the SLAM path,
the GPS path and the per-pose drift arrows. The main SLAM stack is
expected to be running already.
"""
import os

from launch import LaunchDescription
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory


def _rviz_env() -> dict:
    """Same env-sanitisation as trike_slam.launch.py: keep the project venv
    out of LD_LIBRARY_PATH / PYTHONPATH so the system NVIDIA libGL loads.
    Override path via TRIKE_VENV env var.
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

    return {
        'QT_QPA_PLATFORM': 'xcb',
        'PATH': strip('PATH') or '/usr/local/bin:/usr/bin:/bin',
        'LD_LIBRARY_PATH': strip('LD_LIBRARY_PATH'),
        'PYTHONPATH': strip('PYTHONPATH'),
        'OGRE_RTT_MODE': 'Copy',
    }


def generate_launch_description():
    bringup_share = get_package_share_directory('trike_bringup')
    cfg = os.path.join(bringup_share, 'config', 'trike_drift.rviz')

    return LaunchDescription([
        Node(
            package='rviz2',
            executable='rviz2',
            name='rviz2_drift',
            arguments=['-d', cfg],
            additional_env=_rviz_env(),
            output='log',
        ),
    ])
