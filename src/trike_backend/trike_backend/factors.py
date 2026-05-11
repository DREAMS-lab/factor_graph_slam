"""GTSAM factor / symbol helpers."""
from __future__ import annotations
import numpy as np
import gtsam
from gtsam.symbol_shorthand import X, V, B, L


def symbol_pose(i: int):
    return X(i)


def symbol_vel(i: int):
    return V(i)


def symbol_bias(i: int):
    return B(i)


def symbol_landmark(track_id: int):
    return L(track_id)


def make_imu_params(g: float = 9.81) -> gtsam.PreintegrationParams:
    """IMU preintegration params suitable for a horizontal rover.

    Noise values are conservative defaults for an Ardupilot-class IMU at ~90 Hz.
    """
    p = gtsam.PreintegrationParams.MakeSharedU(g)
    accel_sigma = 0.1
    gyro_sigma = 0.01
    integration_sigma = 1e-4
    I3 = np.eye(3)
    p.setAccelerometerCovariance(accel_sigma ** 2 * I3)
    p.setGyroscopeCovariance(gyro_sigma ** 2 * I3)
    p.setIntegrationCovariance(integration_sigma ** 2 * I3)
    return p


def bearing_range_from_xyz(xyz: np.ndarray) -> tuple[gtsam.Unit3, float]:
    """Convert a body-frame Cartesian observation to (bearing Unit3, range)."""
    r = float(np.linalg.norm(xyz))
    if r < 1e-6:
        return gtsam.Unit3(gtsam.Point3(1.0, 0.0, 0.0)), 0.0
    return gtsam.Unit3(gtsam.Point3(*xyz)), r
