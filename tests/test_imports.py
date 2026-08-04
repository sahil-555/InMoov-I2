import importlib

PURE_MODULES = [
    "inmoov_grasp",
    "inmoov_grasp.common.handspec",
    "inmoov_grasp.common.jointstate",
    "inmoov_grasp.common.config",
    "inmoov_grasp.control.kinematics",
    "inmoov_grasp.control.servo_map",
    "inmoov_grasp.grasp.quality",
    "inmoov_grasp.hardware.serial_bridge",
]


def test_pure_modules_import_without_ml_stack():
    """These must import with stdlib only (no torch/mujoco/etc.)."""
    for name in PURE_MODULES:
        importlib.import_module(name)
