from inmoov_grasp.hardware.serial_bridge import SerialBridge


def test_dry_records_commands():
    b = SerialBridge(dry=True).connect()
    b.set_servo(3, 1500)
    assert b.sent == ["S 3 1500"]


def test_dry_context_manager():
    with SerialBridge(dry=True) as b:
        b.send("H")
    assert "H" in b.sent


def test_live_requires_port():
    import pytest
    b = SerialBridge(dry=False)
    with pytest.raises(ValueError):
        b.connect()
