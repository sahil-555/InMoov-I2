"""Serial bridge to the Arduino servo controller — the digital/physical switch.

`dry=True` (default) records commands without opening a port, so the entire
pipeline runs end-to-end with no hardware (`run_live.py --dry`). `dry=False`
opens the real serial port (pyserial imported lazily) and arms the servos
(`run_live.py --live`). The wire protocol matches firmware/arduino/servo_control.
"""
from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class SerialBridge:
    port: str | None = None
    baud: int = 115200
    dry: bool = True
    sent: list[str] = field(default_factory=list)
    _conn: object | None = None

    def connect(self) -> "SerialBridge":
        if self.dry:
            return self
        if not self.port:
            raise ValueError("live mode requires a serial port (e.g. COM3)")
        import serial  # lazy: only needed for real hardware

        self._conn = serial.Serial(self.port, self.baud, timeout=1)
        return self

    def send(self, command: str) -> None:
        line = command if command.endswith("\n") else command + "\n"
        self.sent.append(line.strip())
        if not self.dry:
            if self._conn is None:
                raise RuntimeError("send() before connect() in live mode")
            self._conn.write(line.encode("ascii"))

    def set_servo(self, channel: int, pwm_us: int) -> None:
        """Protocol: 'S <channel> <pwm_us>'."""
        self.send(f"S {int(channel)} {int(pwm_us)}")

    def query(self, command: str) -> str | None:
        """Send a command and read one reply line. Dry mode records the send and
        returns None (no hardware), so closed-loop code is safe to exercise dry."""
        self.send(command)
        if self.dry:
            return None
        if self._conn is None:
            raise RuntimeError("query() before connect() in live mode")
        return self._conn.readline().decode("ascii").strip()

    def read_hall(self) -> list[int] | None:
        """Read all SS49E Hall ADC values via the 'A' command (firmware reply
        'A v0 v1 ...'). Returns None in dry mode or on a malformed reply."""
        resp = self.query("A")
        if not resp or not resp.startswith("A"):
            return None
        try:
            return [int(p) for p in resp.split()[1:]]
        except ValueError:
            return None

    def close(self) -> None:
        if not self.dry and self._conn is not None:
            self._conn.close()
            self._conn = None

    def __enter__(self) -> "SerialBridge":
        return self.connect()

    def __exit__(self, *exc) -> None:
        self.close()
