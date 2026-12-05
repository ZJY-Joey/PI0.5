"""Read-only Dynamixel Protocol 2 position queries for the USB leader."""

import fcntl
import os
import select
import termios
import time
import tty
from contextlib import contextmanager

DEFAULT_SERIAL_PORT = "/dev/serial/by-id/usb-FTDI_USB__-__Serial_Converter_FTALS8SA-if00-port0"
HEADER = bytes.fromhex("ff ff fd 00")


def packet_crc(data: bytes) -> int:
    crc = 0
    for byte in data:
        crc ^= byte << 8
        for _ in range(8):
            crc = ((crc << 1) ^ (0x8005 if crc & 0x8000 else 0)) & 0xFFFF
    return crc


@contextmanager
def leader_port(path: str):
    fd = os.open(path, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
    try:
        fcntl.ioctl(fd, termios.TIOCEXCL)
        original = None
        try:
            original = termios.tcgetattr(fd)
            tty.setraw(fd)
            settings = termios.tcgetattr(fd)
            settings[2] = (settings[2] | termios.CLOCAL | termios.CREAD) & ~termios.CRTSCTS
            settings[4] = settings[5] = termios.B57600
            termios.tcsetattr(fd, termios.TCSANOW, settings)
            yield fd
        finally:
            try:
                if original is not None:
                    termios.tcsetattr(fd, termios.TCSANOW, original)
            finally:
                fcntl.ioctl(fd, termios.TIOCNXCL)
    finally:
        os.close(fd)


def read_position(fd: int, servo_id: int) -> int:
    header = HEADER + bytes([servo_id])
    body = header + bytes.fromhex("07 00 02 84 00 04 00")
    request = body + packet_crc(body).to_bytes(2, "little")
    return _position_replies(fd, request, [servo_id])[0]


def read_all_positions(fd: int) -> list[int]:
    """Protocol 2.0 Sync Read of Present Position from IDs 1 through 7."""
    ids = list(range(1, 8))
    params = bytes.fromhex("84 00 04 00") + bytes(ids)
    body = HEADER + bytes([0xFE]) + (len(params) + 3).to_bytes(2, "little") + b"\x82" + params
    return _position_replies(fd, body + packet_crc(body).to_bytes(2, "little"), ids)


def _position_replies(fd: int, request: bytes, ids: list[int]) -> list[int]:
    termios.tcflush(fd, termios.TCIFLUSH)
    if os.write(fd, request) != len(request):
        raise OSError("incomplete serial request")
    deadline = time.monotonic() + 0.1
    buffer = b""
    replies = {}
    while (remaining := deadline - time.monotonic()) > 0 and select.select([fd], [], [], remaining)[0]:
        data = os.read(fd, 256)
        if not data:
            raise OSError("leader serial port disconnected")
        buffer += data
        while (offset := buffer.find(HEADER)) >= 0:
            buffer = buffer[offset:]
            if len(buffer) < 7:
                break
            packet_length = 7 + int.from_bytes(buffer[5:7], "little")
            if packet_length not in (15, 16):
                buffer = buffer[1:]
                continue
            if len(buffer) < packet_length:
                break
            packet, buffer = buffer[:packet_length], buffer[packet_length:]
            motor = packet[4]
            if (
                motor not in ids
                or packet[7] != 0x55
                or packet_crc(packet[:-2]) != int.from_bytes(packet[-2:], "little")
            ):
                continue
            if packet[8]:
                raise RuntimeError(f"servo ID {motor} reports error 0x{packet[8]:02x}")
            position = packet[9:-2].replace(b"\xff\xff\xfd\xfd", b"\xff\xff\xfd")
            if len(position) == 4:
                replies[motor] = int.from_bytes(position, "little", signed=True)
                if len(replies) == len(ids):
                    return [replies[i] for i in ids]
    missing = ", ".join(str(i) for i in ids if i not in replies)
    raise TimeoutError(f"no valid position reply from servo ID {missing}")
