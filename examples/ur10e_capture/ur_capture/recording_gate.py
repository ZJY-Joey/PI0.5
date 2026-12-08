"""A local recorder holds one connection for the active part of one GELLO episode."""

import secrets
import socket
import time


class RecordingGate:
    def __init__(self) -> None:
        # Linux abstract sockets disappear when closed, including on process exit.
        self.name = "ur-capture-" + secrets.token_hex(16)
        self.listener = socket.socket(socket.AF_UNIX)
        self.listener.bind("\0" + self.name)
        self.listener.listen(1)
        self.listener.settimeout(0.0)
        self.peer: socket.socket | None = None
        self.enabled_since: float | None = None

    def poll(self, *, ready: bool) -> bool:
        """Return True once when the active recorder disconnects."""
        if self.listener is not None and ready:
            try:
                self.peer, _ = self.listener.accept()
            except BlockingIOError:
                return False
            self.listener.close()
            self.listener = None
            self.peer.settimeout(0.0)
            try:
                self.peer.sendall(b"1")
            except OSError:
                self.close()
                return False
            self.enabled_since = time.monotonic()
        if self.peer is None:
            return False
        try:
            self.peer.recv(1)
        except BlockingIOError:
            return False
        except ConnectionError:
            pass
        self.close()
        return True

    def close(self) -> None:
        for sock in (self.listener, self.peer):
            if sock is not None:
                sock.close()
        self.listener = self.peer = self.enabled_since = None


def start_following(name: str) -> socket.socket:
    sock = socket.socket(socket.AF_UNIX)
    try:
        sock.settimeout(1.0)
        sock.connect("\0" + name)
        if sock.recv(1) != b"1":
            raise RuntimeError("GELLO 后端没有确认开录")
        return sock
    except BaseException:
        sock.close()
        raise
