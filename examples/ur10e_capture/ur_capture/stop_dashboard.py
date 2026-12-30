"""Stop the UR program before starting a capture backend."""

import socket
import sys
import time

DASHBOARD_PORT = 29999
TIMEOUT = 3.0
POLL_INTERVAL = 0.2


def stop_program(host: str) -> None:
    with socket.create_connection((host, DASHBOARD_PORT), timeout=TIMEOUT) as sock, sock.makefile("rb") as stream:
        banner = stream.readline(1024)
        if not banner.startswith(b"Connected: Universal Robots Dashboard Server"):
            raise RuntimeError(f"无法识别 Dashboard 欢迎信息 {banner!r}")
        sock.sendall(b"stop\n")
        reply = stream.readline(1024).decode(errors="replace").strip()
        print(f"[UR Dashboard] {host}:{DASHBOARD_PORT} stop -> {reply}", flush=True)

        # An idle controller can reject stop. Check the execution state in both cases.
        deadline = time.monotonic() + TIMEOUT
        while (remaining := deadline - time.monotonic()) > 0:
            sock.settimeout(remaining)
            sock.sendall(b"running\n")
            state = stream.readline(1024).strip().lower()
            if state == b"program running: false":
                print("[UR Dashboard] Program running: false", flush=True)
                return
            if state != b"program running: true":
                raise RuntimeError(f"无法确认程序状态 {state!r}")
            time.sleep(POLL_INTERVAL)
        raise TimeoutError("等待 UR 程序停止超时")


if __name__ == "__main__":
    try:
        stop_program(sys.argv[1])
    except (OSError, RuntimeError) as exc:
        sys.exit(f"[UR Dashboard] {sys.argv[1]} 无法确认程序已停止。取消启动采集后端。{exc}")
