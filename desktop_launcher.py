"""Windows desktop entry point for the AI Strategy player build.

The game server is local-only and the Python runtime is bundled by PyInstaller.
All mutable player data is stored under %LOCALAPPDATA%\\AI Strategy.
"""
from __future__ import annotations

import logging
import os
import socket
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

APP_NAME = "AI Strategy"


def _local_data_dir() -> Path:
    base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
    path = Path(base) / APP_NAME
    path.mkdir(parents=True, exist_ok=True)
    return path


def _show_error(message: str) -> None:
    try:
        if os.name == "nt":
            import ctypes
            ctypes.windll.user32.MessageBoxW(None, message, APP_NAME, 0x10 | 0x0)
            return
    except Exception:
        pass
    sys.stderr.write(message + "\n")


def main() -> int:
    data_dir = _local_data_dir()
    log_dir = data_dir / "Logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        filename=log_dir / "app.log",
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        encoding="utf-8",
    )

    os.environ["AI_STRATEGY_DESKTOP"] = "1"
    os.environ["AI_STRATEGY_DATA_DIR"] = str(data_dir)
    os.environ.setdefault("PYWEBVIEW_GUI", "edgechromium")

    server = None
    server_thread = None
    listening_socket = None

    try:
        # Import only after setting the desktop/data environment variables.
        import uvicorn
        import webview
        import web_server

        listening_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        listening_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listening_socket.bind(("127.0.0.1", 0))
        listening_socket.listen(128)
        listening_socket.setblocking(False)
        port = int(listening_socket.getsockname()[1])
        url = f"http://127.0.0.1:{port}/?desktop=1"

        config = uvicorn.Config(
            web_server.app,
            host="127.0.0.1",
            port=port,
            log_level="warning",
            access_log=False,
            lifespan="on",
        )
        server = uvicorn.Server(config)
        server_thread = threading.Thread(
            target=server.run,
            kwargs={"sockets": [listening_socket]},
            name="AI-Strategy-LocalServer",
            daemon=True,
        )
        server_thread.start()

        ready = False
        deadline = time.monotonic() + 25.0
        while time.monotonic() < deadline:
            if not server_thread.is_alive():
                raise RuntimeError("Локальний ігровий сервер несподівано завершився.")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/healthz", timeout=1.0) as response:
                    if response.status == 200:
                        ready = True
                        break
            except (urllib.error.URLError, TimeoutError, OSError):
                time.sleep(0.2)
        if not ready:
            raise RuntimeError("Не вдалося запустити ігровий рушій. Перегляньте журнал Logs\\app.log.")

        webview.create_window(
            APP_NAME,
            url,
            width=1440,
            height=920,
            min_size=(1024, 700),
            background_color="#101820",
            text_select=False,
        )
        # WebView2 is installed by the setup package when it is not present.
        webview.start(gui="edgechromium", debug=False, storage_path=str(data_dir / "WebView2"))
        return 0

    except Exception as exc:
        logging.exception("Desktop application failed to start")
        _show_error(
            "Не вдалося запустити AI Strategy.\n\n"
            f"Причина: {exc}\n\n"
            f"Журнал помилки: {log_dir / 'app.log'}\n\n"
            "Перевірте, чи встановлено Microsoft Edge WebView2 Runtime. "
            "Інсталятор гри має встановити його автоматично."
        )
        return 1

    finally:
        try:
            from volunteer_trainer import GLOBAL_VOLUNTEER_TRAINER
            GLOBAL_VOLUNTEER_TRAINER.shutdown()
        except Exception:
            pass
        if server is not None:
            server.should_exit = True
        if listening_socket is not None:
            try:
                listening_socket.close()
            except OSError:
                pass
        if server_thread is not None and server_thread.is_alive():
            server_thread.join(timeout=5.0)


if __name__ == "__main__":
    raise SystemExit(main())
