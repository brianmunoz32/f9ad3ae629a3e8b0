"""Interactive WebSocket client for manually probing the agent-puzzle challenge."""

from __future__ import annotations

import argparse
import asyncio
import json
import ssl
import sys
from datetime import datetime
from typing import Any

import websockets
from websockets.exceptions import ConnectionClosed

DEFAULT_URL = "wss://neonhealth.software/agent-puzzle/challenge"
QUIT_COMMANDS = frozenset({"/quit", "/exit"})


def _now() -> str:
    return datetime.now().strftime("%H:%M:%S")


def format_message(direction: str, data: str) -> str:
    try:
        body = json.dumps(json.loads(data), indent=2)
    except (json.JSONDecodeError, TypeError):
        body = data
    prefix = "<<" if direction == "in" else ">>"
    return f"[{_now()}] {prefix} {body}"


async def receive_loop(websocket: Any) -> None:
    async for message in websocket:
        print(format_message("in", message), flush=True)


async def send_loop(websocket: Any) -> None:
    loop = asyncio.get_event_loop()
    while True:
        line = await loop.run_in_executor(None, sys.stdin.readline)
        if not line:
            return
        text = line.rstrip("\n")
        if text.lower() in QUIT_COMMANDS:
            print("Disconnecting...")
            await websocket.close()
            return
        await websocket.send(text)
        print(format_message("out", text), flush=True)


async def connect(url: str, *, insecure: bool = False) -> None:
    ssl_context: ssl.SSLContext | bool
    if insecure:
        ssl_context = ssl.create_default_context()
        ssl_context.check_hostname = False
        ssl_context.verify_mode = ssl.CERT_NONE
    else:
        ssl_context = True

    print(f"Connecting to {url} ...")
    async with websockets.connect(url, ssl=ssl_context) as websocket:
        print("Connected. Type a message and press Enter to send. Type /quit to exit.\n")
        receive_task = asyncio.create_task(receive_loop(websocket))
        send_task = asyncio.create_task(send_loop(websocket))
        done, pending = await asyncio.wait(
            [receive_task, send_task],
            return_when=asyncio.FIRST_COMPLETED,
        )
        for task in pending:
            task.cancel()
        for task in done:
            exception = task.exception()
            if exception is not None and not isinstance(exception, ConnectionClosed):
                raise exception


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="WebSocket client for the agent-puzzle challenge")
    parser.add_argument(
        "--insecure",
        action="store_true",
        help="Skip TLS certificate verification (for self-signed certs)",
    )
    parser.add_argument(
        "--url",
        default=DEFAULT_URL,
        help=f"WebSocket URL (default: {DEFAULT_URL})",
    )
    return parser.parse_args()


def run() -> None:
    args = _parse_args()
    try:
        asyncio.run(connect(args.url, insecure=args.insecure))
    except KeyboardInterrupt:
        print("\nInterrupted.")
    except ConnectionClosed as e:
        print(f"\nConnection closed: {e}")
    except Exception as e:
        print(f"\nError: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    run()
