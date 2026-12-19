from typing import Any, Callable, Awaitable
from common.config import is_demo_faults_enabled


class DropResponseMiddleware:
    """ASGI middleware that intentionally breaks the HTTP response connection
    when DEMO_FAULTS=1 and either:
      - request has header `X-Debug-Drop-Response: true` (when `allow_request_header=True`), or
      - inner application marks response with `X-Internal-Drop-Ack: 1`.
    """

    def __init__(self, app: Callable[..., Awaitable[Any]], allow_request_header: bool = False):
        self.app = app
        self.allow_request_header = allow_request_header

    async def __call__(self, scope: dict[str, Any], receive: Callable, send: Callable):
        if scope["type"] != "http" or not is_demo_faults_enabled():
            await self.app(scope, receive, send)
            return

        drop_from_request = False
        if self.allow_request_header:
            for k, v in scope.get("headers", []):
                if k.lower() == b"x-debug-drop-response" and v.lower() == b"true":
                    drop_from_request = True
                    break

        buffered: list[dict[str, Any]] = []
        drop_from_response = False

        async def capture_send(message: dict[str, Any]):
            nonlocal drop_from_response
            if message["type"] == "http.response.start":
                for k, v in message.get("headers", []):
                    if k.lower() == b"x-internal-drop-ack" and v == b"1":
                        drop_from_response = True
                        break
            buffered.append(message)

        await self.app(scope, receive, capture_send)

        if drop_from_request or drop_from_response:
            # Announce a body length and abort before sending it so uvicorn
            # closes the TCP connection abruptly (client gets RemoteProtocolError).
            await send(
                {
                    "type": "http.response.start",
                    "status": 200,
                    "headers": [(b"content-length", b"1024")],
                }
            )
            raise RuntimeError("DEMO_FAULTS: intentional connection drop before response")

        for msg in buffered:
            await send(msg)
