"""
Middleware — sits between the user and the API to add extra functionality.

Rate Limiting:
  Prevents any single user (IP address) from making too many requests.
  This protects the system from being overwhelmed.

CORS:
  Allows the API to be called from web browsers on different domains.

Logging:
  Logs each request so we can monitor what's happening.
"""

import logging
import time
from collections import defaultdict

from fastapi import Request, Response
from starlette.middleware.base import BaseHTTPMiddleware

from app.config import settings

logger = logging.getLogger(__name__)


class RateLimitMiddleware(BaseHTTPMiddleware):
    """
    Simple in-memory rate limiter.
    Limits each IP address to a certain number of requests per minute.

    For production, you'd want to use Redis-based rate limiting for
    multi-server deployments. This works great for single-server setups.
    """

    def __init__(self, app, max_requests_per_minute: int = None):
        super().__init__(app)
        self.max_rpm = max_requests_per_minute or settings.RATE_LIMIT_PER_MINUTE
        # Track requests per IP: { "ip": [timestamp1, timestamp2, ...] }
        self._requests: dict[str, list[float]] = defaultdict(list)

    async def dispatch(self, request: Request, call_next):
        # Get client IP
        client_ip = request.client.host if request.client else "unknown"

        # Skip rate limiting for health checks
        if request.url.path in ("/health", "/docs", "/openapi.json", "/redoc"):
            return await call_next(request)

        # Clean old timestamps (older than 60 seconds)
        now = time.time()
        self._requests[client_ip] = [
            t for t in self._requests[client_ip] if now - t < 60
        ]

        # Check if over the limit
        if len(self._requests[client_ip]) >= self.max_rpm:
            logger.warning(f"Rate limit exceeded for {client_ip}")
            return Response(
                content='{"error": "Rate limit exceeded. Please wait a moment and try again."}',
                status_code=429,
                media_type="application/json",
                headers={"Retry-After": "60"},
            )

        # Record this request
        self._requests[client_ip].append(now)

        # Process the request
        return await call_next(request)


class RequestLoggingMiddleware(BaseHTTPMiddleware):
    """
    Logs each request with timing information.
    Helpful for monitoring and debugging.
    """

    async def dispatch(self, request: Request, call_next):
        start_time = time.time()

        # Process request
        response = await call_next(request)

        # Calculate processing time
        duration_ms = (time.time() - start_time) * 1000

        # Log the request
        logger.info(
            f"{request.method} {request.url.path} "
            f"-> {response.status_code} ({duration_ms:.1f}ms)"
        )

        # Add timing header to response
        response.headers["X-Processing-Time-Ms"] = f"{duration_ms:.1f}"

        return response
