"""Shared HTTP/TLS objects, built once per process."""
import ssl

# Building an SSL context is expensive (hundreds of ms to seconds on a slow
# machine), so it is created once at import time and reused by every client.
SSL_CONTEXT = ssl.create_default_context()