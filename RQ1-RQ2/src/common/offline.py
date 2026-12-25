"""Makes sure that offline reproduction stays offline.

``enforce_offline`` is the first call of every ``scripts/reproduce_*.py``. It removes API keys from the environment
of the process and replaces the functions that open network connections, so that any attempt stops the program.
"""
from __future__ import annotations

import os
import re
import socket

KEY = re.compile(r"(_API_KEY|_TOKEN|_SECRET)$|^(OPENAI|ANTHROPIC)_", re.I)
LOCAL = {"127.0.0.1", "::1", "localhost"}


class NetworkBlocked(RuntimeError):
    pass


def enforce_offline() -> list[str]:
    """Block the network for this process. Returns the names (never the values) of the removed variables."""
    removed = sorted(k for k in os.environ if KEY.search(k))
    for k in removed:
        del os.environ[k]
    connect, connect_ex, resolve = socket.socket.connect, socket.socket.connect_ex, socket.getaddrinfo

    def check(address) -> None:
        if isinstance(address, tuple) and address[0] not in LOCAL:
            raise NetworkBlocked(f"offline mode: a connection to {address[0]} was blocked")

    def guarded_connect(self, address):
        check(address)
        return connect(self, address)

    def guarded_connect_ex(self, address):
        check(address)
        return connect_ex(self, address)

    def guarded_resolve(host, *args, **kwargs):
        check((host.decode() if isinstance(host, bytes) else host or "localhost",))
        return resolve(host, *args, **kwargs)

    socket.socket.connect, socket.socket.connect_ex, socket.getaddrinfo = guarded_connect, guarded_connect_ex, guarded_resolve
    return removed
