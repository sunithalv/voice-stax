"""Transport-neutral, cached, de-duplicated provider key validation."""
import asyncio
import hashlib
import time

from voicestax.utils.logger import logger

_TTL_SECONDS = 3600.0
_ok_until: dict[str, float] = {}
_inflight: dict[str, asyncio.Task] = {}

def friendly_reason(reason: str) -> str:
    r = reason.lower()
    if any(s in r for s in ("timeout", "timed out", "connect", "could not reach")):
        return "service unreachable"
    if any(s in r for s in ("401", "403", "invalid_api_key", "invalid api key",
                            "unauthorized", "authentication", "invalid or missing")):
        return "invalid API key"
    return "validation failed"

class ProviderValidationError(Exception):
    def __init__(self, label: str, reason: str):
        super().__init__(f"{label} provider validation failed: {reason}")
        self.label = label
        self.reason = reason
        self.user_message = f"{label}: {friendly_reason(reason)}"

async def ensure_valid(provider, label: str, api_key: str) -> None:
    fn = getattr(provider, "validate_api_key", None)
    if not callable(fn):
        return  # custom/optional provider with nothing to validate

    key = f"{label}:{hashlib.sha256((api_key or '').encode()).hexdigest()[:16]}"
    if _ok_until.get(key, 0.0) > time.monotonic():
        return

    task = _inflight.get(key)
    if task is None or task.done():
        async def _run():
            t0 = time.perf_counter()
            loop = asyncio.get_running_loop()
            try:
                ok = await loop.run_in_executor(None, fn)
            except Exception as e:
                raise ProviderValidationError(label, str(e)) from e
            if ok is False:
                raise ProviderValidationError(label, "invalid or missing API key")
            _ok_until[key] = time.monotonic() + _TTL_SECONDS
            logger.info("[%s] API key validated in %.0f ms", label,
                        (time.perf_counter() - t0) * 1000)

        task = asyncio.create_task(_run())
        _inflight[key] = task

        def _done(t, k=key):
            if _inflight.get(k) is t:
                _inflight.pop(k, None)
            if not t.cancelled():
                t.exception()  # mark retrieved
        task.add_done_callback(_done)

    await asyncio.shield(task)


async def ensure_all_valid(items) -> None:
    """items: iterable of (provider, label, api_key). Runs in parallel."""
    results = await asyncio.gather(
        *(ensure_valid(p, label, key) for p, label, key in items),
        return_exceptions=True,
    )
    errors = [r for r in results if isinstance(r, ProviderValidationError)]
    if len(errors) == 1:
        raise errors[0]
    if errors:
        agg = ProviderValidationError(
            " / ".join(e.label for e in errors),
            "; ".join(f"{e.label}: {e.reason}" for e in errors),
        )
        agg.user_message = "; ".join(e.user_message for e in errors)
        raise agg
    for r in results:
        if isinstance(r, Exception):
            raise r