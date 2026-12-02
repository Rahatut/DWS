from dwsrun.backends.base import Backend, Decode, Gen  # noqa: F401  (re-exported)

BACKENDS = ("hf", "openai", "mock")


def make_backend(spec: dict) -> Backend:
    kind = spec.get("backend", "hf")
    if kind == "mock":
        from dwsrun.backends.mock import MockBackend
        return MockBackend(spec)
    if kind == "openai":
        from dwsrun.backends.openai_compat import OpenAICompatBackend
        return OpenAICompatBackend(spec)
    if kind == "hf":
        from dwsrun.backends.hf import HFBackend
        return HFBackend(spec)
    raise ValueError(f"unknown backend {kind!r}; choose from {BACKENDS}")
