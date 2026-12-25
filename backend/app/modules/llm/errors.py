class LLMError(Exception):
    """Base class. Messages are safe to show to the user and never contain prompt text."""


class ConfigError(LLMError):
    pass


class UnknownRoleError(LLMError):
    pass


class ProviderUnavailable(LLMError):
    """Cannot reach the runtime (not running, wrong port)."""


class ModelNotFound(LLMError):
    """The runtime is up but the model is not installed."""


class ProviderTimeout(LLMError):
    pass


class ProviderBusy(LLMError):
    """Another generation is already running (CPU inference is one-at-a-time)."""


class ProviderRequestError(LLMError):
    """The runtime rejected the request (HTTP 4xx other than 404)."""


class ProviderProtocolError(LLMError):
    """Malformed, truncated or unexpected response from the runtime."""
