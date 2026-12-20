"""Errors intentionally safe to report to local clients."""


class InferenceInputError(ValueError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


class BackendUnavailableError(RuntimeError):
    pass
