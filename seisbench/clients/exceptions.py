"""Exceptions for seisbench.clients."""


class PickClientException(Exception):
    """Base exception for all PickClient errors."""


class PickClientConnectionError(PickClientException):
    """Raised when the S3 endpoint is unreachable or the catalog is not found."""


class PickClientNotFoundError(PickClientException):
    """Raised when a requested resource does not exist in the catalog."""


class PickClientTimeoutError(PickClientException):
    """Raised when a request to S3 times out."""
