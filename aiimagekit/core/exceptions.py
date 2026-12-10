"""Library exceptions. Every error AIImageKit raises on purpose derives from ``AIImageKitError``.

Every class carries a stable class-level ``code`` (``<group>.<condition>``), registered in
``ERROR_CODES``. Limit violations derive from ``ResourceLimitError`` and carry the same four
fields everywhere: ``limit_name``, ``limit_value``, ``observed_value`` (``None`` when the
decoder did not report it) and ``unit``. Errors survive a pickle round-trip, fields included.
Messages never contain pixel data or metadata values.
"""

from __future__ import annotations

from typing import Any, ClassVar


class AIImageKitError(Exception):
    """Base class of all library errors."""

    code: ClassVar[str] = "error"

    def __reduce__(self) -> tuple[Any, ...]:
        # Rebuild from the message, then restore keyword fields (process workers, multiprocessing).
        return (self.__class__, self.args, dict(self.__dict__))


class ImageLoadError(AIImageKitError):
    """The input could not be decoded as an image."""

    code: ClassVar[str] = "load.failed"


class UnsupportedFormatError(ImageLoadError):
    """The detected format is not on the allow-list."""

    code: ClassVar[str] = "load.unsupported_format"


class ResourceLimitError(AIImageKitError):
    """A configured resource limit was exceeded."""

    code: ClassVar[str] = "limit.exceeded"

    def __init__(
        self,
        message: str,
        *,
        limit_name: str = "",
        limit_value: int | float | None = None,
        observed_value: int | float | None = None,
        unit: str = "",
    ) -> None:
        super().__init__(message)
        self.limit_name = limit_name
        self.limit_value = limit_value
        self.observed_value = observed_value
        self.unit = unit


class ImageTooLargeError(ImageLoadError, ResourceLimitError):
    """The input breaks a byte, dimension, pixel-count or frame-count limit (incl. bombs)."""

    code: ClassVar[str] = "limit.image_too_large"


class InvalidImageError(AIImageKitError):
    """An in-memory array is not a usable image (wrong dtype, shape or empty)."""

    code: ClassVar[str] = "input.invalid_image"


class InvalidParameterError(AIImageKitError, ValueError):
    """A parameter is outside its valid range."""

    code: ClassVar[str] = "input.invalid_parameter"


class DetectionError(AIImageKitError):
    """A detector could not produce a result where one was required."""

    code: ClassVar[str] = "detection.failed"


class ApprovalRequiredError(AIImageKitError):
    """A gated capability was called without a person's approval (``aiimagekit.capabilities``):
    it reads a whole folder of images or writes files."""

    code: ClassVar[str] = "capability.approval_required"


#: code -> exception class, for every error the library defines.
ERROR_CODES: dict[str, type[AIImageKitError]] = {
    cls.code: cls
    for cls in (
        AIImageKitError,
        ImageLoadError,
        UnsupportedFormatError,
        ResourceLimitError,
        ImageTooLargeError,
        InvalidImageError,
        InvalidParameterError,
        DetectionError,
        ApprovalRequiredError,
    )
}
