"""Mask an individual workflow value using the core secret scope."""

from mobilerun.models.context import JSONValue
from mobilerun.utils.redaction import Redactor, mask_step_args, secret_scope


def mask_value(value: JSONValue, redactor: Redactor | None = None) -> JSONValue:
    """Mask matching values and keys before publishing workflow JSON."""
    with secret_scope(redactor=redactor):
        [masked] = mask_step_args({"": value}).values()
    return masked
