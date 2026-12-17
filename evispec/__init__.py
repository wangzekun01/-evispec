"""Fixed-answer evidence verification for scene-text VQA."""

from .specification import Specification, interpret
from .verifier import verify

__all__ = ["Specification", "interpret", "verify"]
