"""Number types.

Every ``Numbers`` stores its values with one number type. smolbrain uses 32-bit
floats by default: precise enough for deep learning, and half the memory of the
64-bit floats Python uses.

Smaller types (16-bit floats, 8-bit integers) arrive with chapter 9, "Doing more
with less".
"""

__all__ = ["DEFAULT_DTYPE"]

#: The number type used when none is given.
DEFAULT_DTYPE = "float32"
