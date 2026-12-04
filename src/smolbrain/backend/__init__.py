"""Where the math actually happens.

The rest of smolbrain never calls NumPy directly: it goes through a backend.
Today there is one (NumPy). Later, a C backend can replace it without touching
anything above."""
