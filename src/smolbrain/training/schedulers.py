"""``slow_down_over_time``: big steps at the start, small steps at the end.

Early on, the brain is far from good, and big steps get it closer fast. Near the
end, big steps would keep jumping over the best spot. So the step size follows
a gentle curve from its starting value down to almost 0 (a *cosine schedule*).
"""

from __future__ import annotations

import math

__all__ = ["slowed_down_step"]


def slowed_down_step(start: float, round_number: int, rounds: int) -> float:
    """The step size for ``round_number`` (counting from 0) out of ``rounds``."""
    progress = round_number / max(rounds, 1)
    return start * 0.5 * (1 + math.cos(math.pi * progress))
