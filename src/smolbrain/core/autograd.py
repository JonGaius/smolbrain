"""Autograd: figuring out who to blame.

Records every operation in a graph, then walks it backwards to compute gradients
(``loss.find_who_to_blame()``). Also home of ``no_blame()``."""
