"""Compatibility shim: B6's solver now lives at `vidimus.neurosym.core`.

Kept so that code importing `research.neurosym.core` keeps working after the
move. It re-exports; it does not copy. Two copies of a solver is how two
numeric checks diverged between B4 and B8, and the same mistake is not worth
repeating here.
"""

from vidimus.neurosym.core import *  # noqa: F401,F403
from vidimus.neurosym.core import (Clause, Literal, Modality,  # noqa: F401
                                   NumericConstraint, Reasoning, Rule, Spec,
                                   Verdict, brute_force, evaluate, extract,
                                   solve)
