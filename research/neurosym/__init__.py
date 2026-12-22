"""B6 moved to `vidimus.neurosym` so installed consumers can reach it.

This package re-exports from there. It is a shim, not a copy: there is one
implementation, and the research suite exercises the same code the sidecar
imports. Keeping a second copy here is how two numeric checks diverged in B4
and B8, and the same mistake is not worth repeating in the solver.
"""

from vidimus.neurosym import *  # noqa: F401,F403
from vidimus.neurosym import core  # noqa: F401
from vidimus.neurosym.core import *  # noqa: F401,F403
