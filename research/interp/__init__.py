"""B7 -- mechanistic interpretability.

Three questions, each with the control that makes its answer mean something:

  probes.py    Is a property linearly decodable from the residual stream?
               Controls: shuffled labels, an untrained model, and a report of
               n against d, because a linear probe separates arbitrary labels
               whenever n <= d + 1.

  ablation.py  Does a component matter for the model's output?
               Controls: mean ablation as well as zero, and the same ablation
               applied to components the hypothesis does not implicate.

  patching.py  Does a component carry the information causally?
               Control: patching positions and layers the hypothesis says are
               irrelevant, which must move the metric far less.

None of this says a circuit was found. A probe that reads a property says the
property is present in the representation, not that the model uses it; only
ablation and patching speak to use, and only for the inputs tested.
"""

from research.interp.probes import (ActivationCollector, ProbeResult,
                                    collect_residual_stream, probe_layer,
                                    probe_sweep, separability_warning)
from research.interp.ablation import (AblationResult, ablate_component,
                                      ablation_sweep)
from research.interp.patching import PatchResult, patch_residual, patching_sweep

__all__ = ["ActivationCollector", "ProbeResult", "collect_residual_stream",
           "probe_layer", "probe_sweep", "separability_warning",
           "AblationResult", "ablate_component", "ablation_sweep",
           "PatchResult", "patch_residual", "patching_sweep"]
