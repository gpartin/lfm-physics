import numpy as np

import lfm

continuity_terms = {
    "residual": np.zeros(8),
    "reference": np.ones(8),
}
evaluation = lfm.evaluate_derivation("LIM-V37-CONT", continuity_terms)
print(evaluation.spec.scope)
print(evaluation.report)
