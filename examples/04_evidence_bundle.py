import dataclasses
import tempfile
from pathlib import Path

import lfm

pattern = lfm.klein_gordon_mode(12, (1, 0, 0))
evaluation = lfm.evaluate_derivation(pattern.equation_id, pattern)
root = Path(tempfile.mkdtemp()) / "kg-evidence"
lfm.write_evidence_bundle(
    root,
    derivation=dataclasses.asdict(evaluation.spec),
    configuration={"dt": pattern.dt, "shape": pattern.shape},
    results=dataclasses.asdict(evaluation.report),
    arrays={"psi": pattern.psi, "chi": pattern.chi},
)
print(root, lfm.verify_evidence_bundle(root))
