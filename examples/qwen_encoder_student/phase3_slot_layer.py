#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Phase 3: step B or the slot layer on Qwen vectors -- NOT IMPLEMENTED.

The proposal runs this phase only if step B or the slot layer was chosen
for MiniLM. #4478 has not chosen one ("Options for the mixing layer":
"None is chosen yet"), and both need #4478's tensor parameters (shape/2,
axis/2, tensor fitted/3; #4478 "Order of work" 3), which do not exist.
This entry point writes a `not_run` result with those pointers and exits
0, so a scripted Colab run of all phases does not stop here.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from qes import cli  # noqa: E402
from qes.common import write_json  # noqa: E402
from qes.stubs import PENDING  # noqa: E402


def main():
    cfg, fx, out = cli.setup(3, __doc__)
    result = {"phase": 3, "dataset": fx.handoff_ref(), "status": "not_run",
              "waits_on": {k: PENDING[k] for k in ("slot_layer", "step_b_node_vec")}}
    write_json(out / "result.json", result)
    print("phase 3 not run: " + PENDING["slot_layer"])


if __name__ == "__main__":
    main()
