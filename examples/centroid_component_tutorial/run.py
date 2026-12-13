# SPDX-License-Identifier: MIT OR Apache-2.0
"""Build the centroid tutorial in SWI and test the generated Python."""

import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile


def run():
    source = Path(__file__).resolve().with_name("centroid_tutorial.pl")
    root = source.parents[2]
    # The ordinary Python target includes its semantic runtime helpers.
    sys.path.insert(0, str(root / "src/unifyweaver/targets"))
    with tempfile.TemporaryDirectory() as tmp:
        generated = Path(tmp) / "generated.py"
        reference = Path(tmp) / "reference.json"
        subprocess.run(
            ["swipl", "-q", "-s", str(source), "--", str(generated), str(reference)],
            check=True,
            cwd=root,
        )
        spec = importlib.util.spec_from_file_location(
            "python_runtime._centroid_tutorial_generated", generated
        )
        model = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(model)

        expected = [[7, [1, 0]], [42, [0, 1]]]
        swi_report = json.loads(reference.read_text(encoding="utf-8"))
        swi_rows = swi_report["rows"]
        actual = [[folder, model.folder_vector(folder)] for folder, _ in expected]
        if actual != expected or actual != swi_rows:
            raise AssertionError(f"Expected {expected}; SWI: {swi_rows}; Python: {actual}")

        missing = 99
        if swi_report["rejected_folder"] != missing:
            raise AssertionError(f"SWI did not reject folder {missing}")
        try:
            model.folder_vector(missing)
        except KeyError as error:
            if error.args != (missing,):
                raise
        else:
            raise AssertionError("Unknown folder was accepted")
        print("PASS: generated Python matches SWI for folders 7 and 42; both reject folder 99.")


if __name__ == "__main__":
    run()
