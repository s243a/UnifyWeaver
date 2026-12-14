# SPDX-License-Identifier: MIT OR Apache-2.0
"""Guard: only data declared public goes to a hosted notebook (Colab).

The rule (dot's limits; the user's approval of this check): a dataset
file must carry a top-level manifest field

    "visibility": "public"

set by whoever prepared it (for the public Pearltrees subset, a separate
agent on John's PC that verifies what is actually public). The guard
reads that declared flag and nothing else. It does NOT scan the content
for anything that looks private: earlier automated privacy flagging had
many false positives, so the declaration is the only input.

The guard FAILS CLOSED:
- `"visibility": "public"`: allowed everywhere;
- anything else (private, missing, misspelt): refused, unless the run
  explicitly opts in with `--allow-private-local` (or
  QES_ALLOW_PRIVATE_LOCAL=1) AND no hosted notebook is detected. On a
  hosted notebook it is refused even with the opt-in.
So a Colab runtime the detection misses still refuses private data
unless someone opts in by hand.

In-process synthetic data (`data.kind: synthetic`) is generated from a
seed on the machine itself and is always allowed.
"""

import os
import sys

PUBLIC = "public"
VISIBILITIES = ("public", "private")


class PrivateDataRefused(RuntimeError):
    pass


def hosted_notebook():
    """Name of the hosted notebook runtime, or None.

    `QES_ASSUME_COLAB=1` forces detection (used by the tests and usable
    as a dry run of the guard anywhere).
    """
    import importlib.util
    from pathlib import Path
    if os.environ.get("QES_ASSUME_COLAB") == "1":
        return "colab(assumed)"
    if "google.colab" in sys.modules or os.environ.get("COLAB_RELEASE_TAG") \
            or os.environ.get("COLAB_GPU") is not None:
        return "colab"
    try:
        if importlib.util.find_spec("google.colab") is not None:
            return "colab"
    except (ImportError, ValueError):
        pass
    if os.environ.get("KAGGLE_KERNEL_RUN_TYPE") or Path("/kaggle").is_dir():
        return "kaggle"
    return None


def private_opt_in(flag=False):
    return bool(flag) or os.environ.get("QES_ALLOW_PRIVATE_LOCAL") == "1"


def check_dataset_visibility(visibility, path, allow_private=False):
    """Raise PrivateDataRefused unless this dataset may be used here."""
    if visibility == PUBLIC:
        return
    host = hosted_notebook()
    if host is not None:
        raise PrivateDataRefused(
            f"refusing dataset {str(path)!r} on {host}: its manifest says "
            f"visibility={visibility!r}; only datasets whose manifest declares "
            f"\"visibility\": \"public\" may be used on a hosted notebook")
    if not private_opt_in(allow_private):
        raise PrivateDataRefused(
            f"refusing dataset {str(path)!r}: its manifest says visibility={visibility!r}, "
            f"not \"public\". To use private data on this (local) machine, pass "
            f"--allow-private-local (or set QES_ALLOW_PRIVATE_LOCAL=1)")


def check_same_dataset(dataset, derived):
    """Every derived table (vectors, centroids, teacher distances) must come
    from the run's own dataset: same hash and visibility. For a public run
    this keeps private structure out of the training targets.

    `derived`: {name: {'dataset_sha256': ..., 'dataset_visibility': ...}}.
    """
    bad = {n: m for n, m in derived.items()
           if m.get("dataset_sha256") != dataset["sha256"]
           or m.get("dataset_visibility") != dataset["visibility"]}
    if bad:
        raise PrivateDataRefused(
            f"tables {sorted(bad)} were not built from this run's dataset "
            f"(sha256 {dataset['sha256'][:12]}..., visibility {dataset['visibility']})")


def output_dir_for(base, visibility):
    """Public and private runs write to separate directories.

    Returns base/<visibility>. A marker file pins the directory's
    visibility; writing a run of another visibility there is refused.
    """
    from pathlib import Path
    out = Path(base) / visibility
    out.mkdir(parents=True, exist_ok=True)
    marker = out / ".visibility"
    if marker.exists():
        found = marker.read_text().strip()
        if found != visibility:
            raise PrivateDataRefused(f"{out} holds {found} runs; refusing a {visibility} run")
    else:
        marker.write_text(visibility + "\n")
    return out
