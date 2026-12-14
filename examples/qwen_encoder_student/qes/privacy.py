# SPDX-License-Identifier: MIT OR Apache-2.0
"""Guard: only data declared public goes to a hosted notebook (Colab).

The rule (dot's limits; the user's approval of this check): a dataset
file used on Colab must carry a top-level manifest field

    "visibility": "public"

set by the person who prepared it (John, for the public Pearltrees
subset). The guard reads that declared flag and nothing else. It does
NOT scan the content for anything that looks private: earlier automated
privacy flagging had many false positives, so the declaration is the
only input. Missing, misspelt or any other value is refused on Colab.

In-process synthetic data (`data.kind: synthetic`) is generated from a
seed on the machine itself and is always allowed.

Off a hosted notebook nothing is refused: the local machine is where
the real tables live.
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
    if os.environ.get("QES_ASSUME_COLAB") == "1":
        return "colab(assumed)"
    if "google.colab" in sys.modules or os.environ.get("COLAB_RELEASE_TAG") \
            or os.environ.get("COLAB_GPU") is not None:
        return "colab"
    if os.environ.get("KAGGLE_KERNEL_RUN_TYPE"):
        return "kaggle"
    return None


def check_dataset_visibility(visibility, path):
    """Raise PrivateDataRefused unless this dataset may be used here."""
    host = hosted_notebook()
    if host is None:
        return
    if visibility != PUBLIC:
        raise PrivateDataRefused(
            f"refusing dataset {str(path)!r} on {host}: its manifest says "
            f"visibility={visibility!r}; only datasets whose manifest declares "
            f"\"visibility\": \"public\" may be used on a hosted notebook")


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
