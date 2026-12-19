#!/usr/bin/env python3
"""Check that encoder fixtures differ only in their vectors.

Every array that defines the task (folder and query ids in order, the
tree, the true folders, the text hash) must be identical across the
files; only title_vec and q_vec may differ. Prints each file's encoder,
revision, vector width and truncation counts, and exits 1 on any
mismatch. With --vectors, also reports the mean cosine between the
vectors of two files of the same width (to compare two loading paths of
one model).
"""
import argparse
import sys

import numpy as np

TASK = ("folder_id", "query_id", "parent", "depth", "true_folder",
        "text_sha256", "root")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("fixtures", nargs="+")
    ap.add_argument("--vectors", nargs=2, metavar=("A", "B"))
    a = ap.parse_args()

    ref = np.load(a.fixtures[0])
    bad = 0
    for f in a.fixtures:
        z = np.load(f)
        meta = {k: (z[k].item() if k in z else "-") for k in
                ("encoder", "revision", "remote_code", "truncated_folders",
                 "truncated_queries")}
        diff = [k for k in TASK if k not in z or not np.array_equal(z[k], ref[k])]
        bad += bool(diff)
        print(f"{f}: dim {z['q_vec'].shape[1]}  {meta}  "
              + ("task arrays match" if not diff else f"MISMATCH {diff}"))
    if a.vectors:
        x, y = (np.load(p) for p in a.vectors)
        for name in ("title_vec", "q_vec"):
            cos = (x[name] * y[name]).sum(1)
            print(f"{name}: mean cosine {cos.mean():.6f}, min {cos.min():.6f}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
