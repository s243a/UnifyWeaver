# SPDX-License-Identifier: MIT OR Apache-2.0
"""Hashing, the sticky error flag, device selection and config loading."""

import hashlib
import json
from pathlib import Path


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha256_json(obj):
    """Hash of a JSON value with sorted keys and no whitespace."""
    text = json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)
    return sha256_bytes(text.encode("utf-8"))


def sha256_array(arr):
    """Hash of an array's dtype, shape and C-order bytes."""
    import numpy as np
    arr = np.ascontiguousarray(arr)
    head = f"{arr.dtype.str}|{list(arr.shape)}|".encode("ascii")
    return sha256_bytes(head + arr.tobytes())


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class StickyError(RuntimeError):
    pass


class StickyErrorFlag:
    """#4474's sticky error flag: once set it stays set; the run fails on it.

    #4474 ORs bad-ID flags into a device scalar and the host fails the run
    at the next readback. Here the host is the runner, so `check()` is the
    readback: it raises if any reason was recorded.
    """

    def __init__(self):
        self.reasons = []

    def set(self, reason):
        self.reasons.append(str(reason))

    @property
    def is_set(self):
        return bool(self.reasons)

    def check_finite(self, name, tensor_or_array):
        import numpy as np
        try:
            import torch
            if isinstance(tensor_or_array, torch.Tensor):
                ok = bool(torch.isfinite(tensor_or_array).all())
            else:
                ok = bool(np.isfinite(np.asarray(tensor_or_array)).all())
        except ImportError:
            ok = bool(np.isfinite(np.asarray(tensor_or_array)).all())
        if not ok:
            self.set(f"non_finite({name})")
        return ok

    def check(self):
        if self.reasons:
            raise StickyError("sticky error flag set: " + "; ".join(self.reasons))


def select_device(name):
    """The existing `--device gpu|cpu` convention (resident_jax.py, #4469).

    No other placement option exists. `gpu` must really be a CUDA device.
    """
    import torch
    if name == "cpu":
        return torch.device("cpu")
    if name == "gpu":
        if not torch.cuda.is_available():
            raise RuntimeError("Requested gpu, but torch sees no CUDA device")
        return torch.device("cuda", 0)
    raise ValueError(f"--device must be gpu or cpu, got {name!r}")


def load_config(path):
    """Read a YAML or JSON config file into a dict."""
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    if path.suffix in (".yaml", ".yml"):
        import yaml
        return yaml.safe_load(text)
    return json.loads(text)


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, sort_keys=True, default=str) + "\n",
                    encoding="utf-8")
    return path


TORCH_DTYPES = {"fp32": "float32", "fp16": "float16", "bf16": "bfloat16"}


def torch_dtype(name):
    import torch
    if name not in TORCH_DTYPES:
        raise ValueError(f"dtype must be one of {sorted(TORCH_DTYPES)}, got {name!r}")
    return getattr(torch, TORCH_DTYPES[name])


def device_tensors(obj, _seen=None, _path="runner"):
    """(path, device) of every torch tensor reachable from obj's attributes,
    lists, tuples and dicts that is NOT on the CPU. Used to check release()."""
    import torch
    _seen = set() if _seen is None else _seen
    if id(obj) in _seen:
        return []
    _seen.add(id(obj))
    out = []
    if isinstance(obj, torch.Tensor):
        return [] if obj.device.type == "cpu" else [(_path, str(obj.device))]
    if isinstance(obj, torch.nn.Module):
        return [(f"{_path}.{n}", str(t.device)) for n, t in
                list(obj.named_parameters()) + list(obj.named_buffers()) if t.device.type != "cpu"]
    if isinstance(obj, dict):
        items = obj.items()
    elif isinstance(obj, (list, tuple)):
        items = enumerate(obj)
    elif hasattr(obj, "__dict__") and not isinstance(obj, type):
        items = vars(obj).items()
    else:
        return []
    for k, v in items:
        out += device_tensors(v, _seen, f"{_path}.{k}")
    return out
