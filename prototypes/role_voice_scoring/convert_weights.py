# SPDX-License-Identifier: MIT OR Apache-2.0
"""Turn the old MNLI pickle into model.safetensors, which holds numbers and can't run code.

    python3 convert_weights.py MNLI_DIR

PyTorch's own restricted loader refuses files this old. So the reader here allows tensors and
nothing else. Then the file is walked again without unpickling anything, to check that the new
file holds exactly the same bytes. The old file keeps a layer's query, key and value in one block.
"""
import collections
import hashlib
import os
import pickle
import pickletools
import struct
import sys
import types


class OnlyTensors(pickle.Unpickler):
    def find_class(self, module, name):
        if (module, name) in {('collections', 'OrderedDict'),
                              ('torch._utils', '_rebuild_tensor_v2'),
                              ('torch', 'FloatStorage'), ('torch', 'LongStorage')}:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f'{module}.{name} is not allowed')


def stored(path):
    """Hash each stored block. The file is five pickles, then a length and floats per tensor."""
    blocks, size = collections.Counter(), os.path.getsize(path)
    with open(path, 'rb') as f:
        for _ in range(5):
            for _ in pickletools.genops(f):
                pass
        while f.tell() < size:
            count, = struct.unpack('<q', f.read(8))
            data = f.read(4 * count)
            assert len(data) == 4 * count
            blocks[hashlib.sha256(data).hexdigest()] += 1
    return blocks


def blocks_of(tensors):
    """The same hashes from the new file, with query, key and value put back together."""
    joined = {}
    for name, t in tensors.items():
        kind = next((k for k in ('query', 'key', 'value') if f'.self.{k}.' in name), '')
        whole = name.replace(f'.self.{kind}.', '.self.') if kind else name
        joined.setdefault(whole, {})[('', 'query', 'key', 'value').index(kind)] = t
    return collections.Counter(
        hashlib.sha256(b''.join(parts[i].numpy().tobytes() for i in sorted(parts))).hexdigest()
        for parts in joined.values())


def main(folder):
    import torch
    from safetensors.torch import load_file, save_file
    old, new = (os.path.join(folder, f) for f in ('pytorch_model.bin', 'model.safetensors'))
    reader = types.ModuleType('only_tensors')
    reader.Unpickler, reader.load = OnlyTensors, lambda f, **k: OnlyTensors(f, **k).load()
    tensors = torch.load(old, map_location='cpu', weights_only=False, pickle_module=reader)
    save_file({k: v.contiguous().clone() for k, v in tensors.items()}, new)
    if blocks_of(load_file(new)) != stored(old):
        os.remove(new)
        sys.exit('the new file does not hold the same tensors')
    print(f'{len(tensors)} tensors, the same bytes in both files')


if __name__ == '__main__':
    main(*sys.argv[1:])
