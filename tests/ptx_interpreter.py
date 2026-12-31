# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""Run printed PTX without a GPU, looking for what a GPU wouldn't report.

``FakeDriver`` stands in for ``cuda.bindings.driver``, so the code that would
launch a kernel runs as it is. A launch goes through every thread block and
thread, one instruction at a time, in a random order. It stops with a ``Fault``

* on an address outside the kernel's buffers, or one that isn't aligned;
* on a register read before it is written;
* on a race: two threads at the same word, at least one of them writing, and
  no barrier between them. Two atomics may meet, if their scope covers both
  threads. Threads of different blocks have no barrier between them at all;
* if a thread ends or runs on while others wait at a barrier.

It knows the instructions that ptx_sweep.py prints and refuses all others. It
follows PTX's rules for order, not a card's timing, so it can show a kernel
wrong and can't show how a card would behave.
"""

import random
import re
from types import SimpleNamespace

MASK = {"u32": 2 ** 32 - 1, "b32": 2 ** 32 - 1, "u64": 2 ** 64 - 1, "b64": 2 ** 64 - 1, "s64": 2 ** 64 - 1}
SIZE = {"u32": 4, "b32": 4, "u64": 8, "b64": 8}


class Fault(Exception):
    """What a card might do wrong in silence."""


class Kernel:
    def __init__(self, text):
        text = re.sub(r"//.*", "", text)
        head, body = re.search(r"\.entry\s+(\w+)\s*\((.*?)\)\s*\{(.*)\}", text, re.S).group(2, 3)
        self.name = re.search(r"\.entry\s+(\w+)", text).group(1)
        self.params = re.findall(r"\.param\s+\.(\w+)\s+(\w+)", head)
        self.code, self.labels = [], {}
        for part in body.replace("\n", " ").split(";"):
            part = part.strip()
            while (m := re.match(r"(\$\w+):\s*", part)):
                self.labels[m.group(1)] = len(self.code)
                part = part[m.end():]
            if not part or part.startswith(".reg"):
                continue
            guard, op, rest = re.fullmatch(r"(?:@(%\w+)\s+)?([\w.]+)\s*(.*)", part, re.S).groups()
            args = [a.strip() for a in re.findall(r"\{[^}]*\}|\[[^\]]*\]|[^,\s]+", rest)]
            self.code.append((guard, op.split("."), args))


class Memory:
    """The device's buffers, and who touched which word during a launch."""

    def __init__(self):
        self.buffers = {}
        self.next = 2 ** 33                           # addresses don't fit 32 bits

    def alloc(self, size):
        at = self.next
        self.buffers[at] = bytearray(random.randbytes(size))       # not zero, as on a card
        self.next += (size + 2 ** 20) // 4096 * 4096
        return at

    def find(self, at, size):
        for base, data in self.buffers.items():
            if base <= at and at + size <= base + len(data):
                return data, at - base
        raise Fault(f"address {at:#x} is in no buffer")

    def load(self, at, size):
        data, i = self.find(at, size)
        return int.from_bytes(data[i:i + size], "little")

    def store(self, at, size, value):
        data, i = self.find(at, size)
        data[i:i + size] = value.to_bytes(size, "little")


class Thread:
    def __init__(self, block, number):
        self.block, self.number = block, number
        self.pc, self.regs, self.phase, self.state = 0, {}, 0, "runs"


def launch(kernel, memory, values, blocks, threads, rng):
    params = dict(zip((name for _ty, name in kernel.params), values))
    if len(values) != len(kernel.params):
        raise Fault("the wrong number of parameters")
    touched = {}                                                   # word -> accesses

    def access(t, at, size, kind, scope=None):
        if at % size:
            raise Fault(f"address {at:#x} isn't aligned to {size} bytes")
        me = (t.block, t.number, t.phase, kind, scope)
        for word in range(at, at + size, 4):
            seen = touched.setdefault(word, set())
            if me in seen:
                continue
            for block, number, phase, other, reach in seen:
                same = block == t.block
                if (same and (number == t.number or phase != t.phase)) or kind == other == "read":
                    continue
                if kind == other == "atomic" and (same or scope == reach == "gpu"):
                    continue
                raise Fault(f"race: {other} and {kind} at {word:#x} by threads {number} of block "
                            f"{block} and {t.number} of block {t.block}")
            seen.add(me)

    def value(t, a):
        special = {"%tid.x": t.number, "%ntid.x": threads, "%ctaid.x": t.block}
        if a in special:
            return special[a]
        if a.startswith("%"):
            if a not in t.regs:
                raise Fault(f"{a} is read before it is written")
            return t.regs[a]
        return int(a, 0)

    def address(t, a):
        reg, plus = re.fullmatch(r"\[(%\w+)(?:\+(\d+))?\]", a).groups()
        return value(t, reg) + int(plus or 0)

    def step(t):
        guard, op, a = kernel.code[t.pc]
        t.pc += 1
        if guard and not value(t, guard):
            return
        name = op[0]
        if name == "ret":
            t.state = "ended"
        elif name == "bra":
            t.pc = kernel.labels[a[0]]
        elif op == ["bar", "sync"]:
            t.state = "waits"
        elif op[:2] == ["ld", "param"]:
            t.regs[a[0]] = params[a[1].strip("[]")] & MASK[op[2]]
        elif name in ("ld", "st") and op[1] == "global":
            into, at = (a[0], a[1]) if name == "ld" else (a[1], a[0])
            at, size = address(t, at), SIZE[op[-1]]
            regs = [r.strip() for r in into.strip("{}").split(",")]
            if len(op) == 4 and len(regs) != int(op[2][1:]):
                raise Fault("a vector of the wrong length")
            if at % (size * len(regs)):
                raise Fault(f"address {at:#x} isn't aligned for {'.'.join(op)}")
            for i, r in enumerate(regs):
                access(t, at + i * size, size, "read" if name == "ld" else "write")
                if name == "ld":
                    t.regs[r] = memory.load(at + i * size, size)
                else:
                    memory.store(at + i * size, size, value(t, r) & MASK[op[-1]])
        elif name == "red" and op[1] == "relaxed" and op[3] == "global" and op[4] in ("add", "or"):
            at, size, v = address(t, a[0]), SIZE[op[5]], value(t, a[1])
            access(t, at, size, "atomic", op[2])
            old = memory.load(at, size)
            memory.store(at, size, (old + v if op[4] == "add" else old | v) & MASK[op[5]])
        elif name == "setp":
            x, y = (value(t, b) & MASK[op[2]] for b in a[1:])
            t.regs[a[0]] = {"ge": x >= y, "eq": x == y, "ne": x != y}[op[1]]
            if op[2] == "s64" and op[1] == "ge":
                raise Fault("signed order isn't known here")
        else:
            f = {"cvta": lambda x: x, "mov": lambda x: x, "popc": lambda x: x.bit_count(),
                 "add": lambda x, y: x + y, "sub": lambda x, y: x - y, "mul": lambda x, y: x * y,
                 "and": lambda x, y: x & y, "or": lambda x, y: x | y,
                 "shr": lambda x, y: x >> y, "shl": lambda x, y: x << y}.get(name)
            if f is None or (name == "mul" and op[1] not in ("lo", "wide")):
                raise Fault(f"{'.'.join(op)} isn't known here")
            ty = op[-1]
            args = [value(t, b) for b in a[1:]]
            if any(x > MASK[ty] for x in args):
                raise Fault(f"{'.'.join(op)} is given a wider number")
            wide = {"u32": "u64"}[ty] if name == "mul" and op[1] == "wide" else ty
            t.regs[a[0]] = f(*args) & MASK[wide]

    team = [[Thread(b, n) for n in range(threads)] for b in range(blocks)]
    running = [t for block in team for t in block]
    while running:
        t = rng.choice(running)
        for _ in range(rng.randint(1, 12)):
            step(t)
            if t.state == "runs":
                continue
            running.remove(t)
            block = team[t.block]
            states = {u.state for u in block}
            if states == {"waits"}:                                # all of them: go on
                for u in block:
                    u.state, u.phase = "runs", u.phase + 1
                running += block
            elif "runs" not in states and "waits" in states:
                raise Fault(f"some threads of block {t.block} ended while others wait at a barrier")
            break


class FakeDriver:
    """The calls of ``cuda.bindings.driver`` that ``SweepOp`` makes."""

    def __init__(self, seed=0, free=2 ** 32):
        self.memory, self.rng, self.free = Memory(), random.Random(seed), free
        self.launches = []
        self.CUresult = SimpleNamespace(CUDA_SUCCESS=0)
        self.CUstream = int
        for name in ("cuInit", "cuCtxSetCurrent", "cuCtxSynchronize", "cuDevicePrimaryCtxRelease",
                     "cuModuleUnload"):
            setattr(self, name, lambda *_: (0,))
        self.cuDeviceGet = self.cuDevicePrimaryCtxRetain = lambda *_: (0, 0)
        self.cuMemGetInfo = lambda: (0, self.free, 2 * self.free)
        self.cuModuleLoadData = lambda image: (0, Kernel(image.rstrip(b"\0").decode()))
        self.cuMemAlloc = lambda size: (0, self.memory.alloc(size))

    def cuModuleGetFunction(self, module, name):
        return (0, module) if module.name == name.decode() else (500,)

    def cuGetErrorString(self, e):
        return (0, str(e))

    def cuMemFree(self, at):
        del self.memory.buffers[at]
        return (0,)

    def cuMemsetD32(self, at, value, words):
        self.memory.store(at, 4 * words, int.from_bytes(value.to_bytes(4, "little") * words, "little"))
        return (0,)

    def cuMemcpyHtoD(self, at, host, size):
        import ctypes
        self.memory.store(at, size, int.from_bytes(ctypes.string_at(host, size), "little"))
        return (0,)

    def cuMemcpyDtoH(self, host, at, size):
        import ctypes
        data, i = self.memory.find(at, size)
        ctypes.memmove(host, bytes(data[i:i + size]), size)
        return (0,)

    def cuLaunchKernel(self, fn, gx, gy, gz, bx, by, bz, shared, stream, args, extra):
        assert (gy, gz, by, bz, shared, extra) == (1, 1, 1, 1, 0, 0)
        self.launches.append(gx)
        launch(fn, self.memory, [int(v) for v in args[0]], gx, bx, self.rng)
        return (0,)
