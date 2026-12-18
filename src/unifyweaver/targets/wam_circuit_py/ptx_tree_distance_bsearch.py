# SPDX-License-Identifier: MIT OR Apache-2.0
# Copyright (c) 2026 John William Creighton (@s243a)
"""A tree-distance row kernel that binary-searches the LCA depth.

The ``bsearch`` lowering of ``ptx_tree_distance.build_kernel_source``. It is
written directly as PTX (not through the Circuit IR) and keeps the row
kernel's interface, so the PyTorch op and the JAX FFI op run it unchanged:

    kernel(u64 in, u64 out, u64 status, u64 viol, u64 bad, u64 tables, u32 batch)

one thread per row; ``out`` gets ``dist`` and ``bad`` (0, 1: ``a``
unknown, 2: only ``b`` unknown) as float32, ``status`` ``ROW_OK``,
``viol`` 0xFFFFFFFF and ``bad`` (float64) 0, as the circuit kernels write
for a row that passed. Every value is an exact integer, so there are no
exactness checks to fail.

Why binary search. A node's root-first path row holds its ancestor at
each depth. Two rows agree at depth ``k`` exactly when the nodes share
their depth-``k`` ancestor, and then they agree at every depth above it.
So the LCA depth is the largest ``k <= min(depth a, depth b)`` where the
rows agree, and a binary search finds it in about ``log2(depth)`` probe
pairs. The circuit kernels read every column of both rows (65 per row at
``max_depth`` 64), each as a separate uncoalesced 4-byte load. Rows here
are padded only to the tree's real depth.

Tables (float32, exact integers): ``depth[n]`` then ``paths[n, W]``, with
``W`` = the tree's largest depth + 1, row ``id - 1``, root first, zeros after
the node. ``bsearch_tables`` declares this as ``layout``, so a caller can
check a table's size against it before a launch.
"""

from __future__ import annotations

import struct
from typing import Any, Dict, List

FP32_ID_LIMIT = 1 << 24


def _f32(x: float) -> str:
    return "0f%08X" % struct.unpack("<I", struct.pack("<f", float(x)))[0]


def bsearch_tables(tree: Dict[str, Any]) -> Dict[str, Any]:
    """Host tables for the kernel from ``prepare_tree``'s output."""
    n, width_decl = tree["n"], tree["width"]
    depth: List[int] = list(tree["depth"])
    width = max(depth) + 1
    if n > FP32_ID_LIMIT:
        raise ValueError(f"bsearch lowering: {n} nodes; IDs must stay within 2^24")
    paths: List[float] = []
    flat = tree["paths"]
    for row in range(n):
        paths.extend(flat[row * width_decl: row * width_decl + width])
    layout = (("depth", n), ("paths", n * width))
    return {"n": n, "width": width, "layout": layout,
            "host": [float(d) for d in depth] + [float(p) for p in paths]}


def emit_bsearch_ptx(n: int, width: int, *, target: str, ptx_version: str,
                     kernel_name: str) -> str:
    """PTX for ``n`` nodes with path rows of ``width`` entries."""
    paths_byte_offset = 4 * n
    row_bytes = 4 * width
    return f"""\
.version {ptx_version}
.target {target}
.address_size 64

// tree_distance by binary search on root-first path rows ({n} nodes, width {width}).
.visible .entry {kernel_name}(
    .param .u64 p_in,
    .param .u64 p_out,
    .param .u64 p_status,
    .param .u64 p_viol,
    .param .u64 p_bad,
    .param .u64 p_tables,
    .param .u32 p_batch
)
{{
    .reg .pred %p<12>;
    .reg .u32 %rtid, %rcta, %rntid, %gid, %batch;
    .reg .s32 %ia, %ib, %da, %db, %lo, %hi, %mid, %dist, %badc, %two;
    .reg .f32 %fa, %fb, %ta, %tb, %fda, %fdb, %pa, %pb, %fdist, %fbad;
    .reg .u64 %pin, %pout, %pst, %pv, %pbd, %ptab, %off, %rowa, %rowb, %addr;

    mov.u32 %rtid, %tid.x;
    mov.u32 %rcta, %ctaid.x;
    mov.u32 %rntid, %ntid.x;
    mad.lo.u32 %gid, %rcta, %rntid, %rtid;
    ld.param.u32 %batch, [p_batch];
    setp.ge.u32 %p0, %gid, %batch;
    @%p0 bra $DONE;

    ld.param.u64 %pin, [p_in];
    cvta.to.global.u64 %pin, %pin;
    ld.param.u64 %ptab, [p_tables];
    cvta.to.global.u64 %ptab, %ptab;
    mul.wide.u32 %off, %gid, 8;
    add.u64 %pin, %pin, %off;
    ld.global.nc.f32 %fa, [%pin];
    ld.global.nc.f32 %fb, [%pin+4];

    // An ID is valid if it is an exact integer in [1, n] (NaN fails every test).
    cvt.rzi.f32.f32 %ta, %fa;
    setp.eq.f32 %p1, %ta, %fa;
    setp.ge.and.f32 %p1, %fa, {_f32(1)}, %p1;
    setp.le.and.f32 %p1, %fa, {_f32(n)}, %p1;
    cvt.rzi.f32.f32 %tb, %fb;
    setp.eq.f32 %p2, %tb, %fb;
    setp.ge.and.f32 %p2, %fb, {_f32(1)}, %p2;
    setp.le.and.f32 %p2, %fb, {_f32(n)}, %p2;

    // bad: 1 if a is unknown, else 2 if b is unknown, else 0; dist 0 unless both are known.
    mov.s32 %dist, 0;
    mov.s32 %badc, 0;
    not.pred %p3, %p2;
    @%p3 mov.s32 %badc, 2;
    not.pred %p4, %p1;
    @%p4 mov.s32 %badc, 1;
    and.pred %p5, %p1, %p2;
    @!%p5 bra $STORE;

    cvt.rzi.s32.f32 %ia, %fa;
    sub.s32 %ia, %ia, 1;
    cvt.rzi.s32.f32 %ib, %fb;
    sub.s32 %ib, %ib, 1;
    mul.wide.s32 %off, %ia, 4;
    add.u64 %addr, %ptab, %off;
    ld.global.nc.f32 %fda, [%addr];
    mul.wide.s32 %off, %ib, 4;
    add.u64 %addr, %ptab, %off;
    ld.global.nc.f32 %fdb, [%addr];
    cvt.rzi.s32.f32 %da, %fda;
    cvt.rzi.s32.f32 %db, %fdb;

    // Row bases: tables + 4 * n + i * 4 * width.
    mul.wide.s32 %rowa, %ia, {row_bytes};
    add.u64 %rowa, %rowa, {paths_byte_offset};
    add.u64 %rowa, %ptab, %rowa;
    mul.wide.s32 %rowb, %ib, {row_bytes};
    add.u64 %rowb, %rowb, {paths_byte_offset};
    add.u64 %rowb, %ptab, %rowb;

    // Largest k in [0, min(da, db)] where the rows agree; they agree at 0 (the root).
    min.s32 %hi, %da, %db;
    mov.s32 %lo, 0;
$LOOP:
    setp.ge.s32 %p6, %lo, %hi;
    @%p6 bra $FOUND;
    add.s32 %mid, %lo, %hi;
    add.s32 %mid, %mid, 1;
    shr.s32 %mid, %mid, 1;
    mul.wide.s32 %off, %mid, 4;
    add.u64 %addr, %rowa, %off;
    ld.global.nc.f32 %pa, [%addr];
    add.u64 %addr, %rowb, %off;
    ld.global.nc.f32 %pb, [%addr];
    setp.eq.f32 %p7, %pa, %pb;
    @%p7 mov.s32 %lo, %mid;
    @!%p7 sub.s32 %hi, %mid, 1;
    bra $LOOP;
$FOUND:
    add.s32 %dist, %da, %db;
    shl.b32 %two, %lo, 1;
    sub.s32 %dist, %dist, %two;

$STORE:
    ld.param.u64 %pout, [p_out];
    cvta.to.global.u64 %pout, %pout;
    mul.wide.u32 %off, %gid, 8;
    add.u64 %pout, %pout, %off;
    cvt.rn.f32.s32 %fdist, %dist;
    cvt.rn.f32.s32 %fbad, %badc;
    st.global.f32 [%pout], %fdist;
    st.global.f32 [%pout+4], %fbad;
    ld.param.u64 %pst, [p_status];
    cvta.to.global.u64 %pst, %pst;
    mul.wide.u32 %off, %gid, 4;
    add.u64 %pst, %pst, %off;
    st.global.u32 [%pst], 0;
    ld.param.u64 %pv, [p_viol];
    cvta.to.global.u64 %pv, %pv;
    add.u64 %pv, %pv, %off;
    st.global.u32 [%pv], 4294967295;
    ld.param.u64 %pbd, [p_bad];
    cvta.to.global.u64 %pbd, %pbd;
    mul.wide.u32 %off, %gid, 8;
    add.u64 %pbd, %pbd, %off;
    st.global.f64 [%pbd], 0d0000000000000000;
$DONE:
    ret;
}}
"""
