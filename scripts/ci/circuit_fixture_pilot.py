#!/usr/bin/env python3
# SPDX-License-Identifier: MIT OR Apache-2.0
"""Opt-in offline provenance/timing pilot for the three shared circuit dumps.

Never modifies workflows, the parity loaders, or a previous receipt. A verified
manifest is evidence for its pinned source/toolchain and payload, not authority
for persistent caching, a signature, or proof of the producer's truthfulness.
Linux only; subprocess limits are deliberately bounded. No installation.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import re
import resource
import signal
import stat
import subprocess
import sys
import tempfile
import time
from pathlib import Path

VERSION = "circuit_fixture_pilot_v1"
PREFIX = ["-q", "-g", "main", "-t", "halt"]
# Counts derived from the generator clauses, not learned from a first dump:
# 33 + 300; (8 + 4) + 11 + 160; (8 + 6) + 9 + 24 + 16.
SPECS = {
    "m1": ("tests/wam_circuit_numpy_parity_dump.pl", [4411], 333),
    "m2a": ("tests/wam_circuit_numpy_step_parity_dump.pl", [7026], 183),
    "m2bc": ("tests/wam_circuit_m2bc_parity_dump.pl", [7026, 9102], 63),
}
# Deterministic names from each generator's literal heads/program lists and
# the four k/hops cases. A missing case cannot be replaced by an unknown name.
DETERMINISTIC = {
    "m1": frozenset(['index_read_exact_integer', 'index_read_integer_slot_2', 'index_read_integer_slot_3', 'index_read_oor_incomplete', 'index_read_negative_oor_incomplete', 'boolean_and_or_not', 'affine_reglu_param', 'stale_incomplete_blocks_put_variable', 'put_variable_allocates_unbound', 'put_variable_capacity_incomplete', 'get_constant_binds_unbound', 'get_constant_match_succeeds', 'get_constant_mismatch_fails', 'deref_multi_hop_within_k', 'deref_var_var_alias_get_constant', 'unify_value_alias_two_unbounds', 'unify_value_match_constants', 'unify_value_mismatch_fails', 'deref_chain_longer_than_k_incomplete', 'get_constant_through_long_chain_ok', 'get_constant_through_long_chain_incomplete', 'deref_oor_address_incomplete', 'deref_negative_incomplete', 'get_constant_oor_reg_target_incomplete', 'direct_eval_put_variable_fail_absorbing', 'direct_eval_put_variable_incomplete_absorbing', 'direct_eval_get_constant_fail_absorbing', 'direct_eval_get_constant_incomplete_absorbing', 'direct_eval_unify_value_fail_absorbing', 'direct_eval_unify_value_incomplete_absorbing', 'index_read_oor_while_fail_absorbing', 'select_macro_expand', 'table_write_masked_slot']),
    "m2a": frozenset(['step_success_get_constant_proceed', 'step_fail_get_constant_mismatch', 'step_absorbing_halt_fail', 'step_absorbing_halt_incomplete', 'step_absorbing_halt_done', 'step_absorbing_halt_done_p_at_codelen', 'step_inactive_mask_const_as_reg', 'step_incomplete_oor_p', 'step_deref_k_4_hops_4_ok', 'step_deref_k_4_hops_5_incomplete', 'step_deref_k_8_hops_8_ok', 'step_deref_k_8_hops_9_incomplete', 'step_prog_wcs_same', 'step_prog_wcs_color', 'step_prog_wcs_pair', 'step_prog_wcs_num', 'step_prog_wcs_same_value', 'step_prog_wcs_qatom', 'step_prog_wcs_qstr', 'step_prog_wcs_nilatom', 'step_prog_wcs_nil', 'step_prog_wcs_upper', 'step_prog_wcs_numatom']),
    "m2bc": frozenset(['ctrl_allocate_then_proceed', 'ctrl_call_sets_cp_and_jumps', 'ctrl_execute_tail_jump', 'ctrl_deallocate_restores_cp_e', 'ctrl_nested_env_allocate_allocate', 'ctrl_absorbing_halt_done_with_env', 'ctrl_inactive_deallocate_null_e', 'ctrl_inactive_deallocate_when_allocate_runs', 'cmp_get_structure_read_then_unify_const', 'cmp_put_structure_set_variable_set_constant', 'cmp_get_list_unify_pair', 'cmp_put_list_set_value_set_constant', 'cmp_pdl_tick_pdl_top_gt_0', 'cmp_unify_value_after_get_structure', 'm2bc_prog_wcc_alias', 'm2bc_prog_wcc_chain', 'm2bc_prog_wcc_deep2', 'm2bc_prog_wcc_both', 'm2bc_prog_wcc2_wrap', 'm2bc_prog_wcc2_first', 'm2bc_prog_wcc2_nest', 'm2bc_prog_wcc2_same', 'm2bc_prog_wcc2_ycall']),
}
MAX_SECONDS = 600
MAX_BYTES = 1 << 30
MAX_LINE = 64 << 20
MAX_STDERR = 8 << 20
MAX_AS = 4 << 30


class Refusal(RuntimeError):
    pass


def require(ok, reason):
    if not ok:
        raise Refusal(reason)


def sha256(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def canonical(obj):
    return (json.dumps(obj, sort_keys=True, allow_nan=False, indent=2) + "\n").encode()


def unique_object(pairs):
    result = {}
    for k, v in pairs:
        require(k not in result, f"duplicate JSON key {k!r}")
        result[k] = v
    return result


def finite_float(text):
    val = float(text)
    require(math.isfinite(val), "nonfinite JSON number")
    return val


def parse_json(data):
    def reject_constant(text):
        raise Refusal(f"non-JSON number {text}")
    return json.loads(data.decode("utf-8") if isinstance(data, bytes) else data, object_pairs_hook=unique_object,
                      parse_constant=reject_constant, parse_float=finite_float)


def git(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args])


def walk_error(exc):
    raise Refusal(f"cannot read directory: {exc}")


def source_identity(repo):
    """Verify on-disk regular bytes against HEAD, not merely git's stat cache.

    No untracked/ignored files or populated submodules. Empty directory roster
    is recorded too. Only the root .git metadata is excluded. No symlinks in
    the source tree are supported in this first pilot.
    """
    require(Path(os.fsdecode(git(repo, "rev-parse", "--show-toplevel").rstrip(b"\n"))).resolve() == repo,
            "must point to repository root")
    head = git(repo, "rev-parse", "HEAD").decode().strip()
    tree = git(repo, "rev-parse", head + "^{tree}").decode().strip()
    fmt = git(repo, "rev-parse", "--show-object-format").decode().strip()
    require(fmt in {"sha1", "sha256"}, "unsupported Git object format")
    require(not git(repo, "status", "--porcelain=v1", "--untracked-files=all"),
            "source checkout is not clean")
    blobs, links = {}, {}
    total = 0
    for raw in git(repo, "ls-tree", "-r", "-z", head).split(b"\0"):
        if not raw:
            continue
        meta, name = raw.split(b"\t", 1)
        mode, kind, digest = meta.decode().split()
        name = os.fsdecode(name)
        p = repo / name
        require(not Path(name).is_absolute() and ".." not in Path(name).parts,
                "unsafe source path")
        if mode == "160000" and kind == "commit":
            require(not p.is_symlink() and (not p.exists() or p.is_dir() and not any(p.iterdir())),
                    f"populated or invalid gitlink: {name}")
            links[name] = digest
            continue
        require(mode in {"100644", "100755"} and kind == "blob", f"unsupported Git mode: {name}")
        # A symlink in a parent directory must not substitute external bytes.
        require(p.resolve() == p and p.is_file() and not p.is_symlink(), f"missing or linked file: {name}")
        st = p.stat()
        require(bool(st.st_mode & stat.S_IXUSR) == (mode == "100755"), f"mode changed: {name}")
        h = hashlib.new(fmt)
        h.update(f"blob {st.st_size}\0".encode())
        with p.open("rb") as f:
            while chunk := f.read(1 << 20):
                h.update(chunk)
        require(h.hexdigest() == digest, f"source bytes differ from HEAD: {name}")
        blobs[name] = digest
        total += st.st_size
    found, directories = set(), []
    for root, dirs, files in os.walk(repo, followlinks=False, onerror=walk_error):
        root = Path(root)
        if root == repo:
            if ".git" in dirs:
                dirs.remove(".git")
            if ".git" in files:
                files.remove(".git")
        for name in dirs:
            p = root / name
            require(not p.is_symlink(), f"linked source directory: {p.relative_to(repo)}")
            directories.append(p.relative_to(repo).as_posix())
        for name in files:
            rel = (root / name).relative_to(repo).as_posix()
            require(rel in blobs, f"unexpected source file: {rel}")
            found.add(rel)
    require(found == set(blobs), "source file roster changed")
    require(git(repo, "rev-parse", "HEAD").decode().strip() == head, "HEAD moved during source scan")
    # In particular, git status may ignore empty directories or skip-worktree.
    # Hash their actual inventory and verify bytes independently above.
    return {"commit": head, "tree": tree, "object_format": fmt, "files": len(blobs),
            "regular_bytes": total, "empty_or_absent_gitlinks": links,
            "directory_roster_sha256": hashlib.sha256(canonical(sorted(directories))).hexdigest()}


def tool_directory_identity(root):
    """Hash tool home files, directories, and symlink records.

    Record linked-file target bytes if present (including outside this tree).
    Missing link targets recorded as missing, not silently resolved to something.
    Directory symlinks are refused. This is not a full OS dependency attestation.
    """
    require(root.is_dir() and root.resolve() == root, f"bad tool directory: {root}")
    items = []
    for directory, dirs, files in os.walk(root, followlinks=False, onerror=walk_error):
        for name in dirs + files:
            p = Path(directory) / name
            key = p.relative_to(root).as_posix()
            if p.is_symlink():
                require(not p.is_dir(), f"unsupported linked tool directory: {key}")
                items.append([key, "link", os.readlink(p), sha256(p) if p.is_file() else None])
            elif p.is_file():
                items.append([key, "file", p.stat().st_size, sha256(p)])
            elif p.is_dir():
                items.append([key, "directory"])
            else:
                raise Refusal(f"unsupported tool file: {key}")
    return {"path": str(root), "entries": len(items),
            "sha256": hashlib.sha256(canonical(sorted(items))).hexdigest()}


def isolated_env(home, swi_home, libdirs):
    # Fixed minimal environment. Does not inherit SWI/Python/loader config from
    # caller. Paths required by a privately extracted toolchain are explicit.
    env = {"PATH": "/usr/bin:/bin", "HOME": str(home), "XDG_CONFIG_HOME": str(home),
           "XDG_CACHE_HOME": str(home), "XDG_DATA_HOME": str(home),
           "TMPDIR": str(home), "LC_ALL": "C.UTF-8", "TZ": "UTC"}
    if swi_home:
        env["SWI_HOME_DIR"] = str(swi_home)
    if libdirs:
        env["LD_LIBRARY_PATH"] = os.pathsep.join(map(str, libdirs))
    return env


def tool_identity(repo, swipl, swi_home, libdirs):
    require(swipl.is_file() and os.access(swipl, os.X_OK), "SWI executable missing")
    with tempfile.TemporaryDirectory(prefix="uw-fixture-probe-") as home:
        env = isolated_env(Path(home), swi_home, libdirs)
        ver = subprocess.check_output([str(swipl), "--version"], cwd=repo, env=env, timeout=15).decode().strip()
        require(ver.startswith("SWI-Prolog version "), "unexpected SWI version")
        actual_home = subprocess.check_output(
            [str(swipl), "-q", "-f", "none", "-g", "current_prolog_flag(home,H),writeln(H),halt", "-t", "halt(1)"],
            cwd=repo, env=env, timeout=15).decode().strip()
    actual_home = Path(actual_home).resolve()
    if swi_home:
        require(actual_home == swi_home, "SWI home mismatch")
    return {"executable": str(swipl), "executable_sha256": sha256(swipl), "version": ver,
            "swi_home": tool_directory_identity(actual_home),
            "explicit_library_dirs": [tool_directory_identity(p) for p in libdirs],
            "platform": platform.platform(), "machine": platform.machine(),
            "libc": list(platform.libc_ver()),
            "environment": {"PATH": "/usr/bin:/bin", "LC_ALL": "C.UTF-8", "TZ": "UTC",
                            "HOME_XDG_TMPDIR": "fresh empty directory per process",
                            "SWI_HOME_DIR": str(swi_home) if swi_home else None,
                            "LD_LIBRARY_PATH": list(map(str, libdirs))}}


def number(x):
    return type(x) is int or type(x) is float and math.isfinite(x)


def named_number(x):
    return number(x) or isinstance(x, str) and bool(x)


def boolean_expr(expr):
    if named_number(expr):
        return True
    if not isinstance(expr, dict) or set(expr) != {"op", "args"} or not isinstance(expr["args"], list):
        return False
    op, args = expr["op"], expr["args"]
    if op in ("eq", "eq_round", "neq", "ge", "gt", "le", "lt"):
        return len(args) == 2 and all(named_number(a) for a in args)
    if op in ("not", "and", "or"):
        return len(args) == (1 if op == "not" else 2) and all(boolean_expr(a) for a in args)
    return False


def valid_op(op):
    if not isinstance(op, dict):
        return False
    kind = op.get("op")
    if kind == "slot_assign":
        return (set(op) == {"op", "table", "index", "value"} and isinstance(op["table"], str)
                and type(op["index"]) is int and named_number(op["value"]))
    if not isinstance(op.get("out"), str) or not op["out"]:
        return False
    if kind == "affine":
        return (set(op) == {"op", "out", "bias", "terms"} and number(op["bias"])
                and isinstance(op["terms"], list)
                and all(isinstance(t, dict) and set(t) == {"w", "x"} and number(t["w"])
                        and named_number(t["x"]) for t in op["terms"]))
    if kind == "reglu":
        return set(op) == {"op", "out", "gate", "val"} and all(named_number(op[k]) for k in ("gate", "val"))
    if kind == "boolean":
        return set(op) == {"op", "out", "expr"} and boolean_expr(op["expr"])
    if kind == "index_read":
        return set(op) == {"op", "out", "table", "index"} and isinstance(op["table"], str) and named_number(op["index"])
    if kind == "param":
        return set(op) == {"op", "out", "init", "mode"} and number(op["init"]) and isinstance(op["mode"], str)
    return False


def validate_case(kind, row):
    fields = {"name", "decls", "state0", "ops", "expected"}
    if kind != "m1":
        fields |= {"mode", "max_steps", "expected_trace"}
        if isinstance(row, dict) and "expected_direct" in row:
            fields.add("expected_direct")
    require(isinstance(row, dict) and set(row) == fields, "case fields mismatch")
    require(isinstance(row["name"], str) and bool(row["name"]), "bad case name")
    d = row["decls"]
    require(isinstance(d, dict) and set(d) == {"tables", "wires"}, "bad declarations")
    sizes = {}
    for group in ("tables", "wires"):
        require(isinstance(d[group], list) and d[group], "empty or invalid declaration group")
        names = set()
        for x in d[group]:
            require(isinstance(x, dict) and set(x) == ({"name", "grid", "size"} if group == "tables" else {"name", "grid"}), "bad declaration")
            require(isinstance(x["name"], str) and x["name"] and x["name"] not in names, "duplicate/bad declaration name")
            names.add(x["name"])
            require(isinstance(x["grid"], list) and len(x["grid"]) == 2 and all(number(n) for n in x["grid"])
                    and x["grid"][0] <= x["grid"][1], "bad declaration grid")
            if group == "tables":
                require(type(x["size"]) is int and x["size"] >= 0, "bad table size")
                sizes[x["name"]] = x["size"]
    declared_wires = names  # final declaration group is wires
    states = [row["state0"], row["expected"]]
    if kind != "m1":
        require(row["mode"] == "step" and type(row["max_steps"]) is int and row["max_steps"] >= 0, "bad step case")
        require(isinstance(row["expected_trace"], list) and len(row["expected_trace"]) <= row["max_steps"], "bad step trace")
        states += row["expected_trace"]
        if "expected_direct" in row:
            states.append(row["expected_direct"])
    for s in states:
        require(isinstance(s, dict) and set(s) == {"tables", "wires", "status"}, "bad state fields")
        require(s["status"] in ("ok", "fail", "incomplete"), "bad state status")
        require(isinstance(s["tables"], dict) and set(s["tables"]) == set(sizes), "bad state table roster")
        require(all(isinstance(v, list) and len(v) == sizes[k] and all(number(x) for x in v)
                    for k, v in s["tables"].items()), "bad table cells or size")
        require(isinstance(s["wires"], dict) and declared_wires <= set(s["wires"])
                and all(number(v) for v in s["wires"].values()), "bad state wires")
    if kind != "m1":
        halted = any(row["state0"]["wires"].get(k) == 1 for k in ("fail", "incomplete", "done"))
        require(halted == ("expected_direct" in row), "halted-entry direct-state mismatch")
    require(isinstance(row["ops"], list) and all(valid_op(o) for o in row["ops"]), "bad primitive operation")
    return row["name"]


def validate_random_roster(kind, names):
    patterns = {
        "m1": [(r"random_(\d+)_op[0-3]", set(range(1, 301)))],
        "m2a": [(r"step_random_k4_(\d+)_chain[0-2]", set(range(1, 81))),
                (r"step_random_k8_(\d+)_chain[0-2]", set(range(1, 81)))],
        "m2bc": [(r"m2b_random_(\d+)", set(range(1, 25))),
                 (r"m2c_random_(\d+)_pdl[01]", set(range(1, 17)))],
    }
    random_names = set()
    for pattern, expected in patterns[kind]:
        matches = [(name, int(m[1])) for name in names if (m := re.fullmatch(pattern, name))]
        ids = [i for _, i in matches]
        require(len(ids) == len(expected) and set(ids) == expected, f"random roster mismatch {kind}: {pattern}")
        random_names.update(name for name, _ in matches)
    require(set(names) - random_names == DETERMINISTIC[kind], f"deterministic roster mismatch {kind}")


def regular_file(p):
    require(p.is_file() and not p.is_symlink(), f"missing or linked artifact: {p.name}")


def fixture_summary(path, kind):
    regular_file(path)
    require(0 < path.stat().st_size <= MAX_BYTES, f"empty or oversized {kind}")
    names = []
    h = hashlib.sha256()
    size = 0
    with path.open("rb") as f:
        while line := f.readline(MAX_LINE + 1):
            require(len(line) <= MAX_LINE and line.endswith(b"\n") and line.strip(), f"bad JSONL record {kind}")
            require(len(names) < SPECS[kind][2], f"too many rows: {kind}")
            h.update(line)
            size += len(line)
            try:
                names.append(validate_case(kind, parse_json(line)))
            except (ValueError, TypeError, KeyError, RecursionError, Refusal) as exc:
                raise Refusal(f"{kind} row {len(names)+1}: {exc}") from exc
    require(len(names) == SPECS[kind][2] and len(set(names)) == len(names), f"case count/name uniqueness mismatch {kind}: {len(names)}")
    validate_random_roster(kind, names)
    return {"bytes": size, "sha256": h.hexdigest(), "rows": len(names),
            "name_roster_sha256": hashlib.sha256(canonical(names)).hexdigest()}


def recipe(repo, swipl, kind):
    script, seeds, count = SPECS[kind]
    text = (repo / script).read_text()
    actual_seeds = [int(x) for x in re.findall(r"\bset_random\(seed\((\d+)\)\)", text)]
    require(actual_seeds == seeds, f"seed recipe changed: {kind}")
    return {"argv": [str(swipl), *PREFIX, script], "cwd": "source repository root", "seeds": seeds,
            "expected_rows": count, "dump_script_sha256": sha256(repo / script)}


def check_stderr(stderr):
    regular_file(stderr)
    require(stderr.stat().st_size <= MAX_STDERR, "oversized stderr")
    require(not re.search(rb"(?im)^\s*ERROR:|illegal multibyte sequence|invalid utf-8", stderr.read_bytes()),
            f"SWI error diagnostic or encoding error: {stderr.name}")


def limit_child():
    resource.setrlimit(resource.RLIMIT_AS, (MAX_AS, MAX_AS))
    resource.setrlimit(resource.RLIMIT_FSIZE, (MAX_BYTES, MAX_BYTES))


def dump_one(repo, argv, output, stderr, swi_home, libdirs):
    with tempfile.TemporaryDirectory(prefix="uw-fixture-home-") as home:
        env = isolated_env(Path(home), swi_home, libdirs)
        with output.open("xb") as out, stderr.open("xb") as err:
            start = time.perf_counter()
            p = subprocess.Popen(argv, cwd=repo, env=env, stdout=out, stderr=err,
                                 start_new_session=True, preexec_fn=limit_child)
            try:
                code = p.wait(timeout=MAX_SECONDS)
            except BaseException:
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                p.wait()
                raise
            elapsed = time.perf_counter() - start
    require(code == 0, f"dump exited {code}: {output.name}")
    check_stderr(stderr)
    return elapsed


def context(repo, swipl, swi_home, libdirs):
    return {"version": VERSION, "pilot_sha256": sha256(Path(__file__)),
            "source": source_identity(repo), "toolchain": tool_identity(repo, swipl, swi_home, libdirs),
            "recipes": {kind: recipe(repo, swipl, kind) for kind in SPECS},
            "limits": {"seconds_per_dump": MAX_SECONDS, "address_space_bytes": MAX_AS,
                       "file_bytes": MAX_BYTES, "line_bytes": MAX_LINE, "stderr_bytes": MAX_STDERR}}


def artifact_roster(folder):
    expected = {"manifest.json"} | {kind + suffix for kind in SPECS for suffix in (".jsonl", ".stderr")}
    require(folder.is_dir() and not folder.is_symlink() and {p.name for p in folder.iterdir()} == expected,
            "artifact roster mismatch")
    for name in expected:
        regular_file(folder / name)


def validate_artifacts(folder, evidence, expected_sha, current):
    require(re.fullmatch(r"[0-9a-f]{64}", expected_sha) is not None, "invalid expected manifest SHA256")
    artifact_roster(folder)
    path = folder / "manifest.json"
    require(path.stat().st_size <= (1 << 20), "oversized manifest")
    require(hashlib.sha256(evidence).hexdigest() == expected_sha and path.read_bytes() == evidence,
            "manifest digest mismatch")
    m = parse_json(evidence)
    require(isinstance(m, dict) and set(m) == {"provenance", "fixtures", "setup_seconds", "postcheck_seconds"}, "manifest fields mismatch")
    require(m["provenance"] == current, "source/toolchain/recipe/protocol mismatch")
    require(set(m["fixtures"]) == set(SPECS), "fixture manifest roster mismatch")
    for k in ("setup_seconds", "postcheck_seconds"):
        require(number(m[k]) and m[k] >= 0, "invalid manifest timing")
    for kind in SPECS:
        f = m["fixtures"][kind]
        require(isinstance(f, dict) and set(f) == {"payload", "stderr", "dump_seconds", "validation_seconds"}, "fixture manifest fields mismatch")
        for k in ("dump_seconds", "validation_seconds"):
            require(number(f[k]) and f[k] >= 0, "invalid fixture timing")
        # Fast digest/size check first, then independently reparse even if the
        # supplied digest was re-pinned by a trusted caller.
        p = folder / (kind + ".jsonl")
        require(p.stat().st_size == f["payload"]["bytes"] and p.stat().st_size <= MAX_BYTES
                and sha256(p) == f["payload"]["sha256"], f"fixture digest/size mismatch: {kind}")
        require(fixture_summary(p, kind) == f["payload"], f"fixture schema/roster mismatch: {kind}")
        s = folder / (kind + ".stderr")
        require(s.stat().st_size <= MAX_STDERR and {"bytes": s.stat().st_size, "sha256": sha256(s)} == f["stderr"], f"stderr mismatch: {kind}")
        check_stderr(s)
    return m


def generate(repo, swipl, swi_home, libdirs, folder):
    require(not folder.exists() and not folder.is_symlink(), "output already exists")
    require(not folder.is_relative_to(repo), "output must be outside source checkout")
    start = time.perf_counter()
    before = context(repo, swipl, swi_home, libdirs)
    setup_seconds = time.perf_counter() - start
    folder.mkdir()
    fixtures = {}
    # On any refusal, keep partial files, never a complete manifest. No retry.
    for kind in SPECS:
        p, s = folder / (kind + ".jsonl"), folder / (kind + ".stderr")
        elapsed = dump_one(repo, before["recipes"][kind]["argv"], p, s, swi_home, libdirs)
        start = time.perf_counter()
        payload = fixture_summary(p, kind)
        fixtures[kind] = {"payload": payload, "stderr": {"bytes": s.stat().st_size, "sha256": sha256(s)},
                          "dump_seconds": elapsed, "validation_seconds": time.perf_counter() - start}
        print(json.dumps({"kind": kind, **fixtures[kind]}), flush=True)
    start = time.perf_counter()
    require(context(repo, swipl, swi_home, libdirs) == before, "source/toolchain changed during production")
    for kind, f in fixtures.items():
        for suffix, field in ((".jsonl", "payload"), (".stderr", "stderr")):
            artifact = folder / (kind + suffix)
            regular_file(artifact)
            require(artifact.stat().st_size == f[field]["bytes"] and sha256(artifact) == f[field]["sha256"],
                    f"artifact changed before manifest: {artifact.name}")
    m = {"provenance": before, "fixtures": fixtures, "setup_seconds": setup_seconds,
         "postcheck_seconds": time.perf_counter() - start}
    path = folder / "manifest.json"
    tmp = folder / ".manifest.tmp"
    with tmp.open("xb") as f:
        f.write(canonical(m))
    os.link(tmp, path)  # Atomic publication, no overwrite if manifest exists.
    tmp.unlink()
    print(json.dumps({"manifest_sha256": sha256(path), "status": "complete"}), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=("generate", "verify"))
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--swipl", type=Path, required=True)
    p.add_argument("--swi-home", type=Path)
    p.add_argument("--libdir", type=Path, action="append", default=[])
    p.add_argument("--folder", type=Path, required=True)
    p.add_argument("--manifest-sha256")
    args = p.parse_args()
    try:
        repo, swipl = args.repo.resolve(), args.swipl.resolve()
        swi_home = args.swi_home.resolve() if args.swi_home else None
        libdirs = [d.resolve() for d in args.libdir]
        # Reject symlink destination, rather than resolve it to another folder.
        require(not args.folder.is_symlink(), "linked artifact directory")
        folder = args.folder.resolve()
        require(not folder.is_relative_to(repo), "output must be outside source checkout")
        if args.mode == "generate":
            require(args.manifest_sha256 is None, "manifest pin only valid for verify")
            generate(repo, swipl, swi_home, libdirs, folder)
        else:
            require(args.manifest_sha256 is not None, "verify requires out-of-band expected manifest SHA256")
            regular_file(folder / "manifest.json")
            require((folder / "manifest.json").stat().st_size <= (1 << 20), "oversized manifest")
            evidence = (folder / "manifest.json").read_bytes()
            before = context(repo, swipl, swi_home, libdirs)
            validate_artifacts(folder, evidence, args.manifest_sha256, before)
            require(context(repo, swipl, swi_home, libdirs) == before, "source/toolchain changed during validation")
            print(json.dumps({"status": "verified", "manifest_sha256": args.manifest_sha256}))
    except (Refusal, OSError, ValueError, TypeError, KeyError, RecursionError, subprocess.SubprocessError) as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 1
    return 0


def interrupted(signum, _frame):
    # The dump's exception handler kills its separate process group before
    # the CLI exits; outer TERM/HUP must not silently orphan SWI.
    raise Refusal(f"interrupted by signal {signum}")


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, interrupted)
    signal.signal(signal.SIGHUP, interrupted)
    sys.exit(main())
