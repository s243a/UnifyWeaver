# JavaScript WAM fib / member timing

Checked-in driver for warmed `cfib(10,55)`, `cmem/2`, and retry
enumeration of `js_retry_enum/1` (ordered answers `a`, `b`, `a`) on the
JavaScript WAM interpreter. Profiling stays off (`UW_PROFILE` unset; no
`--cpu-prof`).

```bash
bash benchmarks/js_wam_fib_member/run.sh
bash benchmarks/js_wam_fib_member/run.sh --root /path/to/other/checkout --out /tmp/js-wam-bench
```

`--root` selects the UnifyWeaver tree whose compiler and
`templates/targets/javascript_wam/runtime.js.mustache` are used, so the
same driver can time a before revision and an after revision.

Each workload prints per-trial ms/query, then median and range.
