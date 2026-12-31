# Independent Maraca-PL replay for the multiplication pilot

Pin UnifyWeaver `32c1bc01b847ee6ecc464e45ba3f214af65ff96e`, including `tests/rattle_check/maraca-pl` at `be212771914a232ea6ddd5fb3f855a9f14e2af3b`. Local runtime was SWI-Prolog 9.2.9, x86_64-linux. Record both SHAs and the original archive digest. Extract the archive to a separate path. Keep the archived logs untouched.

```bash
export BUNDLE=/absolute/path/to/extracted
(cd "$BUNDLE" && sha256sum -c SHA256SUMS && python3 verify.py)
# From the pinned UnifyWeaver root with the submodule checked out
timeout 120 bash "$BUNDLE/bounded.sh" > ../product-replay.log
wc -l ../product-replay.log
diff -u "$BUNDLE/logs/maraca.log" ../product-replay.log
```

The driver loads the original `tests/test_rattle_target.pl` and calls `step_source(mul_fold)` with [Items, Seed]. The syntax check covers the literal .rt and four .antt files per package. Classification runs the unchanged source of each case twice per input, once with the full module and once with the minimal predicate copied verbatim from that module. Only mp_final uses reference/final_only.antt. The separate omitted-answers diagnostic mp_goals is excluded. A fragment exclusion gives no semantic verdict. Do not strip total or interpret parsing as proof.

Expected 405 rows. All 45 syntax checks return ok. Of 360 classification requests, 140 partial/minimal pairs have a verdict. 140 full partial modules return not_in_fragment(specs_declaration) and 80 total cases return not_in_fragment(attribute(total)) across both views. The table counts supported cases only.

| Case | Held OK | Refused panics | Refused stronger | Ensures violated | Panic under requires |
|---|---:|---:|---:|---:|---:|
| mp_mul |14|6|0|0|0|
| mp_missing |14|6|0|0|0|
| mp_wrong |14|6|0|0|0|
| mp_init |3|0|6|11|0|
| mp_final |14|2|0|0|4|
| mp_op |3|4|2|8|3|
| mp_result |7|6|0|7|0|

For seed 7 and [2,3], compare 42 with 0 (init), 12 (addition), and 7 (returns seed). MAX times [2,0] and MIN times [-1,0] both finish at mathematical zero after an out-of-range prefix. Additional witnesses for final-only are 3037000500 with [3037000500,0] and 2^62 with [2,-1], whose final result equals MIN. Contrast zero first, MIN times 1, MAX times [-1,-1], 2^62 times -2, and 7 times [2,-3,-4] = 168. Seed MAX with [1] exposes addition overflow on a valid multiplication input.

oracle.py recomputes each expected verdict with exact integers and signed bounds from maraca.pl. It also checks row ordering and the pinned fragment exclusions. mp_missing and mp_wrong modify only AnTT evidence, invisible to the bounded classifier. They should match mp_mul even though the Rattle proof checks reject them. Please report any changed row, actual tool pins, and any unsupported cases separately. No trust or admission change is implied.
