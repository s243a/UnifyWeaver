# Exact floats on the Rust WAM target

    ?- X = 1.0e-17, X = 0.0.          % must fail
    ?- X is 1.0e-17, X > 0.           % must succeed

Both were wrong on Rust, on the Value machine and on the heap-cell machine.

## The faults

- `unify` took two floats for the same one when they were less than `f64::EPSILON`
  (2.2e-16) apart. That is an absolute distance, so every number near zero was equal to
  every other: `1.0e-17 = 0.0`, and `0.1 + 0.2` was `0.3`. It reached every builtin that
  unifies, such as `member/2`, `append/3` and `\=`. An infinity did not unify with itself,
  because `inf - inf` is not a number.
- `is/2` turned a result less than `f64::EPSILON` from a whole number into that number, so
  `X is 1.0e-17` gave `0`. Halving 1.0 gave 0 after 53 steps, where SWI-Prolog goes on to
  5.0e-324.
- `==`, constants in a clause head, `=@=`, and `compare/3` with the sorting builtins took
  `0.0` and `-0.0` for the same number, and a NaN was not `==` to itself.

## The fix

One rule, `same_float` in `value.rs`, says when two floats are the same term: the same bits,
or both a NaN. `unify`, `==`, `=@=`, `Value ==` (constants) and the boxes of the cell machine
all use it. `float_order` is the standard order that goes with it: a NaN first, then by value,
`-0.0` before `0.0`. It is `Equal` only for the same float, so `sort/2` does not drop an answer
that `==` tells apart. `compare_exact`, which `setof/3` and `bagof/3` use on the cell machine,
had this order for floats already.

`is/2`, `succ/2`-like steps and the sums of `aggregate_all/3` make an integer only of a result
that is a whole number.

`nan_seen` and `has_nan` are gone. They stopped the short cut "the same cell is equal" when a
NaN or an infinity could be inside.

`=:=`, `<` and the other arithmetic comparisons were exact, and stay as they are:
`0.0 =:= -0.0` is true.

## Checks

- `tests/test_wam_rust_exact_floats.pl` (new, in CI): 80 queries on both machines, compared
  with SWI-Prolog. On main, 87 of the 160 checks fail.
- The reference tests of the two machines against each other (`cell_ref_tests.rs`), with the
  new answers and more special values.
- Conformance program `nan_ident`, an expected failure on Rust, is right on both machines.

## Left as it is

- A whole result is an integer: `X is 2.0 * 1.5` gives `3`, not `3.0`. The runtime evaluates
  in `f64` and does not keep the type. Pinned in the test.
