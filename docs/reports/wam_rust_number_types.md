# Integers and floats stay apart on the Rust WAM target

    ?- X is 2.0 * 1.5.                    % 3.0, was 3
    ?- X is 9007199254740992 + 1.         % 9007199254740993, was 9007199254740992
    ?- 3 is 1 + 2.0.                      % must fail, succeeded

This was wrong on the Value machine and on the heap-cell machine.

## The fault

Both machines evaluated every expression as an `f64` and made an integer of a result that
was a whole number. So the result did not tell whether its operands were integers:
`X is 2.0 * 1.5, X = 3.0` failed. Integers past 2^53 lost their last digits, in a result
and in `=:=` and `<`, and a result past 64 bits became the largest 64-bit integer.
`7.0 // 2` and `7.0 mod 2` gave a number, where SWI-Prolog has an error.

Floats were written with Rust's own text, `3` for `3.0` and 300 zeros for `1.0e300`, so
`atom_number(A, 3.0)` gave `'3'`.

## The fix

`Num` in `value.rs` is an integer or a float, with the operators and the comparisons on it.
Both machines use it, in `is/2`, the comparisons, the increment instruction and the numbers
of `aggregate_all/3`:

- `+`, `-`, `*`, `abs` and unary `-` of integers are an integer, and with a float a float.
- `/` of integers is an integer if the division is exact, else a float: `4 / 2` is 2 and
  `7 / 2` is 3.5.
- `//` and `mod` take integers only.
- `**` of integers is an integer, but `2 ** -1` is 0.5.
- Two integers compare exactly. An integer and a float compare as floats, as in SWI-Prolog.
- A number on the left of `is/2` must be the same term as the result.

`float_text` writes a float as SWI-Prolog does (`3.0`, `1.0e-5`, `1.0e+15`). `write/1`,
`format/2`, `atom_number/2`, `number_string/2`, `atom_length/2`, `atom_concat/3`,
`term_to_atom/2` and the text of a `Value` use it.

## Differences from SWI-Prolog

- There are no unbounded integers. An integer result past 64 bits is a float, so `2 ** 64`
  is `1.8446744073709552e+19`. `sum` of an aggregate still wraps around.
- An infinity or a NaN is a number here, where SWI-Prolog has an error by default. As
  before, what has no result makes `is/2` fail and is no error: `7.0 // 2`, a zero divisor.
- A power with a float operand is always a float. SWI-Prolog 9.0 gives 1 for `2.5 ** 0.0`.
- Only `+ - * / // mod ** abs` are there, as before. Not `max`, `min`, `^`, `sqrt` or others.

## Checks

- `tests/test_wam_rust_number_types.pl` (new, in CI): 86 queries on both machines. Fifteen of
  them check every operator and comparison on each pair of 18 numbers (13 for `**`), about
  4,000 results from SWI-Prolog. The others follow a result into unification, a clause head,
  sorting, aggregates and text. On main, 108 of the 174 checks fail.
- Three queries that `tests/test_wam_rust_exact_floats.pl` had pinned as wrong are right.
- The frozen reference of the regions (`cell_regions_tests.rs`) is unchanged: the tests write
  a float there as they did when it was frozen.
- A loop of `is/2` and comparisons takes the same time as before on both machines.
