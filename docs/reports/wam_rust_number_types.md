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

`max(X, W)` and `min(X, W)` of `aggregate_all/3` compare with it too. They compared integers
as `f64`, so of 9007199254740992 and 9007199254740993 they gave the first one they met.

`float_text` writes a float as SWI-Prolog does (`3.0`, `1.0e-5`, `1.0e+15`). `write/1`,
`format/2`, `atom_number/2`, `number_string/2`, `atom_length/2`, `atom_concat/3`,
`term_to_atom/2` and the text of a `Value` use it.

## Differences from SWI-Prolog

- There are no unbounded integers. An integer result past 64 bits is no number, also in the
  middle of an expression: `X is 9223372036854775807 + 1 - 1` fails, and so does a comparison.
  This is what the runtime does for a zero divisor too. It does not go on with a float,
  which would lose digits and the type without a sign of it. Before, the result was the
  largest 64-bit integer. An atom of digits alone, read as a number, follows the same rule.
- `aggregate_all(max(E), G, S)` (and `min`, `sum`) fails when `E` has no number for an answer
  of `G`, be it past 64 bits or a division by zero. Compiled, it left that answer out and gave
  the maximum of the others; only the form called through `call/1` failed. The runtime ends
  the aggregate when its evaluation, the last goal before `end_aggregate`, has no number.
  An evaluation earlier in `G` only fails for that answer, as any goal.
- An infinity or a NaN is a number here, where SWI-Prolog has an error by default. As
  before, what has no result makes `is/2` fail and is no error: `7.0 // 2`, a zero divisor.
- A power with a float operand is always a float. SWI-Prolog 9.0 gives 1 for `2.5 ** 0.0`.
- With `parallel_aggregates(true)` an aggregate of an expression is not split up any more: the
  helpers did not evaluate it, and `sum(Y * 2)` gave 0. `max(V), (p(Y), V is E)` is not split
  either, as the helpers would leave out an answer without a number.
- Left as they were: the sum of an aggregate past 64 bits wraps around in the called form, and
  in the compiled form wraps or, in a debug build, panics; `max_list/2` and `min_list/2` of a
  list with integers and floats give a float; `atom_number/2` and `number_string/2` read
  digits past 64 bits as a float; `term_to_atom/2` writes `, ` between arguments.
- Only `+ - * / // mod ** abs` were there. The other functions came later, see
  `wam_rust_arithmetic.md`. Since then a broken power of a negative number has no number, and
  is no NaN.

## Checks

- `tests/test_wam_rust_number_types.pl` (new, in CI): 150 queries on both machines. Fifteen of
  them check every operator and comparison on each pair of 18 numbers (13 for `**`), about
  4,000 results from SWI-Prolog. The others follow a result into unification, a clause head,
  sorting, aggregates and text, and pin what happens past 64 bits. On main, 194 of the
  300 checks fail, 76 of them pins past 64 bits.
- A unit test of `Num` at the edge of 64 bits, and of text past it.
- Three queries that `tests/test_wam_rust_exact_floats.pl` had pinned as wrong are right.
- The frozen digests of the regions (`cell_regions_tests.rs`) are unchanged: the tests write a
  float there as it was written when they were frozen, `1` for `1.0`. A second digest of the
  same calls tells the two apart. It was taken on main (4abc663a5), not from this change. A
  new test pins that the regions keep integers, floats and signed zeros, also in a term.
- A loop of `is/2` and comparisons takes the same time as before on both machines.
