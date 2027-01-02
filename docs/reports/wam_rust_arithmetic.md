# The other arithmetic functions on the Rust WAM target

    ?- X is max(2, 3).            % 3, failed
    ?- X is floor(sqrt(17)).      % 4, failed
    ?- X is 2 ** 3, X < 3 * pi.   % failed

Only `+ - * / // mod ** abs` were there, on both machines. An expression with anything
else failed, and no error said why.

## What is there now

`Num` in `value.rs` evaluates for both machines, so the functions are added there:

| | |
|---|---|
| Choice and sign | `max min sign copysign +X eval` |
| Powers and logarithms | `^ sqrt exp log log10` |
| To an integer, to a float | `integer truncate round ceiling ceil floor float float_integer_part float_fractional_part` |
| Integers | `rem div gcd lcm msb lsb popcount getbit` |
| Bits | `/\ \/ xor \ << >>` |
| Angles | `sin cos tan asin acos atan atan/2 atan2 sinh cosh tanh asinh acosh atanh` |
| Names | `pi e epsilon` (`inf` and `nan` were there) |

The old operators are tried first, and take the time they took.

They follow SWI-Prolog, and were checked with 9.0.4 (Ubuntu 24.04) and with 9.2.9, the
version in CI. Some of it is easy to get wrong: of an equal integer and float both `max` and
`min` give the float; `-0.0` is less than `0`; `1 << -1` shifts to the right; `-7 div 2` is
-4 and `-7 // 2` is -3; `integer(2.5)` is 3.

The two versions differ on `max` and `min` with a NaN: 9.2.9 gives the NaN and 9.0.4 the other
number. This target gives the NaN, whichever version compiled the program.

## Without a number

As before, `is/2` and the comparisons fail where SWI-Prolog raises an error, and where an
integer does not fit 64 bits:

- An undefined result or an overflow of the new functions: `sqrt(-1)`, `log(0)`, `exp(1000)`.
- `(-8) ** 0.5` too. It gave a NaN on this target.
- `7.0 div 2`, `msb(0)`, `truncate(1.0e19)`, `1 << 64`.
- An unknown function or name. There is still no error for it.

`^` is another name of `**` here, with the same results. `+ - * / **` keep the treatment of
infinities that they had, so `2.0 ^ 1024` and `1.0e308 * 10` give `inf`, and `inf - inf` a NaN:
SWI-Prolog with its default flags raises an error for each. The functions of floats take no
infinity and no NaN, as in SWI-Prolog. `integer(inf)`, `floor(nan)` and their kin have no
number; SWI-Prolog gives the infinity or the NaN back.

`2 ^ -1` is 0.5, as `2 ** -1` and as
in SWI-Prolog with its default flags. A power with a float operand is a float; SWI-Prolog 9.0
gives the integer 1 for `2.5 ^ 0`.

## Left out

`cputime random random_float erf erfc lgamma powm nexttoward roundtoward`, and the functions
of rationals. All but the last two kinds are pinned in the test, so that a change is seen.
SWI-Prolog 9.0.4 has no `trunc`, `log2` or `cot`, so they are not here either.

The evaluation of a list `[X]` and of a one-letter string is not there either.

## Checks

- `tests/test_wam_rust_number_types.pl` has every function on a grid of numbers, with the
  results of SWI-Prolog in the same process: 63 operators, functions and comparisons, on 9 to
  30 numbers or on their pairs (about 8,300 results), among them the limits of 64 bits,
  `-0.0` and floats next to a half. The last digit of `exp`, `sin` and their like may differ (1.0e-14 of the value).
- Single queries follow a result into comparisons, `call/1`, aggregates and the left side of
  `is/2`, and 36 expressions must give no number.
- 156 single expressions with infinities, NaNs, signed zeros and `max`/`min` of neighbours
  that are one float (9007199254740993 and 9007199254740992.0). 41 of them are listed with a
  result of this target that is not SWI-Prolog's. 8 more are the NaNs of `max` and `min`.
- The number of rows of each grid is written in the test, and each machine counts them.
- A unit test of `Num` has the shifts by a great count, where SWI-Prolog 9.0.4 takes some bits
  of the count only (`1 << 9007199254740993` is 2) or ends the process, and the limits of
  `gcd`, `lcm`, `div` and `truncate`.
- `aggregate_all(sum(pi), G, S)` gives the sum now (see `wam_constant_template.md`).
