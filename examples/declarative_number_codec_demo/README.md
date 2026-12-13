# Number codec demo: a declared representation, checked against SWI

The first slice of
`docs/proposals/DECLARATIVE_NUMBER_REPRESENTATION_PROPOSAL.md` (#4456). A
number representation is declared in Prolog. The codec, an encode table
and a decoder, is **generated from that declaration**, and every result is
checked against SWI-Prolog evaluating the same declaration.

**The value class is tree distance, as a teacher value only.** The student
never receives the distance to the true home folder. This demo has no
student, no training and no learned cleanup; it only checks that the
generated representation preserves the exact distance on the declared
grid and refuses the errors it claims to detect.

It uses the seeded synthetic forest of the declarative model demo
(`../declarative_model_demo/`, #4452), and it is not run in CI.

## Files

| File | What it is |
|---|---|
| `codec_spec.pl` | The declaration: `number_class(dist, grid(0, 999))`; `number_repr/2` with residue `phase` options; the pinned layout `residue([7, 11, 13], [17])`; the decode policy `snap_margin(0.125)`, `min_radius(0.5)`. |
| `codec_main.pl` | The SWI side. `generate SEED OUTDIR` writes `codec.py`, generated from the declaration, and `reference.json`, SWI's results for every check. |
| `run_codec_demo.py` | Loads the generated codec and runs the checks below against `reference.json`. |
| `../../src/unifyweaver/targets/declarative_number_codec.pl` | The reference and the generator: `dnc_resolved_layout/3`, `dnc_encode/4`, `dnc_decode/4`, `dnc_generate_python/3`. |

## Run

```bash
python3 examples/declarative_number_codec_demo/run_codec_demo.py --seed 7
```

```bash
swipl -q -g run_tests -t halt tests/test_declarative_number_codec.pl
```

```bash
python3 -m unittest tests/test_declarative_number_codec_demo.py
python3 -m unittest tests/test_declarative_number_codec_parity.py
```

These need `swipl` and `numpy`. Torch isn't needed: the codec isn't
trained, and the decoder isn't differentiable.

## Checks

At seed 7. Seeds 1 and 42 also pass all ten.

| Check | Result |
|---|---|
| 1. Resolution: the generated constants are SWI's resolved layout | moduli 7, 11, 13; check modulus 17; grid 0–999 |
| 2. Round trip in SWI, `decode(encode(x)) = value(x)` | all 1,000 values |
| 3. Generated encode table vs. SWI | equal to SWI's values; equal to an independent NumPy cos/sin |
| 4. Round trip of the generated decoder on the float32 table | 0 failures |
| 5. Single-residue substitutions | 44,000 of 44,000 refused, in both, all by check mismatch |
| 6. 0 with its mod-13 and mod-17 residues replaced by 77's | `value(77)` in both: two errors can go undetected |
| 7. Refusals | same reason in both: empty list, 3 pairs, 5 pairs → `pair_count(4)`; NaN → `not_finite(7)`; zero pair → `small_radius(7)`; exact half-bin tie → `near_half_bin(7)` |
| 8. Overflow | −1 and 1000 rejected at encode time, in both |
| 9. Tree distance on the #4452 forest | 360 (home, candidate) pairs, distances 0–6, all round-trip. With the mod-7 pair moved one level, every code is refused, and the exact distance, recomputed in Python from the parent array, is used instead. SWI's `teacher_dist_from_code` agrees on every pair. |
| Stable norm | components of 1.0e308 and 1.5e308 decode without overflow, the same way in both |

**The stable norm.** The radius check never squares a component. With
`Mx = max(|c|, |s|)` and `Q = min/max`, it tests
`Mx >= min_radius / sqrt(1 + Q²)`. The naive `sqrt(c*c + s*s)` raises a
float overflow in SWI for components near 1.5e308. A Prolog test checks
both.

**Mutation check.** With the check modulus ignored, a substituted
primary residue of 500 decodes to `value(214)` instead of being refused.
So check 5 depends on the check modulus, not on the grid bound alone. The
Python test runs this.

`tests/test_declarative_number_codec.pl` has 31 Prolog tests:
- **Resolution:**
  - the pinned layout resolves;
  - `check_moduli(1)` accepts `[16]` as well as `[17]`, so the count alone selects nothing;
  - it rejects two check moduli for a count of 1, a check modulus that breaks the detection rule, pinned moduli that differ from the declared ones, and moduli that aren't pairwise coprime;
  - a missing `pinned_layout/2`, `number_repr/2` or `decode_policy/2` is an error;
  - `overflow(wrap(_))` is rejected in this slice.
- **The codec:**
  - the round trip, and the overflow at −1 and 1000;
  - all 44,000 substitutions are refused, and the 0/77 counterexample decodes to `value(77)`;
  - every refusal: an empty list, too few or too many pairs, a non-list, NaN, infinity, a zero pair, a small pair, an exact half-bin tie, and a pair within the snap margin of a half-bin;
  - a pair inside its bin still snaps.
- **The stable norm:**
  - the naive norm overflows;
  - the stable test handles 1.5e308;
  - a scaled code of 1.5e308 decodes.
- **The generator:** it writes the resolved constants and 1,000 table rows, and it reads the pinned layout rather than assuming 17.

`tests/test_declarative_number_codec_parity.py` checks the generated
decoder against SWI's `dnc_decode/4` on three edge cases: malformed pairs
(three coordinates, string or boolean coordinates) are refused as
`not_finite`; rational policy values such as `snap_margin(1r8)` are written
as the float SWI uses for them and decode identically, including `1r3`,
which no float represents exactly; and a one-value grid with one component
round-trips. A policy value Python can't spell as a literal, such as an
infinite `min_radius`, is rejected when the codec is generated.

## What this slice doesn't do

No digit phases, automatic sizing, learned cleanup, phase loss or
training (the proposal's section 9). `dnc_resolved_layout/3` only
accepts residue layouts with a pinned layout and `overflow(trap)`; other
declarations raise an error instead of being approximated.
