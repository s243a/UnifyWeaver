# Stage A2e Phase-1: gawk vs hybrid `@wam_strnum_cmp_slices`

- gawk: `GNU Awk 5.2.1, API 3.2, PMA Avon 8-g1, (GNU MPFR 4.2.1, GNU MP 6.3.0)`
- LC_ALL=C, no `-M`
- Hybrid: `1454df8cd25a0325be3cf6f8ad300a2e89c652d4`
- Slice operands always kind=1/1 into `@wam_strnum_cmp`
- gawk side: always field-vs-field via raw stdin + `FS=:` (incl. embedded NUL)
- Three-way sign for NaN: gawk `0` from `if < / else if > / else` means **unordered** (neither < nor >), not equality

| label | typeof L/R | hybrid | gawk | status |
|-------|------------|-------:|-----:|--------|
| `ctrl_num_gt` | strnum/strnum | 1 | 1 | agree |
| `ctrl_num_eq` | strnum/strnum | 0 | 0 | agree |
| `ctrl_num_lt` | strnum/strnum | -1 | -1 | agree |
| `ctrl_lex_lt` | string/string | -1 | -1 | agree |
| `ctrl_lex_gt` | string/string | 1 | 1 | agree |
| `ctrl_lex_eq` | string/string | 0 | 0 | agree |
| `ctrl_mixed_num_lex` | strnum/string | -1 | -1 | agree |
| `ctrl_both_nonnum` | string/strnum | 1 | 1 | agree |
| `empty_null_vs_null` | string/string | 0 | 0 | agree |
| `empty_ptr0_vs_ptr0` | string/string | 0 | 0 | agree |
| `empty_vs_zero` | string/strnum | -1 | -1 | agree |
| `zero_vs_empty` | strnum/string | 1 | 1 | agree |
| `empty_vs_x` | string/string | -1 | -1 | agree |
| `prefix3_of_12345_vs_123` | strnum/strnum | 0 | 0 | agree |
| `prefix2_of_10x_vs_10` | strnum/strnum | 0 | 0 | agree |
| `prefix0_of_abc_vs_empty` | string/string | 0 | 0 | agree |
| `eq_pos_2p53m1` | strnum/strnum | 0 | 0 | agree |
| `eq_pos_2p53` | strnum/strnum | 0 | 0 | agree |
| `eq_pos_2p53p1` | strnum/strnum | 0 | 0 | agree |
| `eq_pos_2p53p2` | strnum/strnum | 0 | 0 | agree |
| `pos_2p53p1_vs_2p53` | strnum/strnum | 0 | 0 | agree |
| `pos_2p53_vs_2p53p1` | strnum/strnum | 0 | 0 | agree |
| `pos_2p53p1_vs_2p53p2` | strnum/strnum | -1 | -1 | agree |
| `eq_neg_2p53m1` | strnum/strnum | 0 | 0 | agree |
| `eq_neg_2p53` | strnum/strnum | 0 | 0 | agree |
| `eq_neg_2p53p1` | strnum/strnum | 0 | 0 | agree |
| `eq_neg_2p53p2` | strnum/strnum | 0 | 0 | agree |
| `neg_2p53p1_vs_2p53` | strnum/strnum | 0 | 0 | agree |
| `neg_2p53_vs_2p53p1` | strnum/strnum | 0 | 0 | agree |
| `neg_2p53p1_vs_2p53p2` | strnum/strnum | 1 | 1 | agree |
| `imax_eq` | strnum/strnum | 0 | 0 | agree |
| `imin_eq` | strnum/strnum | 0 | 0 | agree |
| `imax_vs_imaxm1` | strnum/strnum | 0 | 0 | agree |
| `two63_vs_imax` | strnum/strnum | 0 | 0 | agree |
| `negzero_vs_zero` | strnum/strnum | 0 | 0 | agree |
| `poszero_vs_negzero` | strnum/strnum | 0 | 0 | agree |
| `inf_vs_1` | string/strnum | 1 | 1 | agree |
| `pinf_vs_1` | strnum/strnum | -1 | 1 | DISAGREE |
| `ninf_vs_1` | strnum/strnum | -1 | -1 | agree |
| `nINF_vs_1` | strnum/strnum | -1 | -1 | agree |
| `nan_vs_1` | string/strnum | 1 | 1 | agree |
| `pnan_vs_1` | strnum/strnum | -1 | 0 | DISAGREE |
| `nnan_vs_1` | strnum/strnum | -1 | 0 | DISAGREE |
| `NAN_vs_1` | string/strnum | 1 | 1 | agree |
| `ninf_vs_nm5` | strnum/strnum | 1 | -1 | DISAGREE |
| `embed_nul_12x003_vs_12` | string/strnum | 0 | 1 | DISAGREE |
| `embed_nul_12_vs_12x003` | strnum/string | 0 | -1 | DISAGREE |
| `embed_nul_abx00c_vs_ab` | string/string | 0 | 1 | DISAGREE |
| `embed_nul_eq_both_12x003` | string/string | 0 | 0 | agree |
| `embed_nul_leading_x0012_vs_12` | string/strnum | -1 | -1 | agree |
| `embed_nul_trailing_12x00_vs_12` | string/strnum | 0 | 1 | DISAGREE |
| `api_null_nz_a` | API fail | 2 | n/a | api |
| `api_null_nz_b` | API fail | 2 | n/a | api |
| `api_neg_a` | API fail | 2 | n/a | api |
| `api_neg_b` | API fail | 2 | n/a | api |
| `api_size_overflow` | API fail | 2 | n/a | api |
| `api_alloc_fail` | API fail | 2 | n/a | api |

Agree=43 UnpinnedDisagree=0 PinnedDisagree=8 API_fail_ok=6

## Expected labels

- `ctrl_num_gt`
- `ctrl_num_eq`
- `ctrl_num_lt`
- `ctrl_lex_lt`
- `ctrl_lex_gt`
- `ctrl_lex_eq`
- `ctrl_mixed_num_lex`
- `ctrl_both_nonnum`
- `empty_null_vs_null`
- `empty_ptr0_vs_ptr0`
- `empty_vs_zero`
- `zero_vs_empty`
- `empty_vs_x`
- `prefix3_of_12345_vs_123`
- `prefix2_of_10x_vs_10`
- `prefix0_of_abc_vs_empty`
- `eq_pos_2p53m1`
- `eq_pos_2p53`
- `eq_pos_2p53p1`
- `eq_pos_2p53p2`
- `pos_2p53p1_vs_2p53`
- `pos_2p53_vs_2p53p1`
- `pos_2p53p1_vs_2p53p2`
- `eq_neg_2p53m1`
- `eq_neg_2p53`
- `eq_neg_2p53p1`
- `eq_neg_2p53p2`
- `neg_2p53p1_vs_2p53`
- `neg_2p53_vs_2p53p1`
- `neg_2p53p1_vs_2p53p2`
- `imax_eq`
- `imin_eq`
- `imax_vs_imaxm1`
- `two63_vs_imax`
- `negzero_vs_zero`
- `poszero_vs_negzero`
- `inf_vs_1`
- `pinf_vs_1`
- `ninf_vs_1`
- `nINF_vs_1`
- `nan_vs_1`
- `pnan_vs_1`
- `nnan_vs_1`
- `NAN_vs_1`
- `ninf_vs_nm5`
- `embed_nul_12x003_vs_12`
- `embed_nul_12_vs_12x003`
- `embed_nul_abx00c_vs_ab`
- `embed_nul_eq_both_12x003`
- `embed_nul_leading_x0012_vs_12`
- `embed_nul_trailing_12x00_vs_12`
- `api_null_nz_a`
- `api_null_nz_b`
- `api_neg_a`
- `api_neg_b`
- `api_size_overflow`
- `api_alloc_fail`
