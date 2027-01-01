# Stage A2e Phase-1: gawk vs hybrid `@wam_strnum_cmp_slices`

- gawk: `GNU Awk 5.2.1, API 3.2, PMA Avon 8-g1, (GNU MPFR 4.2.1, GNU MP 6.3.0)`
- LC_ALL=C, no `-M`
- Hybrid: `1454df8cd25a0325be3cf6f8ad300a2e89c652d4`
- Slice operands always kind=1 into `@wam_strnum_cmp`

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
| `eq_2p53m1` | strnum/strnum | 0 | 0 | agree |
| `eq_2p53` | strnum/strnum | 0 | 0 | agree |
| `eq_2p53p1` | strnum/strnum | 0 | 0 | agree |
| `eq_2p53p2` | strnum/strnum | 0 | 0 | agree |
| `2p53p1_vs_2p53` | strnum/strnum | 0 | 0 | agree |
| `2p53_vs_2p53p1` | strnum/strnum | 0 | 0 | agree |
| `2p53p1_vs_2p53p2` | strnum/strnum | -1 | -1 | agree |
| `imax_eq` | strnum/strnum | 0 | 0 | agree |
| `imin_eq` | strnum/strnum | 0 | 0 | agree |
| `imax_vs_imaxm1` | strnum/strnum | 0 | 0 | agree |
| `two63_vs_imax` | strnum/strnum | 0 | 0 | agree |
| `negzero_vs_zero` | strnum/strnum | 0 | 0 | agree |
| `poszero_vs_negzero` | strnum/strnum | 0 | 0 | agree |
| `inf_vs_1` | string/strnum | 1 | 1 | agree |
| `pinf_vs_1` | strnum/strnum | -1 | 1 | DISAGREE |
| `ninf_vs_1` | strnum/strnum | -1 | -1 | agree |
| `nan_vs_1` | string/strnum | 1 | 1 | agree |
| `pnan_vs_1` | strnum/strnum | -1 | 0 | DISAGREE |
| `embed_nul_12_3_vs_12` | string/string | 0 | 1 | DISAGREE |
| `embed_nul_ab_c_vs_ab` | string/string | 0 | 1 | DISAGREE |
| `embed_nul_eq_both` | string/string | 0 | 0 | agree |
| `api_null_nz_a` | API fail | 2 | n/a | api |
| `api_null_nz_b` | API fail | 2 | n/a | api |
| `api_neg_a` | API fail | 2 | n/a | api |
| `api_neg_b` | API fail | 2 | n/a | api |

Agree=33 UnpinnedDisagree=0 PinnedDisagree=4 API_fail_ok=4

