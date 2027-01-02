# Stage A2e signed-special operator matrix (characterization only)

Field spellings exercised (stdin `FS=:`): `+nan`, `-nan`, `NAN`, `nan`,
`+inf`, `-inf`, `-INF`, `inf`, and `-inf` vs `-5`.

Hybrid three-way sign cannot represent unordered NaN. Mapping a sign
through `< <= == != >= >` is shown for transparency; **do not claim
signed-special parity** from agreement of a collapsed sign.
A2a `@wam_awk_numeric_start` policy is unchanged in A2e.

| cell | op | order | typeof L/R | gawk_bool | hybrid_sign | hybrid_as_op | note |
|------|----|-------|------------|-----------|------------:|:------------:|------|
| `pnan` | `<` | LR | strnum/strnum | 0 | -1 | true | A2a reject/lexical |
| `pnan` | `<` | RL | strnum/strnum | 0 | 1 | false |  |
| `pnan` | `<=` | LR | strnum/strnum | 0 | -1 | true | A2a reject/lexical |
| `pnan` | `<=` | RL | strnum/strnum | 0 | 1 | false |  |
| `pnan` | `==` | LR | strnum/strnum | 0 | -1 | false |  |
| `pnan` | `==` | RL | strnum/strnum | 0 | 1 | false |  |
| `pnan` | `!=` | LR | strnum/strnum | 1 | -1 | true |  |
| `pnan` | `!=` | RL | strnum/strnum | 1 | 1 | true |  |
| `pnan` | `>=` | LR | strnum/strnum | 0 | -1 | false |  |
| `pnan` | `>=` | RL | strnum/strnum | 0 | 1 | true |  |
| `pnan` | `>` | LR | strnum/strnum | 0 | -1 | false |  |
| `pnan` | `>` | RL | strnum/strnum | 0 | 1 | true |  |
| `nnan` | `<` | LR | strnum/strnum | 0 | -1 | true | A2a reject/lexical |
| `nnan` | `<` | RL | strnum/strnum | 0 | 1 | false |  |
| `nnan` | `<=` | LR | strnum/strnum | 0 | -1 | true | A2a reject/lexical |
| `nnan` | `<=` | RL | strnum/strnum | 0 | 1 | false |  |
| `nnan` | `==` | LR | strnum/strnum | 0 | -1 | false |  |
| `nnan` | `==` | RL | strnum/strnum | 0 | 1 | false |  |
| `nnan` | `!=` | LR | strnum/strnum | 1 | -1 | true |  |
| `nnan` | `!=` | RL | strnum/strnum | 1 | 1 | true |  |
| `nnan` | `>=` | LR | strnum/strnum | 0 | -1 | false |  |
| `nnan` | `>=` | RL | strnum/strnum | 0 | 1 | true |  |
| `nnan` | `>` | LR | strnum/strnum | 0 | -1 | false |  |
| `nnan` | `>` | RL | strnum/strnum | 0 | 1 | true |  |
| `NAN` | `<` | LR | string/strnum | 0 | 1 | false |  |
| `NAN` | `<` | RL | strnum/string | 1 | -1 | true |  |
| `NAN` | `<=` | LR | string/strnum | 0 | 1 | false |  |
| `NAN` | `<=` | RL | strnum/string | 1 | -1 | true |  |
| `NAN` | `==` | LR | string/strnum | 0 | 1 | false |  |
| `NAN` | `==` | RL | strnum/string | 0 | -1 | false |  |
| `NAN` | `!=` | LR | string/strnum | 1 | 1 | true |  |
| `NAN` | `!=` | RL | strnum/string | 1 | -1 | true |  |
| `NAN` | `>=` | LR | string/strnum | 1 | 1 | true |  |
| `NAN` | `>=` | RL | strnum/string | 0 | -1 | false |  |
| `NAN` | `>` | LR | string/strnum | 1 | 1 | true |  |
| `NAN` | `>` | RL | strnum/string | 0 | -1 | false |  |
| `nan` | `<` | LR | string/strnum | 0 | 1 | false |  |
| `nan` | `<` | RL | strnum/string | 1 | -1 | true |  |
| `nan` | `<=` | LR | string/strnum | 0 | 1 | false |  |
| `nan` | `<=` | RL | strnum/string | 1 | -1 | true |  |
| `nan` | `==` | LR | string/strnum | 0 | 1 | false |  |
| `nan` | `==` | RL | strnum/string | 0 | -1 | false |  |
| `nan` | `!=` | LR | string/strnum | 1 | 1 | true |  |
| `nan` | `!=` | RL | strnum/string | 1 | -1 | true |  |
| `nan` | `>=` | LR | string/strnum | 1 | 1 | true |  |
| `nan` | `>=` | RL | strnum/string | 0 | -1 | false |  |
| `nan` | `>` | LR | string/strnum | 1 | 1 | true |  |
| `nan` | `>` | RL | strnum/string | 0 | -1 | false |  |
| `pinf` | `<` | LR | strnum/strnum | 0 | -1 | true | A2a reject/lexical |
| `pinf` | `<` | RL | strnum/strnum | 1 | 1 | false |  |
| `pinf` | `<=` | LR | strnum/strnum | 0 | -1 | true | A2a reject/lexical |
| `pinf` | `<=` | RL | strnum/strnum | 1 | 1 | false |  |
| `pinf` | `==` | LR | strnum/strnum | 0 | -1 | false |  |
| `pinf` | `==` | RL | strnum/strnum | 0 | 1 | false |  |
| `pinf` | `!=` | LR | strnum/strnum | 1 | -1 | true |  |
| `pinf` | `!=` | RL | strnum/strnum | 1 | 1 | true |  |
| `pinf` | `>=` | LR | strnum/strnum | 1 | -1 | false | A2a reject/lexical |
| `pinf` | `>=` | RL | strnum/strnum | 0 | 1 | true |  |
| `pinf` | `>` | LR | strnum/strnum | 1 | -1 | false | A2a reject/lexical |
| `pinf` | `>` | RL | strnum/strnum | 0 | 1 | true |  |
| `ninf` | `<` | LR | strnum/strnum | 1 | -1 | true |  |
| `ninf` | `<` | RL | strnum/strnum | 0 | 1 | false |  |
| `ninf` | `<=` | LR | strnum/strnum | 1 | -1 | true |  |
| `ninf` | `<=` | RL | strnum/strnum | 0 | 1 | false |  |
| `ninf` | `==` | LR | strnum/strnum | 0 | -1 | false |  |
| `ninf` | `==` | RL | strnum/strnum | 0 | 1 | false |  |
| `ninf` | `!=` | LR | strnum/strnum | 1 | -1 | true |  |
| `ninf` | `!=` | RL | strnum/strnum | 1 | 1 | true |  |
| `ninf` | `>=` | LR | strnum/strnum | 0 | -1 | false |  |
| `ninf` | `>=` | RL | strnum/strnum | 1 | 1 | true |  |
| `ninf` | `>` | LR | strnum/strnum | 0 | -1 | false |  |
| `ninf` | `>` | RL | strnum/strnum | 1 | 1 | true |  |
| `nINF` | `<` | LR | strnum/strnum | 1 | -1 | true |  |
| `nINF` | `<` | RL | strnum/strnum | 0 | 1 | false |  |
| `nINF` | `<=` | LR | strnum/strnum | 1 | -1 | true |  |
| `nINF` | `<=` | RL | strnum/strnum | 0 | 1 | false |  |
| `nINF` | `==` | LR | strnum/strnum | 0 | -1 | false |  |
| `nINF` | `==` | RL | strnum/strnum | 0 | 1 | false |  |
| `nINF` | `!=` | LR | strnum/strnum | 1 | -1 | true |  |
| `nINF` | `!=` | RL | strnum/strnum | 1 | 1 | true |  |
| `nINF` | `>=` | LR | strnum/strnum | 0 | -1 | false |  |
| `nINF` | `>=` | RL | strnum/strnum | 1 | 1 | true |  |
| `nINF` | `>` | LR | strnum/strnum | 0 | -1 | false |  |
| `nINF` | `>` | RL | strnum/strnum | 1 | 1 | true |  |
| `inf` | `<` | LR | string/strnum | 0 | 1 | false |  |
| `inf` | `<` | RL | strnum/string | 1 | -1 | true |  |
| `inf` | `<=` | LR | string/strnum | 0 | 1 | false |  |
| `inf` | `<=` | RL | strnum/string | 1 | -1 | true |  |
| `inf` | `==` | LR | string/strnum | 0 | 1 | false |  |
| `inf` | `==` | RL | strnum/string | 0 | -1 | false |  |
| `inf` | `!=` | LR | string/strnum | 1 | 1 | true |  |
| `inf` | `!=` | RL | strnum/string | 1 | -1 | true |  |
| `inf` | `>=` | LR | string/strnum | 1 | 1 | true |  |
| `inf` | `>=` | RL | strnum/string | 0 | -1 | false |  |
| `inf` | `>` | LR | string/strnum | 1 | 1 | true |  |
| `inf` | `>` | RL | strnum/string | 0 | -1 | false |  |
| `ninf_vs_nm5` | `<` | LR | strnum/strnum | 1 | 1 | false |  |
| `ninf_vs_nm5` | `<` | RL | strnum/strnum | 0 | -1 | true |  |
| `ninf_vs_nm5` | `<=` | LR | strnum/strnum | 1 | 1 | false |  |
| `ninf_vs_nm5` | `<=` | RL | strnum/strnum | 0 | -1 | true |  |
| `ninf_vs_nm5` | `==` | LR | strnum/strnum | 0 | 1 | false |  |
| `ninf_vs_nm5` | `==` | RL | strnum/strnum | 0 | -1 | false |  |
| `ninf_vs_nm5` | `!=` | LR | strnum/strnum | 1 | 1 | true |  |
| `ninf_vs_nm5` | `!=` | RL | strnum/strnum | 1 | -1 | true |  |
| `ninf_vs_nm5` | `>=` | LR | strnum/strnum | 0 | 1 | true |  |
| `ninf_vs_nm5` | `>=` | RL | strnum/strnum | 1 | -1 | false |  |
| `ninf_vs_nm5` | `>` | LR | strnum/strnum | 0 | 1 | true |  |
| `ninf_vs_nm5` | `>` | RL | strnum/strnum | 1 | -1 | false |  |
