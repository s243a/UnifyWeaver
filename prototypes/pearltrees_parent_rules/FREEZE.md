# Freezes set aside

Neither of these was scored, and neither will be. The third freeze is the one that counts, and it's recorded in
[`RESULT.md`](RESULT.md).

## The second freeze

On January 1, 2027, the version in the plan was locked at `3ba2d8a97870df2b7ff92bc7d822589c46cccc82`: 100 older folders, 28 of
them in the second view, and 5 from the old account. SHA-256 of its manifest:
`87819703aa5dedb84cdb1d7c5273727e93056b2d29feed4b27eba0820388f0f4`.

Before any score, a check of dates showed that its second view counted parent folders made after the tested folder was filed.
Those could not have been choices at the time. The view now takes only folders with an earlier date. The 100 folders, the 5
and every rule stay the same.

## The first version's freeze

**These 100 folders were never scored and never will be.** On January 1, 2027, they were locked for the first version of the
test, which took its candidates from John's shortcuts. That evening, before any score, John said that an AI assistant had
filed some folders recently, and he asked for older folders that match Wikipedia category pages. So the
[plan](../../docs/proposals/PEARLTREES_PARENT_TEST_PLAN.md) changed. This page stays as the record of what was locked.

The new version gets a freeze of its own.

- **Structure check:** run once. Every total matched the plan.
- **Freeze:** run once, on 100 folders, with the code at `e26d7355ae2dd605a76f8685f9013df9cf763893`.
- **SHA-256 of the manifest:** `c6cf90ad823628b01396b0fdb97b12a8d27aad740362271708baf4ccea087211`

The manifest itself stays private. It holds hashes of the export, the candidates and the answers, and those could be used
to test guesses about private data. It also holds a random mark, so the hash above fixes all of them without giving them
away.

### Encoder

`intfloat/e5-small-v2` at revision `ffb93f3bd4047442299a41ebb6fa998a38507c52`, run on the processor.

| File | SHA-256 |
|---|---|
| `1_Pooling/config.json` | `987f7a67a38fa564c849bb5d277c52ab9088a84368fc0be31a354125aebb12a0` |
| `README.md` | `0d57eda4766cc7ac045f2bf7e700286ea5a8360bb9b57278f67f9b8ef60b0b24` |
| `config.json` | `5dfb0363cd0243be179c03bcaafd1542d0fbb95e8cbcf575fff3e229342adc2f` |
| `model.safetensors` | `45bfa60070649aae2244fbc9d508537779b93b6f353c17b0f95ceccb1c5116c1` |
| `modules.json` | `c6e29747481e8b5dd2b58401966aeac910de39092f90cda9a704b1545f902b04` |
| `sentence_bert_config.json` | `948201d8329907aae938fa62f9ceeed53f5694dacc2b87b9f3b78b37ee986529` |
| `special_tokens_map.json` | `b6d346be366a7d1d48332dbc9fdf3bf8960b5d879522b7799ddba59e76237ee3` |
| `tokenizer.json` | `d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66` |
| `tokenizer_config.json` | `ae83fa6ca0333117ff12606020af925d648667ef70d92ff7f27d781ba0ca4544` |
| `vocab.txt` | `07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3` |

Versions: numpy 2.2.6, python 3.10.12, sentence-transformers 5.6.1, tokenizers 0.22.2, torch 2.13.0, transformers 5.14.1.
