"""What the public trial may read, by SHA-256, and where its files go. Fixed before the run."""
from __future__ import annotations

import hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TABLE, RECEIPT = HERE / "public_table.jsonl", HERE / "public_table_receipt.json"
STARTED, RESULT = HERE / "public_trial_started.json", HERE / "public_trial_result.json"

SLICES = {"data/benchmark/wide_enwiki/category_parent.tsv": "9be8d6b1fd6ccbee8c05f688d567bfc14b21b1db5d8d119189301fd9bdf1e526",
          "data/benchmark/wide_simplewiki/category_parent.tsv": "30cf1b04cf8a98d9f30f04be17abf44aa1049a84c37f267ef9af53c479be6e6a"}
GRAPH = "ccb45f37bb4f09c42dd6c80e3d94995fc8d85f829dd2ee20c778fe0d229fbd6a"
COUNTS = "c73b3696d2fbed39395d3be8f444591c183f7c7afc8f66e7093c21e24628b24e"
ENCODER = {          # intfloat/e5-small-v2 at parent_rules.REVISION, as in ../pearltrees_parent_rules/FREEZE.md
    "1_Pooling/config.json": "987f7a67a38fa564c849bb5d277c52ab9088a84368fc0be31a354125aebb12a0",
    "README.md": "0d57eda4766cc7ac045f2bf7e700286ea5a8360bb9b57278f67f9b8ef60b0b24",
    "config.json": "5dfb0363cd0243be179c03bcaafd1542d0fbb95e8cbcf575fff3e229342adc2f",
    "model.safetensors": "45bfa60070649aae2244fbc9d508537779b93b6f353c17b0f95ceccb1c5116c1",
    "modules.json": "c6e29747481e8b5dd2b58401966aeac910de39092f90cda9a704b1545f902b04",
    "sentence_bert_config.json": "948201d8329907aae938fa62f9ceeed53f5694dacc2b87b9f3b78b37ee986529",
    "special_tokens_map.json": "b6d346be366a7d1d48332dbc9fdf3bf8960b5d879522b7799ddba59e76237ee3",
    "tokenizer.json": "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
    "tokenizer_config.json": "ae83fa6ca0333117ff12606020af925d648667ef70d92ff7f27d781ba0ca4544",
    "vocab.txt": "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3"}
TABLE_CODE = ("pins.py", "public_examples.py", "feature_table.py", "../pearltrees_parent_rules/category_pool.py",
              "../pearltrees_parent_rules/parent_rules.py")
TRIAL_CODE = ("pins.py", "public_examples.py", "softmax.py", "trial.py")


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for part in iter(lambda: f.read(1 << 20), b""):
            h.update(part)
    return h.hexdigest()


def code(names):
    return {n: sha(HERE / n) for n in names}


def wrong_slices():
    return [n for n, h in SLICES.items() if sha(ROOT / n) != h]
