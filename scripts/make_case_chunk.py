"""Writes datasets/re10k_cases/test: one pixelSplat-format chunk with the 12 scenes of the team's failure cases
(analysis/nl_dra.py CASES), cut from the RE10K test chunks, plus its index.json. The case scripts (nl_dra_cases.py,
nl_dra_showcase.py, nl_dra_oracle2.py, nl_geo.py, nl_geo_force.py) read the cases from this folder, because the slim chunks of scripts/slim_re10k.py drop
the frames that training and evaluation do not use.

Usage (from the repository root): python scripts/make_case_chunk.py RAW_TEST_DIR [OUT_DIR]
  RAW_TEST_DIR  folder with the raw RE10K test chunks (*.torch) that contain the 12 scenes (the full test set is safe)
  OUT_DIR       default datasets/re10k_cases/test
"""

import json
import re
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
src = (ROOT / "analysis/nl_dra.py").read_text(encoding="utf-8")
block = src[src.index("CASES = ("):src.index("CASE_KEYS")]
keys = {c.split(":")[0] for c in re.findall(r'"([0-9a-f]{16}:\d+)"', block)}

raw = Path(sys.argv[1])
out = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "datasets/re10k_cases/test"
out.mkdir(parents=True, exist_ok=True)
found = []
for chunk in sorted(raw.glob("*.torch")):
    found += [ex for ex in torch.load(chunk, weights_only=False) if ex["key"] in keys]
    if len(found) == len(keys):
        break
missing = keys - {ex["key"] for ex in found}
if missing:
    sys.exit(f"missing scenes: {sorted(missing)}")
torch.save(found, out / "000000.torch")
(out / "index.json").write_text(json.dumps({ex["key"]: "000000.torch" for ex in found}))
print(f"{len(found)} scenes -> {out}")
