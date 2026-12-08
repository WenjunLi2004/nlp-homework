"""导出按规则挑选的案例在官方数据中的问答原文（固定 revision，逐行按样本编号取），供论文与讲稿引用。

用法：python src/final_case_texts.py runs/final-hierarchy-20260929
"""
import json
import sys
from pathlib import Path

import pandas as pd
from datasets import load_dataset

run = Path(sys.argv[1]).resolve()
revision = json.loads((run/"protocol.json").read_text())["data"]["revision"]
ds = load_dataset("ailsntua/QEvasion", revision=revision)
sel = pd.read_csv(run/"evaluation/cases_selected.csv")
out = {}
for sid in sel.sample_id:
    split, row = sid.split(":")[1], int(sid.split(":")[2])
    r = ds[split][row]
    out[sid] = {"question": r["question"], "interview_question": r["interview_question"],
                "interview_answer": " ".join(r["interview_answer"].split()), "clarity_label": r["clarity_label"]}
(run/"evaluation/cases_text.json").write_text(json.dumps({"revision": revision, "cases": out}, ensure_ascii=False, indent=2))
print(len(out), "条案例原文已导出")
