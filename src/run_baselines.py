"""跑通多数类基线与 TF-IDF + LR。"""
import sys

sys.path.insert(0, __file__.rsplit("/", 1)[0])

from data import load_task
from model_tfidf import run, run_majority

if __name__ == "__main__":
    task = sys.argv[1] if len(sys.argv) > 1 else "qevasion"
    tag = "" if task == "qevasion" else f"{task}_"
    splits, spec, rep = load_task(task)
    run_majority(splits, spec, tag)
    run(splits, spec, tag)
