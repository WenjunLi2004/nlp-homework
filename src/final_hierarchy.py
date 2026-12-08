"""期末大作业：标签层级 A/B/C 的训练与推理核心。

与实验阶段 model_bert.train_one 使用同一编码器、分类头、优化器与学习率调度，区别在于：
- 三组统一按三类验证集 Macro-F1 选检查点（C 先聚合九类验证概率）；
- 九类输出空间与标签顺序固定为官方层级，不随训练子集缺类而改变；
- 训练与选模阶段拿到的测试集不带任何金标字段，测试金标只在独立评估步骤读取；
- 每个种子都完整保存 val/test 的全部概率（B 两个头，C 九类及聚合后的三类）与最佳检查点。
"""
from __future__ import annotations

import copy
import hashlib
import json
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from common import get_logger, pick_device, set_seed
from evaluate import compute_metrics
from final_protocol import COARSE, FINE, HYPER, PARENT, PARENT_INDEX
from model_bert import PairClassifier, amp_setting, collate

log = get_logger("final")

FINE_ID = {f: i for i, f in enumerate(FINE)}
COARSE_ID = {c: i for i, c in enumerate(COARSE)}
PARENT_MATRIX = np.zeros((len(FINE), len(COARSE)))
PARENT_MATRIX[np.arange(len(FINE)), PARENT_INDEX] = 1.0
GOLD_COLUMNS = ("label", "label_id", "label_raw", "evasion_label")


class TaxonomyError(ValueError):
    pass


# ---------------------------------------------------------------- 标签与层级
def check_taxonomy(df: pd.DataFrame, split: str) -> dict:
    """逐行核对细类标签：缺失、未知或与父类冲突都直接报错，不丢样本、不按多数票改写。"""
    raw = df["evasion_label"]
    text = raw.astype(str).str.strip()
    missing = raw.isna() | text.eq("") | text.eq("nan") | text.eq("None")
    unknown = ~missing & ~text.isin(FINE)
    known = ~missing & ~unknown
    conflict = known & (text.map(PARENT) != df["label"])
    problems = {"missing": int(missing.sum()), "unknown": sorted(text[unknown].unique().tolist()),
                "conflict_rows": df.loc[conflict, "sample_id"].tolist()[:20], "n_conflict": int(conflict.sum())}
    if problems["missing"] or problems["unknown"] or problems["n_conflict"]:
        raise TaxonomyError(f"{split} 的细类标签与官方层级不一致：{problems}")
    counts = {f: int((text == f).sum()) for f in FINE}
    return {"split": split, "rows": int(len(df)), "fine_counts": counts,
            "absent_fine_labels": [f for f, n in counts.items() if n == 0],
            "parent_counts": {c: int((df["label"] == c).sum()) for c in COARSE}}


def hide_gold(df: pd.DataFrame) -> pd.DataFrame:
    """训练与选模阶段使用的测试集：去掉全部金标字段，只保留样本身份、分组与文本。"""
    return df.drop(columns=[c for c in GOLD_COLUMNS if c in df.columns]).copy()


def aggregate(p9: np.ndarray) -> np.ndarray:
    """九类概率按父类求和得到三类概率。"""
    return np.asarray(p9) @ PARENT_MATRIX


def hard_parent(p9: np.ndarray) -> np.ndarray:
    """硬路径：先取九类最大，再映射到父类。"""
    return np.asarray(PARENT_INDEX)[np.asarray(p9).argmax(1)]


# ---------------------------------------------------------------- 选模规则
class Selection:
    """三类验证集 Macro-F1 严格变大才更新；与最佳轮次相差 patience 轮未提升则停止。"""

    def __init__(self, patience: int):
        self.patience = patience; self.best_f1 = -1.0; self.best_epoch = -1

    def update(self, epoch: int, coarse_f1: float) -> str:
        if coarse_f1 > self.best_f1:
            self.best_f1, self.best_epoch = coarse_f1, epoch
            return "best"
        if epoch - self.best_epoch >= self.patience:
            return "stop"
        return "continue"


def replay_selection(history: list[dict], patience: int, key: str = "val_coarse_macro_f1") -> tuple[int, int]:
    """按记录的逐轮验证结果重演选模，返回 (最佳轮次, 停止轮次)，供核验使用。"""
    sel = Selection(patience); stop = history[-1]["epoch"]
    for h in history:
        if sel.update(h["epoch"], h[key]) == "stop":
            stop = h["epoch"]; break
    return sel.best_epoch, stop


# ---------------------------------------------------------------- 数据与模型
class PairData(Dataset):
    def __init__(self, df: pd.DataFrame, tok, max_length: int, with_gold: bool):
        self.ids = [tok(a, b, truncation="longest_first", max_length=max_length)["input_ids"]
                    for a, b in zip(df.text_a, df.text_b)]
        if with_gold:
            self.y = df["label_id"].to_numpy()
            self.f = df["evasion_label"].astype(str).str.strip().map(FINE_ID).to_numpy()
            assert not np.isnan(self.f.astype(float)).any()
        else:
            self.y = np.full(len(df), -100); self.f = np.full(len(df), -100)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        return self.ids[i], int(self.y[i]), int(self.f[i])


def default_model(group: str, hyper: dict):
    n_main = len(FINE) if group == "C" else len(COARSE)
    n_aux = len(FINE) if group == "B" else 0
    return PairClassifier(hyper["model_name"], n_main, n_aux, hyper["dropout"])


@torch.no_grad()
def predict_heads(model, loader, device, amp):
    model.eval()
    M, A = [], []
    for input_ids, mask, _, _ in loader:
        with torch.autocast("cuda", dtype=amp[1], enabled=amp[0]):
            logits, aux = model(input_ids.to(device), mask.to(device))
        M.append(torch.softmax(logits.float(), -1).cpu().numpy())
        if aux is not None:
            A.append(torch.softmax(aux.float(), -1).cpu().numpy())
    return np.vstack(M), (np.vstack(A) if A else None)


def coarse_from_main(group: str, main: np.ndarray) -> np.ndarray:
    return aggregate(main) if group == "C" else main


def frame_outputs(group: str, df: pd.DataFrame, main: np.ndarray, aux, with_gold: bool) -> pd.DataFrame:
    out = pd.DataFrame({"sample_id": df["sample_id"].to_numpy(), "url": df["group"].to_numpy()})
    if with_gold:
        out["gold_coarse"] = df["label"].to_numpy()
        out["gold_fine"] = df["evasion_label"].astype(str).str.strip().to_numpy()
    if group in ("A", "B"):
        for j, c in enumerate(COARSE):
            out[f"pm_{c}"] = main[:, j]
        out["pred_coarse"] = [COARSE[i] for i in main.argmax(1)]
    if group == "B":
        agg = aggregate(aux)
        for j, f in enumerate(FINE):
            out[f"pa_{f}"] = aux[:, j]
        for j, c in enumerate(COARSE):
            out[f"pag_{c}"] = agg[:, j]
        out["aux_pred_fine"] = [FINE[i] for i in aux.argmax(1)]
        out["aux_hard_parent"] = [COARSE[i] for i in hard_parent(aux)]
        out["aux_agg_parent"] = [COARSE[i] for i in agg.argmax(1)]
    if group == "C":
        agg = aggregate(main)
        for j, f in enumerate(FINE):
            out[f"pf_{f}"] = main[:, j]
        for j, c in enumerate(COARSE):
            out[f"pg_{c}"] = agg[:, j]
        out["pred_fine"] = [FINE[i] for i in main.argmax(1)]
        out["hard_parent"] = [COARSE[i] for i in hard_parent(main)]
        out["pred_coarse"] = [COARSE[i] for i in agg.argmax(1)]
    return out


def state_digest(state: dict) -> str:
    h = hashlib.sha256()
    for k in sorted(state):
        h.update(k.encode()); h.update(state[k].detach().cpu().float().numpy().tobytes())
    return h.hexdigest()


# ---------------------------------------------------------------- 单次训练
def train_group(group: str, seed: int, splits: dict, out_dir: Path, hyper: dict = HYPER,
                device: str | None = None, model_factory=None, max_epochs: int | None = None,
                max_length: int | None = None, save_checkpoint: bool = True) -> dict:
    """训练一组一个种子。splits["test"] 必须已经去掉金标字段。"""
    from transformers import AutoTokenizer, get_linear_schedule_with_warmup

    assert group in ("A", "B", "C"), group
    leaked = [c for c in GOLD_COLUMNS if c in splits["test"].columns]
    assert not leaked, f"训练阶段的测试集仍带金标字段：{leaked}"
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=False)
    t_start = time.perf_counter()
    set_seed(seed)
    device = device or pick_device()
    L = max_length or hyper["max_length"]; E = max_epochs or hyper["max_epochs"]
    tok = AutoTokenizer.from_pretrained(hyper["model_name"], revision=hyper["tokenizer_revision"])

    ds = {"train": PairData(splits["train"], tok, L, True), "val": PairData(splits["val"], tok, L, True),
          "test": PairData(splits["test"], tok, L, False)}
    pin = device == "cuda"
    mk = lambda d, bs, sh: DataLoader(d, batch_size=bs, shuffle=sh, pin_memory=pin,
                                      collate_fn=lambda b: collate(b, tok.pad_token_id))
    dl = {"train": mk(ds["train"], hyper["batch_size"], True),
          "val": mk(ds["val"], hyper["eval_batch_size"], False),
          "test": mk(ds["test"], hyper["eval_batch_size"], False)}
    amp = amp_setting(SimpleNamespace(amp=True), device)
    model = (model_factory or default_model)(group, hyper).to(device)

    ce = nn.CrossEntropyLoss()
    decay = [p for n, p in model.named_parameters() if not any(k in n for k in ("bias", "LayerNorm"))]
    no_decay = [p for n, p in model.named_parameters() if any(k in n for k in ("bias", "LayerNorm"))]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": hyper["weight_decay"]},
                             {"params": no_decay, "weight_decay": 0.0}], lr=hyper["lr"])
    total = len(dl["train"]) * E
    sched = get_linear_schedule_with_warmup(opt, int(total * hyper["warmup_ratio"]), total)
    scaler = torch.amp.GradScaler("cuda", enabled=(amp[0] and amp[1] is torch.float16))
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    y_val = splits["val"]["label_id"].to_numpy()
    f_val = splits["val"]["evasion_label"].astype(str).str.strip().map(FINE_ID).to_numpy()
    sel = Selection(hyper["patience"]); best_state = None; history = []
    t0 = time.perf_counter()
    for ep in range(1, E + 1):
        model.train()
        sums = {"loss": 0.0, "loss_coarse": 0.0, "loss_fine": 0.0}; n = 0
        for input_ids, mask, y, f in dl["train"]:
            input_ids, mask, y, f = input_ids.to(device), mask.to(device), y.to(device), f.to(device)
            with torch.autocast("cuda", dtype=amp[1], enabled=amp[0]):
                logits, aux = model(input_ids, mask)
                if group == "A":
                    lc = ce(logits, y); lf = torch.zeros((), device=device); loss = lc
                elif group == "B":
                    lc = ce(logits, y); lf = ce(aux, f); loss = lc + hyper["aux_weight"] * lf
                else:
                    lf = ce(logits, f); lc = torch.zeros((), device=device); loss = lf
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), hyper["max_grad_norm"])
            scaler.step(opt); scaler.update(); sched.step()
            k = len(y); n += k
            sums["loss"] += float(loss.detach()) * k
            sums["loss_coarse"] += float(lc.detach()) * k
            sums["loss_fine"] += float(lf.detach()) * k
        main, aux = predict_heads(model, dl["val"], device, amp)
        pc = coarse_from_main(group, main)
        mc = compute_metrics(y_val, pc.argmax(1), COARSE)
        rec = {"epoch": ep, **{k: round(v / n, 6) for k, v in sums.items()},
               "val_coarse_macro_f1": round(mc["macro_f1"], 6), "val_coarse_accuracy": round(mc["accuracy"], 6)}
        fine_p = main if group == "C" else aux
        if fine_p is not None:
            mf = compute_metrics(f_val, fine_p.argmax(1), FINE)
            rec.update(val_fine_macro_f1=round(mf["macro_f1"], 6), val_fine_accuracy=round(mf["accuracy"], 6))
        rec["elapsed_s"] = round(time.perf_counter() - t0, 1)
        decision = sel.update(ep, mc["macro_f1"]); rec["decision"] = decision
        history.append(rec)
        log.info("  [%s seed=%s] %s", group, seed, rec)
        if decision == "best":
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
        elif decision == "stop":
            log.info("  [%s seed=%s] 三类验证 Macro-F1 连续 %d 轮未提升，早停于第 %d 轮",
                     group, seed, hyper["patience"], ep)
            break
    train_seconds = time.perf_counter() - t0
    peak = torch.cuda.max_memory_allocated() / 2**30 if device == "cuda" else None

    model.load_state_dict(best_state)
    main_v, aux_v = predict_heads(model, dl["val"], device, amp)
    main_t, aux_t = predict_heads(model, dl["test"], device, amp)
    val_out = frame_outputs(group, splits["val"], main_v, aux_v, True)
    test_out = frame_outputs(group, splits["test"], main_t, aux_t, False)
    val_out.to_csv(out_dir/"val_predictions.csv", index=False, float_format="%.8f")
    test_out.to_csv(out_dir/"test_predictions.csv", index=False, float_format="%.8f")
    digest = state_digest(best_state)
    ckpt = None
    if save_checkpoint:
        ckpt = out_dir/"checkpoint.pt"
        torch.save({"state_dict": best_state, "group": group, "seed": seed, "coarse_labels": COARSE,
                    "fine_labels": FINE, "best_epoch": sel.best_epoch}, ckpt)
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    record = {"group": group, "seed": seed, "device": device,
              "precision": str(amp[1]).replace("torch.", "") if amp[0] else "float32",
              "hyper": {**hyper, "max_epochs": E, "max_length": L},
              "rows": {k: int(len(v)) for k, v in splits.items()},
              "coarse_labels": COARSE, "fine_labels": FINE, "parent_index": PARENT_INDEX,
              "history": history, "best_epoch": sel.best_epoch,
              "best_val_coarse_macro_f1": round(sel.best_f1, 6), "stopped_epoch": history[-1]["epoch"],
              "train_seconds": round(train_seconds, 1), "total_seconds": round(time.perf_counter() - t_start, 1),
              "peak_vram_gib": round(peak, 2) if peak else None,
              "n_params": int(sum(p.numel() for p in model.parameters())),
              "best_state_digest": digest,
              "files": {"val_predictions.csv": sha(out_dir/"val_predictions.csv"),
                        "test_predictions.csv": sha(out_dir/"test_predictions.csv"),
                        **({"checkpoint.pt": sha(ckpt)} if ckpt else {})}}
    (out_dir/"record.json").write_text(json.dumps(record, ensure_ascii=False, indent=2))
    log.info("[%s seed=%s] 最佳第 %d 轮，三类验证 Macro-F1 %.4f，训练 %.1f 秒",
             group, seed, sel.best_epoch, sel.best_f1, train_seconds)
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    return record
