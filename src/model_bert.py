"""基线B-2：RoBERTa 句对微调，以及三项针对本任务的改进。

基础版本就是最朴素的句对分类：``<s> question </s></s> answer </s>`` 过
编码器，取 CLS 位置做三分类，交叉熵训练。

改进版本叠加三件事，每一件都对应 EDA 里看到的一个具体现象：

1. **类别加权交叉熵** —— Ambivalent Reply 占训练集 59%，Clear Non-Reply
   只占 10.5%，不加权时少数类会被直接放弃；主指标是 Macro-F1，放弃少数
   类的代价极大。
2. **回答头尾截断** —— 回答中位数 191 词、37% 超过 256 词，普通截断会把
   回答结尾整段丢掉，而"最后到底给没给答案"往往就落在结尾。参考
   Sun et al. (2019) 对长文本微调的处理，保留前 3/4 与后 1/4 的预算。
3. **细粒度回避标签多任务** —— 数据集自带 9 类 evasion_label（Explicit /
   Dodging / Deflection / ...），它正是三分类主标签的下位划分。把它作为
   辅助头联合训练，等价于给模型一份更细的监督信号，这也是 Thomas et al.
   (2024) 提出该分类体系的初衷。
"""
from __future__ import annotations

import copy
import time
from dataclasses import asdict, dataclass, field

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

from common import METRIC_DIR, dump_json, get_logger, pick_device, set_seed, pinned_revision
from evaluate import compute_metrics, plot_confusion, record, save_predictions

log = get_logger("bert")


@dataclass
class BertConfig:
    model_name: str = "roberta-base"
    max_length: int = 256
    lr: float = 2e-5
    epochs: int = 4
    batch_size: int = 16
    eval_batch_size: int = 64
    warmup_ratio: float = 0.1
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0
    dropout: float = 0.1
    patience: int = 2
    seed: int = 42
    # CUDA 上默认开混合精度：显存减半、速度约翻倍；非 CUDA 设备自动忽略。
    # 需要和 mps/cpu 上的 fp32 结果逐位对齐时用 --no-amp 关掉。
    amp: bool = True
    # ---- 三项改进开关 ----
    class_weighted: bool = False
    head_tail: bool = False
    aux_taxonomy: bool = False
    aux_weight: float = 0.3
    head_ratio: float = 0.75
    max_question_tokens: int = 64
    aux_labels: list[str] = field(default_factory=list)


# ---------------------------------------------------------------- 数据


def _special_overhead(tok) -> int:
    """句对编码里特殊符号占掉的位置数（RoBERTa 是 4，BERT 是 3）。"""
    return len(tok("x", "y", add_special_tokens=True)["input_ids"]) - 2


def _pair_ids(tok, a: str, b: str, cfg: BertConfig, overhead: int) -> list[int]:
    """构造句对 input_ids。

    普通模式交给分词器的 longest_first 截断；头尾模式先按 token 预算把
    回答裁成"开头 + 结尾"，再走一次正常的句对编码，避免尾部信息被整段丢弃。
    """
    if not cfg.head_tail:
        return tok(a, b, truncation="longest_first", max_length=cfg.max_length)["input_ids"]

    a_ids = tok(a, add_special_tokens=False)["input_ids"][: cfg.max_question_tokens]
    b_ids = tok(b, add_special_tokens=False)["input_ids"]
    budget = max(cfg.max_length - len(a_ids) - overhead, 8)
    if len(b_ids) > budget:
        head = int(budget * cfg.head_ratio)
        tail = budget - head
        b_ids = b_ids[:head] + (b_ids[-tail:] if tail > 0 else [])
    a_text = tok.decode(a_ids, skip_special_tokens=True)
    b_text = tok.decode(b_ids, skip_special_tokens=True)
    return tok(a_text, b_text, truncation="longest_first", max_length=cfg.max_length)["input_ids"]


class PairDataset(Dataset):
    def __init__(self, df, tok, cfg: BertConfig, aux_map: dict | None = None):
        ov = _special_overhead(tok)
        self.ids = [_pair_ids(tok, a, b, cfg, ov) for a, b in zip(df.text_a, df.text_b)]
        self.y = df.label_id.to_numpy()
        if aux_map is not None and "evasion_label" in df.columns:
            raw = df.evasion_label.astype(str).str.strip()
            self.aux = np.array([aux_map.get(v, -100) for v in raw])
        else:
            self.aux = np.full(len(df), -100)
        self.pad = tok.pad_token_id

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        return self.ids[i], int(self.y[i]), int(self.aux[i])


def collate(batch, pad_id):
    ids, y, aux = zip(*batch)
    n = max(len(x) for x in ids)
    input_ids = torch.full((len(ids), n), pad_id, dtype=torch.long)
    mask = torch.zeros((len(ids), n), dtype=torch.long)
    for i, seq in enumerate(ids):
        input_ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
        mask[i, : len(seq)] = 1
    return input_ids, mask, torch.tensor(y), torch.tensor(aux)


# ---------------------------------------------------------------- 模型


class PairClassifier(nn.Module):
    """共享编码器 + 主分类头（+ 可选的细粒度辅助头）。"""

    def __init__(self, model_name: str, n_labels: int, n_aux: int = 0, dropout: float = 0.1):
        super().__init__()
        from transformers import AutoConfig, AutoModel

        conf = AutoConfig.from_pretrained(model_name, revision=pinned_revision(model_name))
        self.encoder = AutoModel.from_pretrained(model_name, revision=pinned_revision(model_name))
        h = conf.hidden_size
        self.dropout = nn.Dropout(dropout)
        self.head = nn.Linear(h, n_labels)
        self.aux_head = nn.Linear(h, n_aux) if n_aux else None

    def forward(self, input_ids, attention_mask):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        cls = self.dropout(out.last_hidden_state[:, 0])
        logits = self.head(cls)
        aux = self.aux_head(cls) if self.aux_head is not None else None
        return logits, aux


# ---------------------------------------------------------------- 训练


def amp_setting(cfg, device):
    """只有 CUDA 才开混合精度；Ada / Ampere 及以上用 bf16（不需要 GradScaler），
    更老的卡退回 fp16 + GradScaler。返回 (是否启用, dtype)。"""
    if not getattr(cfg, "amp", False) or device != "cuda":
        return False, torch.float32
    return True, (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16)


@torch.no_grad()
def predict(model, loader, device, amp=(False, torch.float32)):
    model.eval()
    use_amp, dtype = amp
    P = []
    for input_ids, mask, _, _ in loader:
        with torch.autocast("cuda", dtype=dtype, enabled=use_amp):
            logits, _ = model(input_ids.to(device), mask.to(device))
        P.append(torch.softmax(logits.float(), -1).cpu().numpy())
    return np.vstack(P)


def train_one(splits, spec, cfg: BertConfig, name: str, save_artifacts: bool = True,
              save_state_path=None):
    from transformers import AutoTokenizer, get_linear_schedule_with_warmup

    set_seed(cfg.seed)
    device = pick_device()
    tok = AutoTokenizer.from_pretrained(cfg.model_name, revision=pinned_revision(cfg.model_name))

    aux_map = None
    if cfg.aux_taxonomy and "evasion_label" in splits["train"].columns:
        col = splits["train"].get("evasion_label")
        vals = sorted(v for v in col.astype(str).str.strip().unique() if v) if col is not None else []
        aux_map = {v: i for i, v in enumerate(vals)}
        cfg.aux_labels = vals
        log.info("辅助任务标签 %d 类: %s", len(vals), vals)

    ds = {k: PairDataset(v, tok, cfg, aux_map) for k, v in splits.items()}
    pin = device == "cuda"
    dl = {
        "train": DataLoader(ds["train"], batch_size=cfg.batch_size, shuffle=True,
                            collate_fn=lambda b: collate(b, tok.pad_token_id), pin_memory=pin),
        "val": DataLoader(ds["val"], batch_size=cfg.eval_batch_size, shuffle=False,
                          collate_fn=lambda b: collate(b, tok.pad_token_id), pin_memory=pin),
        "test": DataLoader(ds["test"], batch_size=cfg.eval_batch_size, shuffle=False,
                           collate_fn=lambda b: collate(b, tok.pad_token_id), pin_memory=pin),
    }
    amp = amp_setting(cfg, device)
    if amp[0]:
        log.info("混合精度已启用：%s", str(amp[1]).replace("torch.", ""))

    model = PairClassifier(cfg.model_name, len(spec.labels),
                           len(aux_map) if aux_map else 0, cfg.dropout).to(device)

    if cfg.class_weighted:
        cnt = np.bincount(splits["train"].label_id.to_numpy(), minlength=len(spec.labels))
        w = torch.tensor(len(splits["train"]) / (len(spec.labels) * np.maximum(cnt, 1)),
                         dtype=torch.float, device=device)
        log.info("类别权重 %s", np.round(w.cpu().numpy(), 3).tolist())
    else:
        w = None
    loss_main = nn.CrossEntropyLoss(weight=w)
    loss_aux = nn.CrossEntropyLoss(ignore_index=-100)

    decay = [p for n_, p in model.named_parameters() if not any(k in n_ for k in ("bias", "LayerNorm"))]
    no_decay = [p for n_, p in model.named_parameters() if any(k in n_ for k in ("bias", "LayerNorm"))]
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": cfg.weight_decay},
         {"params": no_decay, "weight_decay": 0.0}], lr=cfg.lr)
    total = len(dl["train"]) * cfg.epochs
    sched = get_linear_schedule_with_warmup(opt, int(total * cfg.warmup_ratio), total)

    # bf16 不需要缩放；fp16 才需要 GradScaler，关闭时它的方法全是空操作
    scaler = torch.amp.GradScaler("cuda", enabled=(amp[0] and amp[1] is torch.float16))

    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()

    best = {"macro_f1": -1.0, "epoch": -1, "state": None}
    history, t0 = [], time.perf_counter()
    for ep in range(1, cfg.epochs + 1):
        model.train()
        run_loss, n = 0.0, 0
        for input_ids, mask, y, aux in dl["train"]:
            input_ids, mask, y, aux = (input_ids.to(device), mask.to(device),
                                       y.to(device), aux.to(device))
            with torch.autocast("cuda", dtype=amp[1], enabled=amp[0]):
                logits, aux_logits = model(input_ids, mask)
                loss = loss_main(logits, y)
                if aux_logits is not None and (aux >= 0).any():
                    loss = loss + cfg.aux_weight * loss_aux(aux_logits, aux)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
            scaler.step(opt)
            scaler.update()
            sched.step()
            run_loss += float(loss.detach()) * len(y)
            n += len(y)
        pv = predict(model, dl["val"], device, amp)
        mv = compute_metrics(splits["val"].label_id.to_numpy(), pv.argmax(1), spec.labels)
        history.append({"epoch": ep, "train_loss": round(run_loss / n, 4),
                        "val_macro_f1": round(mv["macro_f1"], 4),
                        "val_accuracy": round(mv["accuracy"], 4),
                        "elapsed_s": round(time.perf_counter() - t0, 1)})
        log.info("  [%s] %s", name, history[-1])
        if mv["macro_f1"] > best["macro_f1"]:
            best = {"macro_f1": mv["macro_f1"], "epoch": ep,
                    "state": copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})}
        elif ep - best["epoch"] >= cfg.patience:
            log.info("  [%s] 验证集 Macro-F1 连续 %d 轮未提升，早停于 epoch %d", name, cfg.patience, ep)
            break
    train_seconds = time.perf_counter() - t0
    peak_gb = torch.cuda.max_memory_allocated() / 2**30 if device == "cuda" else None
    if peak_gb:
        log.info("  [%s] 峰值显存 %.2f GiB", name, peak_gb)

    model.load_state_dict(best["state"])
    proba = predict(model, dl["test"], device, amp)
    pred = proba.argmax(1)
    m = compute_metrics(splits["test"].label_id.to_numpy(), pred, spec.labels)
    log.info("[%s] test Macro-F1=%.4f Acc=%.4f (best epoch %d, %.1f s)",
             name, m["macro_f1"], m["accuracy"], best["epoch"], train_seconds)

    if save_artifacts:
        record(name, "test", m,
               {"config": asdict(cfg), "revision": pinned_revision(cfg.model_name),
                "fit_rows": len(splits["train"]), "validation_rows": len(splits["val"]),
                "selection_protocol": "fixed_train_val_macro_f1", "device": device, "best_epoch": best["epoch"],
                "best_val_macro_f1": round(best["macro_f1"], 4),
                "train_seconds": round(train_seconds, 1), "history": history,
                "peak_vram_gib": round(peak_gb, 2) if peak_gb else None,
                "n_params": int(sum(p.numel() for p in model.parameters()))})
        save_predictions(splits["test"], pred, proba, spec.labels, name)
        plot_confusion(m["confusion_matrix"], spec.labels,
                       f"{name} 在 {spec.name} 测试集上的混淆矩阵", f"fig_cm_{name}.png")
    if save_state_path is not None:
        torch.save({"state_dict": best["state"], "config": asdict(cfg),
                    "labels": spec.labels, "task": spec.name}, save_state_path)
        log.info("[%s] 权重已保存到 %s", name, save_state_path)
    return m, history, best["epoch"], train_seconds, model, tok


def run_multi_seed(splits, spec, cfg: BertConfig, name: str, seeds=(42, 2023, 20240101),
                   save_state_path=None):
    """多次运行并给出均值与标准差，第一颗种子的产物作为代表落盘。"""
    runs = []
    for i, s in enumerate(seeds):
        c = copy.deepcopy(cfg)
        c.seed = s
        m, hist, ep, secs, model, tok = train_one(
            splits, spec, c, name if i == 0 else f"{name}_seed{s}", save_artifacts=True,
            save_state_path=save_state_path if i == 0 else None)
        runs.append({"seed": s, "macro_f1": m["macro_f1"], "accuracy": m["accuracy"],
                     "macro_precision": m["macro_precision"], "macro_recall": m["macro_recall"],
                     "best_epoch": ep, "train_seconds": round(secs, 1)})
        dump_json({"model": name, "completed_runs": runs}, METRIC_DIR / f"progress_{name}.json")
        if i == 0:
            first = (m, model, tok)
        else:
            del model
    f1s = [r["macro_f1"] for r in runs]
    accs = [r["accuracy"] for r in runs]
    summary = {
        "model": name, "seeds": list(seeds), "runs": runs,
        "macro_f1_mean": round(float(np.mean(f1s)), 4),
        "macro_f1_std": round(float(np.std(f1s)), 4),
        "accuracy_mean": round(float(np.mean(accs)), 4),
        "accuracy_std": round(float(np.std(accs)), 4),
    }
    dump_json(summary, METRIC_DIR / f"multiseed_{name}.json")
    log.info("[%s] 三次运行 Macro-F1 = %.4f ± %.4f", name, summary["macro_f1_mean"],
             summary["macro_f1_std"])
    return summary, first
