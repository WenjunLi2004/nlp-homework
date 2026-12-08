"""数据加载、清洗、划分。

对外只暴露 :func:`load_task`：给定任务名，返回 ``{"train"/"val"/"test": DataFrame}``，
每张表的列固定为 ``text_a, text_b, label, label_id, group`` 加上该任务声明保留的分析字段。
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, StratifiedShuffleSplit

from adapters import TaskSpec, _clean, get_spec
from common import CACHE_DIR, SEED, dump_json, get_logger, pinned_revision

log = get_logger("data")

VAL_RATIO = 0.20


def _to_frame(hf_split, spec: TaskSpec) -> pd.DataFrame:
    raw = hf_split.to_pandas()
    df = pd.DataFrame(
        {
            "text_a": raw[spec.text_a].map(_clean),
            "text_b": raw[spec.text_b].map(_clean),
            "label_raw": raw[spec.label_field],
        }
    )
    df["source_row"] = np.arange(len(raw))
    if spec.group_field and spec.group_field in raw.columns:
        df["group"] = raw[spec.group_field].map(_clean)
    else:
        df["group"] = ""
    for f in spec.keep_fields:
        if f in raw.columns:
            df[f] = raw[f]
    return df


def _audit(df: pd.DataFrame, spec: TaskSpec, split: str) -> dict:
    """先体检再清洗：任何删除动作都必须留下可追溯的计数。"""
    rep = {
        "split": split,
        "n_raw": int(len(df)),
        "empty_text_a": int((df.text_a.str.len() == 0).sum()),
        "empty_text_b": int((df.text_b.str.len() == 0).sum()),
        "missing_core_rows": int(((df.text_a.str.len() == 0) | (df.text_b.str.len() == 0) | df.label_raw.isna() | (df.label_raw.astype(str).str.strip() == "")).sum()),
        "null_label": int(df.label_raw.isna().sum() + (df.label_raw.astype(str).str.strip() == "").sum()),
        "unmapped_label": sorted(
            {str(v) for v in df.label_raw.unique() if v not in spec.label_map}
        ),
        "dup_pairs": int(df.duplicated(subset=["text_a", "text_b"]).sum()),
    }
    # 重复问答对里，标签是否自相矛盾——这是真正需要处理的噪声
    d = df[df.duplicated(subset=["text_a", "text_b"], keep=False)]
    if len(d):
        conflict = d.groupby(["text_a", "text_b"])["label_raw"].nunique()
        rep["dup_groups"] = int(len(conflict))
        rep["dup_groups_label_conflict"] = int((conflict > 1).sum())
    else:
        rep["dup_groups"] = 0
        rep["dup_groups_label_conflict"] = 0
    rep["len_a_mean_chars"] = round(float(df.text_a.str.len().mean()), 1)
    rep["len_b_mean_chars"] = round(float(df.text_b.str.len().mean()), 1)
    rep["len_a_mean_words"] = round(float(df.text_a.str.split().map(len).mean()), 1)
    rep["len_b_mean_words"] = round(float(df.text_b.str.split().map(len).mean()), 1)
    rep["n_groups"] = int(df.loc[df.group != "", "group"].nunique())
    return rep


def _clean_frame(df: pd.DataFrame, spec: TaskSpec) -> pd.DataFrame:
    n0 = len(df)
    df = df[df.label_raw.map(lambda v: v in spec.label_map)].copy()
    df = df[(df.text_a.str.len() > 0) & (df.text_b.str.len() > 0)].copy()
    # 完全重复(问、答、标签三者相同)属于冗余，去重只保留首条；
    # 标签冲突的重复对同时删除，避免把噪声当监督信号。
    key = ["text_a", "text_b"]
    conflict_mask = df.groupby(key)["label_raw"].transform("nunique") > 1
    df = df[~conflict_mask]
    df = df.drop_duplicates(subset=key, keep="first")
    df["label"] = df.label_raw.map(spec.label_map)
    df["label_id"] = df.label.map({l: i for i, l in enumerate(spec.labels)})
    df = df.drop(columns=["label_raw"]).reset_index(drop=True)
    log.info("  清洗 %s: %d -> %d 条", spec.name, n0, len(df))
    return df


def _split_val(train: pd.DataFrame, spec: TaskSpec, seed: int = SEED):
    """从 train 切出验证集。

    有分组字段(同一场采访)时按组切分，杜绝同一访谈的问答同时落进
    train 与 val 造成的信息泄漏；没有分组字段时退化为分层随机切分。
    """
    has_group = (train.group != "").any()
    if has_group:
        splitter = GroupShuffleSplit(n_splits=1, test_size=VAL_RATIO, random_state=seed)
        tr_idx, va_idx = next(splitter.split(train, train.label_id, groups=train.group))
        mode = "GroupShuffleSplit(by group)"
    else:
        splitter = StratifiedShuffleSplit(n_splits=1, test_size=VAL_RATIO, random_state=seed)
        tr_idx, va_idx = next(splitter.split(train, train.label_id))
        mode = "StratifiedShuffleSplit"
    log.info("  划分验证集 %s: train=%d val=%d", mode, len(tr_idx), len(va_idx))
    return train.iloc[tr_idx].reset_index(drop=True), train.iloc[va_idx].reset_index(drop=True), mode


def load_task(name: str, seed: int = SEED, write_report: bool = True):
    """加载任务并返回 (splits, report)。"""
    from datasets import load_dataset

    spec = get_spec(name)
    log.info("加载任务 %s (%s)", spec.name, spec.hf_path)
    ds = load_dataset(spec.hf_path, spec.hf_name, revision=pinned_revision(spec.hf_path))

    audits, frames, schema = [], {}, {}
    for canon, raw_split in spec.split_map.items():
        raw_df = ds[raw_split].to_pandas()
        schema[canon] = {"source_split": raw_split, "rows_before_subsample": len(raw_df), "fields": {
            col: {"dtype": str(ds[raw_split].features[col]),
                  "missing_count": int(raw_df[col].map(lambda x: x is None or (isinstance(x, float) and np.isnan(x)) or (isinstance(x, str) and not x.strip())).sum()),
                  "missing_fraction": float(raw_df[col].map(lambda x: x is None or (isinstance(x, float) and np.isnan(x)) or (isinstance(x, str) and not x.strip())).mean())}
            for col in raw_df.columns}}
        df = _to_frame(ds[raw_split], spec)
        df["sample_id"] = spec.name + ":" + raw_split + ":" + df.source_row.astype(str)
        if spec.subsample and canon in spec.subsample and len(df) > spec.subsample[canon]:
            # 固定种子的分层下采样，保证每次运行取到同一批样本
            n = spec.subsample[canon]
            sss = StratifiedShuffleSplit(n_splits=1, train_size=n, random_state=seed)
            keep, _ = next(sss.split(df, df.label_raw))
            df = df.iloc[sorted(keep)].reset_index(drop=True)
            log.info("  %s/%s 下采样至 %d 条", spec.name, canon, len(df))
        audits.append(_audit(df, spec, canon))
        frames[canon] = _clean_frame(df, spec)

    train, val, split_mode = _split_val(frames["train"], spec, seed)
    splits = {"train": train, "val": val, "test": frames["test"]}

    report = {
        "task": spec.name,
        "hf_path": spec.hf_path,
        "hf_name": spec.hf_name,
        "revision": pinned_revision(spec.hf_path),
        "raw_schema": schema,
        "accessed": _dt.date.today().isoformat(),
        "labels": spec.labels,
        "label_map": {str(k): v for k, v in spec.label_map.items()},
        "field_mapping": {
            "text_a": f"{spec.text_a} ({spec.text_a_desc})",
            "text_b": f"{spec.text_b} ({spec.text_b_desc})",
            "label": spec.label_field,
            "group": spec.group_field or "(无)",
        },
        "split_val_strategy": split_mode,
        "val_ratio": VAL_RATIO,
        "seed": seed,
        "raw_audit": audits,
        "final_sizes": {k: int(len(v)) for k, v in splits.items()},
        "label_distribution": {
            k: {lab: int((v.label == lab).sum()) for lab in spec.labels} for k, v in splits.items()
        },
        "group_leakage_check": _leakage(splits),
    }
    if write_report:
        manifest = {k: [{"sample_id": r.sample_id, "label_id": int(r.label_id),
                         "pair_sha256": hashlib.sha256(json.dumps([r.text_a, r.text_b], ensure_ascii=False).encode()).hexdigest()}
                        for r in d.itertuples()] for k, d in splits.items()}
        report["split_sha256"] = {k: hashlib.sha256(json.dumps(v, sort_keys=True).encode()).hexdigest() for k, v in manifest.items()}
        dump_json(manifest, CACHE_DIR / f"split_manifest_{spec.name}.json")
        dump_json(report, CACHE_DIR / f"data_report_{spec.name}.json")
    return splits, spec, report


def _leakage(splits) -> dict:
    def gset(df):
        return set(df.loc[df.group != "", "group"])

    out = {}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        out[f"{a}∩{b}"] = len(gset(splits[a]) & gset(splits[b]))
    txt = {k: set(zip(v.text_a, v.text_b)) for k, v in splits.items()}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        out[f"{a}∩{b}(问答对)"] = len(txt[a] & txt[b])
    return out


def joined_text(df: pd.DataFrame, sep: str = " [SEP] ") -> np.ndarray:
    """稀疏特征基线用的拼接形式，分隔符显式可见。"""
    return (df.text_a + sep + df.text_b).to_numpy()
