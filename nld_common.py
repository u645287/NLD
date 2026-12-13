# -*- coding: utf-8 -*-
"""
nld_common.py
rolling_update_wf.py 與 benchmark.py 共用的工具：讀資料、建立模型輸入、讀模型、算指標。

模型輸入的建法與 NLD_data.get_input（也就是正式預測 pred() 用的）完全一致：
    horizon h 的模型（檔名 h_k.h5）預測「目標月 T」時
      - 過去資訊：T-h-12 ~ T-h-1 這 12 個月（必須都是實際值）
      - 未來資訊：T 月的年、月、光電/風電容量、北中南溫度、負載
    例：h = 1 預測 2026/08 → 過去資訊用 2025/07 ~ 2026/06
"""

import os

# 關閉 TensorFlow 的雜訊訊息（必須在 import tensorflow 之前設定）
# 想看完整訊息除錯時：NLD_TF_VERBOSE=1 uv run ...
if os.environ.get("NLD_TF_VERBOSE") != "1":
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
    os.environ.setdefault("GRPC_VERBOSITY", "ERROR")
    os.environ.setdefault("ABSL_MIN_LOG_LEVEL", "3")

import glob
import hashlib
import json
import logging
import re
import sys
import warnings

import numpy as np
import pandas as pd

if os.environ.get("NLD_TF_VERBOSE") != "1":
    warnings.filterwarnings("ignore")

ROOT = os.path.dirname(os.path.abspath(__file__))
DEFAULT_XLSX = os.path.join(ROOT, "data", "NLD_TRAIN.xlsx")
REFER_LENGTH = 12
MANIFEST_NAME = "manifest.json"

# 過去 12 個月需要的欄位
REF_COLS = [
    "nl_diff_avg",
    "cap_pv",
    "cap_wind",
    "temp_avg_north",
    "temp_avg_central",
    "temp_avg_south",
    "load_avg",
]
# 目標月需要的欄位（不含答案 nl_diff_avg）
TARGET_COLS = [
    "cap_pv",
    "cap_wind",
    "temp_avg_north",
    "temp_avg_central",
    "temp_avg_south",
    "load_avg",
]


# =============================================================================
# 年月轉換：把「年月」換成連續整數 (midx)，方便加減月份
# =============================================================================
def ym_to_midx(ym):
    """'2026-07' -> 整數；月份相減直接用整數相減"""
    y, m = str(ym).split("-")
    return int(y) * 12 + int(m) - 1


def midx_to_ym(midx):
    midx = int(midx)
    return f"{midx // 12}-{midx % 12 + 1:02d}"


# =============================================================================
# 資料
# =============================================================================
def load_df(source="xlsx", xlsx_path=None):
    """
    讀取 ordc_edreg_input（資料庫，或匯出成 xlsx 的同欄位資料）。
    回傳依年月排序的 DataFrame，多一欄 midx（年月整數）。
    """
    if source == "db":
        sys.path.insert(0, ROOT)
        from Database import Database

        df = Database().get_input()
    else:
        df = pd.read_excel(xlsx_path or DEFAULT_XLSX)
    df = df.sort_values(["year", "month"]).reset_index(drop=True)
    df = df[df["temp_avg_north"].notna()].reset_index(
        drop=True
    )  # 同 NLD_data：沒溫度的列不用
    df["is_real"] = df["is_real"].fillna(False).astype(bool)
    df["midx"] = df["year"].astype(int) * 12 + df["month"].astype(int) - 1
    if df["midx"].duplicated().any():
        raise ValueError("資料中有重複的年月")
    return df


def last_real_midx(df):
    """最後一個有實際值的月份"""
    ok = df["is_real"] & df["nl_diff_avg"].notna()
    return int(df.loc[ok, "midx"].max())


def file_md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_sample(df_by_midx, target_midx, horizon):
    """
    建立一筆輸入（15 個陣列，正規化方式同 NLD_data.get_input）。
    回傳 (x, y)：y = 目標月實際值 / 10000，沒有實際值時為 nan。
    資料不足（過去 12 個月不完整或不是實際值、目標月缺特徵）回傳 None。
    """
    ref_midx = list(range(target_midx - horizon - REFER_LENGTH, target_midx - horizon))
    if target_midx not in df_by_midx.index:
        return None
    if any(m not in df_by_midx.index for m in ref_midx):
        return None
    ref = df_by_midx.loc[ref_midx]
    if ref[REF_COLS].isna().any().any() or not ref["is_real"].all():
        return None
    f = df_by_midx.loc[target_midx]
    if f[TARGET_COLS].isna().any():
        return None

    r = lambda a: np.asarray(a, dtype="float32").reshape(1, REFER_LENGTH)
    s = lambda v: np.asarray([[v]], dtype="float32")
    x = [
        r(ref["nl_diff_avg"].values / 10000),
        r(ref["cap_pv"].values / 20000),
        r(ref["cap_wind"].values / 7000),
        r((ref["temp_avg_north"].values - 15) / 25),
        r((ref["temp_avg_central"].values - 15) / 25),
        r((ref["temp_avg_south"].values - 15) / 25),
        r((ref["load_avg"].values - 20000) / 20000),
        s(f["year"] / 2030),
        s(f["month"] - 1),
        s(f["cap_pv"] / 20000),
        s(f["cap_wind"] / 7000),
        s((f["temp_avg_north"] - 15) / 25),
        s((f["temp_avg_central"] - 15) / 25),
        s((f["temp_avg_south"] - 15) / 25),
        s((f["load_avg"] - 20000) / 20000),
    ]
    has_truth = bool(f["is_real"]) and pd.notna(f["nl_diff_avg"])
    y = f["nl_diff_avg"] / 10000 if has_truth else np.nan
    return x, y


def build_dataset(df, start_midx, end_midx, horizon, require_truth=True):
    """
    目標月介於 [start, end] 的所有樣本。
    回傳 (X, y, months)：X = 15 個陣列的 list，months = 目標月 midx 的 list。
    沒有任何樣本時 X 為 None。
    """
    df_by_midx = df.set_index("midx")
    xs, ys, months = [], [], []
    for t in range(start_midx, end_midx + 1):
        smp = build_sample(df_by_midx, t, horizon)
        if smp is None:
            continue
        x, y = smp
        if require_truth and np.isnan(y):
            continue
        xs.append(x)
        ys.append(y)
        months.append(t)
    if not xs:
        return None, np.array([], dtype="float32"), []
    X = [np.concatenate([x[i] for x in xs], axis=0) for i in range(len(xs[0]))]
    return X, np.asarray(ys, dtype="float32"), months


def subset_X(X, idx):
    return [a[idx] for a in X]


def concat_X(*Xs):
    Xs = [X for X in Xs if X is not None]
    if not Xs:
        return None
    return [np.concatenate([X[i] for X in Xs], axis=0) for i in range(len(Xs[0]))]


# =============================================================================
# 模型檔
# =============================================================================
def list_model_files(model_dir):
    """回傳 {horizon: [(k, 路徑), ...]}，只認 h_k.h5 格式的檔名"""
    out = {}
    for p in glob.glob(os.path.join(model_dir, "*.h5")):
        m = re.fullmatch(r"(\d+)_(\d+)\.h5", os.path.basename(p))
        if m:
            out.setdefault(int(m.group(1)), []).append((int(m.group(2)), p))
    return {h: sorted(v) for h, v in sorted(out.items())}


def read_manifest(model_dir):
    p = os.path.join(model_dir, MANIFEST_NAME)
    if not os.path.exists(p):
        return None
    with open(p, encoding="utf-8") as f:
        return json.load(f)


# =============================================================================
# 指標（輸入單位：MW）
# =============================================================================
def metrics(y_true, y_pred):
    y_true = np.asarray(y_true, float)
    y_pred = np.asarray(y_pred, float)
    err = y_pred - y_true
    return {
        "MAPE(%)": float(np.mean(np.abs(err) / np.abs(y_true)) * 100),
        "MAE(MW)": float(np.mean(np.abs(err))),
        "RMSE(MW)": float(np.sqrt(np.mean(err**2))),
        "n": int(len(y_true)),
    }


# =============================================================================
# TensorFlow / Keras（延後 import，只做資料處理時不需要裝 TF）
# =============================================================================
def setup_tf(device="cpu"):
    """
    device = cpu：只用 CPU（預設；這個模型很小，CPU 通常不比 GPU 慢）
    device = gpu：有 GPU 就用（Mac 需安裝 tensorflow-metal）
    """
    import tensorflow as tf

    if os.environ.get("NLD_TF_VERBOSE") != "1":
        tf.get_logger().setLevel(logging.ERROR)
        tf.autograph.set_verbosity(0)
        try:
            import absl.logging

            absl.logging.set_verbosity(absl.logging.ERROR)
        except ImportError:
            pass
        for name in ("tensorflow", "keras", "absl", "h5py"):
            logging.getLogger(name).setLevel(logging.ERROR)

    gpus = tf.config.list_physical_devices("GPU")
    if device == "cpu":
        if gpus:
            tf.config.set_visible_devices([], "GPU")
        print("[device] 使用 CPU")
    else:
        if not gpus:
            sys.exit("[device] 指定 --device gpu，但偵測不到 GPU")
        for g in gpus:
            try:
                tf.config.experimental.set_memory_growth(g, True)
            except (RuntimeError, ValueError):
                pass
        print(f"[device] 使用 GPU x{len(gpus)}")


def load_model(path):
    import keras

    return keras.models.load_model(path, compile=False)


def predict(model, X):
    """回傳一維陣列（正規化尺度，×10000 = MW）"""
    return np.asarray(model.predict_on_batch(X)).reshape(-1)


def clear_session():
    import keras

    keras.backend.clear_session()
