"""Tiện ích dùng chung cho hai giai đoạn: ghi file atomic, băm, git commit, thiết bị, phiên bản thư viện."""
import hashlib
import importlib
import json
import os
import platform
import subprocess

import numpy as np

from cau_hinh import ROOT


def ghi_json(path, obj):
    tam = path.with_name(path.name + ".tmp")  # ghi tạm rồi đổi tên để không có file dở dang khi bị ngắt
    tam.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tam, path)


def doc_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def ghi_npz(path, **arrays):
    tam = path.with_name(path.stem + ".tmp.npz")
    np.savez_compressed(tam, **arrays)
    os.replace(tam, path)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for khoi in iter(lambda: f.read(1 << 20), b""):
            h.update(khoi)
    return h.hexdigest()


def sha256_van_ban(path):
    """sha256 của file văn bản sau khi đổi CRLF → LF.

    train_clean.csv nằm trong git và repo bật core.autocrlf, nên cùng một dữ liệu có thể có byte khác nhau
    giữa Windows và Colab/Linux; băm theo nội dung chuẩn hóa để không báo lệch giả.
    """
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read().replace(b"\r\n", b"\n"))
    return h.hexdigest()


def git_commit():
    """(commit, có thay đổi chưa commit trong src/ hay không). Không có git thì trả về (None, None)."""
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True,
                                check=True).stdout.strip()
        ban = subprocess.run(["git", "status", "--porcelain", "--", "src"], cwd=ROOT, capture_output=True,
                             text=True, check=True).stdout.strip()
        return commit, bool(ban)
    except (OSError, subprocess.CalledProcessError):
        return None, None


def thiet_bi():
    try:
        import torch
        if torch.cuda.is_available():
            return {"loai": "cuda", "ten": torch.cuda.get_device_name(0)}
    except ImportError:
        pass
    return {"loai": "cpu", "ten": platform.processor() or platform.machine(), "so_luong": os.cpu_count()}


def phien_ban_thu_vien():
    ban = {"python": platform.python_version()}
    for m in ["numpy", "pandas", "sklearn", "imblearn", "scipy", "torch", "ctgan", "xgboost", "lightgbm",
              "catboost", "pytorch_tabnet"]:
        try:
            ban[m] = getattr(importlib.import_module(m), "__version__", "?")
        except ImportError:
            ban[m] = None
    return ban


def dat_seed(seed):
    import random
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
