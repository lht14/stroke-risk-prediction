"""Mô hình học bằng gradient (PyTorch): MLP, DNN, CNN 1D, TabNet và Focal Loss.

Focal Loss (Lin et al. 2017; bài 1 Sadik et al. 2026): FL = −α_t (1 − p_t)^γ log(p_t), với p_t = p nếu y = 1,
1 − p nếu y = 0; α_t = α nếu y = 1, 1 − α nếu y = 0. γ = 0 là BCE có trọng số α (đối chứng).

Early stopping theo PR-AUC chỉ dùng khi dò tham số (trên phần kiểm định của fold dò): số epoch tốt nhất được
mang sang CV và huấn luyện toàn bộ train (n_epochs cố định), để fold CV và val/test không quyết định lúc dừng.
"""
import numpy as np
from sklearn.metrics import average_precision_score

from cau_hinh import SEED
from tien_ich import dat_seed

MAX_EPOCHS = 100
PATIENCE = 5
BATCH = 1024


def _torch():
    import torch
    return torch


def focal_loss_logit(z, y, alpha, gamma):
    """Focal Loss trung bình theo mẫu, tính từ logit z (ổn định số học qua BCE-with-logits)."""
    torch = _torch()
    import torch.nn.functional as F
    y = y.to(z.dtype)
    log_pt = -F.binary_cross_entropy_with_logits(z, y, reduction="none")
    pt = torch.exp(log_pt)
    a_t = alpha * y + (1 - alpha) * (1 - y)
    return (-a_t * (1 - pt) ** gamma * log_pt).mean()


def ham_mat_mat(che_do, ts, y):
    """Hàm mất mát cho logit 1 chiều: focal | cost (BCE pos_weight = n_neg/n_pos) | BCE thường."""
    torch = _torch()
    import torch.nn.functional as F
    if che_do == "focal":
        a, g = ts["alpha"], ts["gamma"]
        return lambda z, t: focal_loss_logit(z, t, a, g)
    if che_do == "cost":
        w = torch.tensor(float((y == 0).sum()) / max(float((y == 1).sum()), 1.0))
        return lambda z, t: F.binary_cross_entropy_with_logits(z, t.float(), pos_weight=w.to(z.device))
    return lambda z, t: F.binary_cross_entropy_with_logits(z, t.float())


def _mang(ten, ts, d):
    torch = _torch()
    from torch import nn
    if ten in ("mlp", "dnn"):
        lop, a = [], d
        for b in ts["hidden"]:
            lop += [nn.Linear(a, b)] + ([nn.BatchNorm1d(b)] if ten == "dnn" else []) + [nn.ReLU(), nn.Dropout(ts.get("dropout", 0.1))]
            a = b
        return nn.Sequential(*lop, nn.Linear(a, 1))
    if ten == "cnn_1d":  # đặc trưng xếp thành chuỗi 1 kênh
        c1, c2 = ts["channels"]
        return nn.Sequential(nn.Unflatten(1, (1, d)), nn.Conv1d(1, c1, 3, padding=1), nn.BatchNorm1d(c1), nn.ReLU(),
                             nn.Conv1d(c1, c2, 3, padding=1), nn.BatchNorm1d(c2), nn.ReLU(), nn.Flatten(),
                             nn.Dropout(ts.get("dropout", 0.1)), nn.Linear(c2 * d, 64), nn.ReLU(), nn.Linear(64, 1))
    raise ValueError(ten)


class MangTorch:
    """MLP / DNN / CNN 1D nhị phân. fit(X, y, Xv, yv): có Xv thì early stopping theo PR-AUC, không thì chạy n_epochs."""

    def __init__(self, ten, ts, che_do=None, seed=SEED):
        self.ten, self.ts, self.che_do, self.seed = ten, dict(ts), che_do, seed
        self.classes_ = np.array([0, 1])

    def fit(self, X, y, Xv=None, yv=None):
        torch = _torch()
        dat_seed(self.seed)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.net = _mang(self.ten, self.ts, X.shape[1]).to(self.device)
        opt = torch.optim.Adam(self.net.parameters(), lr=self.ts["lr"])
        loss_fn = ham_mat_mat(self.che_do, self.ts, y)
        Xt = torch.tensor(X, dtype=torch.float32)
        yt = torch.tensor(y, dtype=torch.float32)
        gen = torch.Generator().manual_seed(self.seed)
        so_epoch = MAX_EPOCHS if Xv is not None else int(self.ts.get("n_epochs", 20))
        tot, self.best_epoch_, cho, trang_thai = -1.0, 0, 0, None
        self.lich_su_ = []
        for ep in range(1, so_epoch + 1):
            self.net.train()
            perm = torch.randperm(len(Xt), generator=gen)
            for s in range(0, len(Xt), BATCH):
                i = perm[s:s + BATCH]
                if len(i) < 2:  # BatchNorm cần ≥ 2 mẫu
                    continue
                loss = loss_fn(self.net(Xt[i].to(self.device)).squeeze(1), yt[i].to(self.device))
                opt.zero_grad()
                loss.backward()
                opt.step()
            if Xv is None:
                continue
            ap = average_precision_score(yv, self.predict_proba(Xv)[:, 1])
            self.lich_su_.append(float(ap))
            if ap > tot:
                tot, self.best_epoch_, cho = ap, ep, 0
                trang_thai = {k: v.detach().clone() for k, v in self.net.state_dict().items()}
            else:
                cho += 1
                if cho >= PATIENCE:
                    break
        if trang_thai is not None:
            self.net.load_state_dict(trang_thai)
            self.best_score_ = tot
        else:
            self.best_epoch_ = so_epoch
        return self

    def predict_proba(self, X):
        torch = _torch()
        self.net.eval()
        out = []
        with torch.no_grad():
            for s in range(0, len(X), 8192):
                z = self.net(torch.tensor(X[s:s + 8192], dtype=torch.float32, device=self.device)).squeeze(1)
                out.append(torch.sigmoid(z).cpu().numpy())
        p = np.concatenate(out).astype(float)
        return np.column_stack([1 - p, p])


class TabNetBoc:
    """TabNet (pytorch-tabnet) với loss_fn tùy chỉnh (focal / cost / CE) và early stopping theo PR-AUC."""

    def __init__(self, ts, che_do=None, seed=SEED):
        self.ts, self.che_do, self.seed = dict(ts), che_do, seed
        self.classes_ = np.array([0, 1])

    def _loss(self, y):
        loss1 = ham_mat_mat(self.che_do, self.ts, y)
        return lambda logit2, t: loss1(logit2[:, 1] - logit2[:, 0], t)  # 2 logit softmax ≡ sigmoid của hiệu

    def fit(self, X, y, Xv=None, yv=None):
        torch = _torch()
        from pytorch_tabnet.metrics import Metric
        from pytorch_tabnet.tab_model import TabNetClassifier

        class PRAUC(Metric):
            def __init__(self):
                self._name, self._maximize = "pr_auc", True

            def __call__(self, y_true, y_score):
                return average_precision_score(y_true, y_score[:, 1])

        dat_seed(self.seed)
        n = self.ts["n_d"]
        self.model = TabNetClassifier(n_d=n, n_a=n, n_steps=self.ts["n_steps"], gamma=1.3, seed=self.seed,
                                      optimizer_params={"lr": self.ts["lr"]}, verbose=0,
                                      device_name="cuda" if torch.cuda.is_available() else "cpu")
        kw = dict(loss_fn=self._loss(y), batch_size=BATCH * 4, virtual_batch_size=256, drop_last=False)
        if Xv is not None:
            self.model.fit(X, y, eval_set=[(Xv, yv)], eval_name=["val"], eval_metric=[PRAUC],
                           max_epochs=MAX_EPOCHS, patience=PATIENCE, **kw)
            self.best_epoch_ = int(self.model.best_epoch) + 1
            self.best_score_ = float(self.model.best_cost)
        else:
            self.model.fit(X, y, max_epochs=int(self.ts.get("n_epochs", 20)), patience=0, **kw)
            self.best_epoch_ = int(self.ts.get("n_epochs", 20))
        return self

    def predict_proba(self, X):
        return self.model.predict_proba(X)


def tao_mo_hinh_torch(ten, ts, che_do):
    return TabNetBoc(ts, che_do) if ten == "tabnet" else MangTorch(ten, ts, che_do)
