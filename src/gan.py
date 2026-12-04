"""GAN thường cho dữ liệu bảng (bài 2, Al-Qerem et al. 2026) và bảng so sánh phân bố mẫu thật / mẫu sinh.

Generator: nhiễu z → MLP → biến số (tanh, thang [-1, 1] theo NUM_RANGE) + mỗi biến phân loại một khối logits;
khi huấn luyện dùng Gumbel-softmax (mềm, nhiệt độ tau) để gradient đi qua được, khi sinh thì lấy mẫu từ
phân phối softmax rồi giải mã về giá trị trong CAT_DOMAIN. Discriminator: MLP phân biệt thật/giả, loss BCE
(GAN gốc, Goodfellow et al. 2014, generator non-saturating).
GIẢ ĐỊNH: kiến trúc, số epoch, learning rate (GAN_CAU_HINH trong cau_hinh.py) vì chưa có sota-gans-long.ipynb.
"""
import numpy as np
import pandas as pd

from cau_hinh import CAT_COLS, CAT_DOMAIN, FEATURES, NUM_COLS, NUM_RANGE, SEED
from dac_trung import lam_tron
from tien_ich import dat_seed


class GanBang:
    def __init__(self, z_dim=64, hidden=(256, 256), epochs=300, batch_size=256, lr=2e-4, betas=(0.5, 0.999),
                 dropout=0.3, tau=0.2, seed=SEED, device=None):
        self.z_dim, self.hidden, self.epochs, self.batch_size = z_dim, list(hidden), epochs, batch_size
        self.lr, self.betas, self.dropout, self.tau, self.seed, self.device = lr, tuple(betas), dropout, tau, seed, device
        self.lich_su = []

    def _ma_hoa(self, X):
        cot = []
        for c in NUM_COLS:
            lo, hi = NUM_RANGE[c]
            cot.append(2 * (X[c].to_numpy(dtype=float) - lo) / (hi - lo) - 1)
        so = np.column_stack(cot)
        oh = [np.eye(len(CAT_DOMAIN[c]))[X[c].map({v: i for i, v in enumerate(CAT_DOMAIN[c])}).to_numpy()]
              for c in CAT_COLS]
        return np.hstack([so] + oh).astype(np.float32)

    def _dau_ra(self, h, mem):
        import torch
        import torch.nn.functional as F
        so = torch.tanh(h[:, :len(NUM_COLS)])
        khoi, i = [], len(NUM_COLS)
        for c in CAT_COLS:
            k = len(CAT_DOMAIN[c])
            logit = h[:, i:i + k]
            khoi.append(F.gumbel_softmax(logit, tau=self.tau, hard=False) if mem else logit)
            i += k
        return so, khoi

    def fit(self, X):
        import torch
        from torch import nn
        dat_seed(self.seed)
        self.device = self.device or ("cuda" if torch.cuda.is_available() else "cpu")
        Z = torch.tensor(self._ma_hoa(X), device=self.device)
        d = Z.shape[1]
        dims = [self.z_dim] + self.hidden
        lop_g = []
        for a, b in zip(dims[:-1], dims[1:]):
            lop_g += [nn.Linear(a, b), nn.BatchNorm1d(b), nn.ReLU()]
        self.G = nn.Sequential(*lop_g, nn.Linear(dims[-1], d)).to(self.device)
        dims = [d] + self.hidden
        lop_d = []
        for a, b in zip(dims[:-1], dims[1:]):
            lop_d += [nn.Linear(a, b), nn.LeakyReLU(0.2), nn.Dropout(self.dropout)]
        self.D = nn.Sequential(*lop_d, nn.Linear(dims[-1], 1)).to(self.device)
        opt_g = torch.optim.Adam(self.G.parameters(), lr=self.lr, betas=self.betas)
        opt_d = torch.optim.Adam(self.D.parameters(), lr=self.lr, betas=self.betas)
        bce = nn.BCEWithLogitsLoss()
        gen = torch.Generator(device="cpu").manual_seed(self.seed)
        bs = min(self.batch_size, len(Z))
        for ep in range(self.epochs):
            perm = torch.randperm(len(Z), generator=gen).to(self.device)
            ld = lg = 0.0
            for s in range(0, len(Z) - bs + 1, bs):
                that = Z[perm[s:s + bs]]
                z = torch.randn(bs, self.z_dim, device=self.device)
                so, khoi = self._dau_ra(self.G(z), mem=True)
                gia = torch.cat([so] + khoi, 1)
                mot, khong = torch.ones(bs, 1, device=self.device), torch.zeros(bs, 1, device=self.device)
                loss_d = bce(self.D(that), mot) + bce(self.D(gia.detach()), khong)
                opt_d.zero_grad()
                loss_d.backward()
                opt_d.step()
                loss_g = bce(self.D(gia), mot)  # non-saturating
                opt_g.zero_grad()
                loss_g.backward()
                opt_g.step()
                ld, lg = float(loss_d), float(loss_g)
            self.lich_su.append({"epoch": ep + 1, "loss_D": ld, "loss_G": lg})
        return self

    def sample(self, n):
        import torch
        self.G.eval()
        gen = torch.Generator(device="cpu").manual_seed(self.seed + 1)
        out = {}
        with torch.no_grad():
            z = torch.randn(n, self.z_dim, generator=gen).to(self.device)
            so, khoi = self._dau_ra(self.G(z), mem=False)
            so = so.cpu().numpy()
            for j, c in enumerate(NUM_COLS):
                lo, hi = NUM_RANGE[c]
                out[c] = (so[:, j] + 1) / 2 * (hi - lo) + lo
            for c, logit in zip(CAT_COLS, khoi):
                chi_so = torch.multinomial(torch.softmax(logit.cpu(), 1), 1, generator=gen).numpy().ravel()
                out[c] = np.asarray(CAT_DOMAIN[c], dtype=object)[chi_so]
        self.G.train()
        return lam_tron(pd.DataFrame(out)[FEATURES])


def chat_luong_mau(that, gia):
    """So sánh phân bố từng thuộc tính: KS 2 mẫu cho biến số, tần suất và TVD cho biến phân loại."""
    from scipy.stats import ks_2samp
    dong = []
    for c in NUM_COLS:
        a, b = that[c].to_numpy(dtype=float), gia[c].to_numpy(dtype=float)
        ks = ks_2samp(a, b)
        dong.append({"thuoc_tinh": c, "loai": "so", "gia_tri": None, "ty_le_that": None, "ty_le_sinh": None,
                     "mean_that": a.mean(), "mean_sinh": b.mean(), "std_that": a.std(), "std_sinh": b.std(),
                     "ks_stat": ks.statistic, "ks_p": ks.pvalue, "tvd": None})
    for c in CAT_COLS:
        pa = that[c].value_counts(normalize=True).reindex(CAT_DOMAIN[c], fill_value=0)
        pb = gia[c].value_counts(normalize=True).reindex(CAT_DOMAIN[c], fill_value=0)
        tvd = 0.5 * float((pa - pb).abs().sum())
        for v in CAT_DOMAIN[c]:
            dong.append({"thuoc_tinh": c, "loai": "phan_loai", "gia_tri": v, "ty_le_that": pa[v],
                         "ty_le_sinh": pb[v], "tvd": tvd})
    return pd.DataFrame(dong)
