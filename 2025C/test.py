# -*- coding: utf-8 -*-
"""
2025 C 题 · 问题 2 —— problem2.2（PyTorch 版：y~t 用折线/曲线替代直线）

动机：
  前面用 log(浓度) ~ 孕周 + BMI 的直线模型，周级实测失败率呈明显非单调波动
  （12 周~18%、14 周~4%、16~21 周~17%），说明"浓度-孕周"关系可能不是一条
  直线。这里改用两种更灵活的写法：
    (a) 折线（linear spline / hinge）：logC = b0 + b1·t + Σ γ_k·ReLU(t-τ_k) + b_bmi·BMI
        斜率在孕周结点 τ_k 处改变 γ_k；若所有 γ_k≈0 就退化为直线（含直线为特例）。
    (b) 曲线（MLP）：logC = MLP(t, BMI)。
  并且用"异方差方差头"直接建模 log σ²(t,BMI)，从而给风险函数提供随孕周变化的
  方差 V(t)，比混合模型的二次式 V0+2C01·t+V1·t²+s2 更灵活。

输出：
  训练后按 BMI 分组给出失败率曲线 p_fail(T)=Φ((log4%−μ)/σ) 与风险最优时点，
  与 problem2 / problem2.1 的风险框架一致：Risk(T)=p_fail·Cu+(1−p_fail)·C_late(T)。

依赖：numpy, pandas, torch, scipy
"""
import os
import re
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy import stats

# ---------------------------------------------------------------------------
# 0. 配置
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
XLSX = os.path.join(BASE_DIR, "附件.xlsx")
SHEET_MALE = "男胎检测数据"
THRESHOLD = 0.04
CU = 2.0
TG = np.arange(10.0, 25.01, 0.5)

# 模型选项
MODE = "hinge"          # "hinge"=折线 或 "mlp"=曲线
KNOTS_WEEK = [12, 15, 18, 21]   # 折线结点（孕周），可自选
USE_WOMAN_EFFECT = True         # 是否含孕妇随机截距(个体差异)
LR = 1e-2
EPOCHS = 400
SEED = 0

# 分组选项：不再硬编码 BMI 区间，而是按模型算出的个人最优时点 T*(BMI) 做有序聚类
N_GROUPS = 5            # 期望组数（Jenks 自然断点；若 T* 跨度很小会建议少分组）
MIN_GROUP_WOMEN = 15    # 每组最少孕妇数

# ---------------------------------------------------------------------------
# 1. 数据
# ---------------------------------------------------------------------------
def parse_week(s):
    m = re.match(r"(\d+)\s*[wW](?:\s*\+\s*(\d+))?", str(s).strip())
    if not m:
        return np.nan
    return int(m.group(1)) + (int(m.group(2)) if m.group(2) else 0) / 7.0

df = pd.read_excel(XLSX, sheet_name=SHEET_MALE)
df["w"] = df["检测孕周"].apply(parse_week)
df = df.dropna(subset=["Y染色体浓度", "孕妇BMI", "w"]).reset_index(drop=True)
df["bmi"] = df["孕妇BMI"]
df["ly"] = np.log(df["Y染色体浓度"])

# 标准化（利于优化）；预测时反标准化回原始孕周/BMI 便于解释
w_mu, w_sd = df["w"].mean(), df["w"].std()
b_mu, b_sd = df["bmi"].mean(), df["bmi"].std()
w_s = (df["w"] - w_mu) / w_sd
b_s = (df["bmi"] - b_mu) / b_sd
y = df["ly"].values.astype(np.float32)
wid = pd.factorize(df["孕妇代码"])[0] if USE_WOMAN_EFFECT else None
n_women = int(wid.max()) + 1 if wid is not None else 0

torch.manual_seed(SEED)

# ---------------------------------------------------------------------------
# 2. 模型
# ---------------------------------------------------------------------------
class HingeMean(nn.Module):
    """折线均值：μ = b0 + b1·t + Σ γ_k·ReLU(t−τ_k) + b_bmi·bmi
    （t、τ_k 均为标准化孕周；γ_k 为结点处斜率改变量）"""
    def __init__(self, knots_s):
        super().__init__()
        self.knots_s = nn.Parameter(torch.tensor(knots_s, dtype=torch.float32), requires_grad=False)
        self.b0 = nn.Parameter(torch.tensor(0.0))
        self.b1 = nn.Parameter(torch.tensor(1.0))
        self.gamma = nn.Parameter(torch.zeros(len(knots_s)))
        self.b_bmi = nn.Parameter(torch.tensor(-0.5))

    def forward(self, t, bmi):
        mu = self.b0 + self.b1 * t + self.b_bmi * bmi
        for k in range(len(self.knots_s)):
            mu = mu + self.gamma[k] * torch.clamp(t - self.knots_s[k], min=0.0)
        return mu


class MLPMean(nn.Module):
    """曲线均值：MLP(t, bmi) -> μ（连续可微，比折线更光滑）"""
    def __init__(self, hidden=(16, 16)):
        super().__init__()
        layers = [nn.Linear(2, hidden[0]), nn.Tanh()]
        for h1, h2 in zip(hidden[:-1], hidden[1:]):
            layers += [nn.Linear(h1, h2), nn.Tanh()]
        layers += [nn.Linear(hidden[-1], 1)]
        self.net = nn.Sequential(*layers)

    def forward(self, t, bmi):
        x = torch.stack([t, bmi], dim=-1)
        return self.net(x).squeeze(-1)


class NIPTModel(nn.Module):
    """均值(折线或MLP) + 异方差方差头 logσ²(t,bmi) + 可选孕妇随机截距"""
    def __init__(self, mode="hinge", knots_s=(), n_women=0):
        super().__init__()
        self.mode = mode
        self.mean_net = HingeMean(knots_s) if mode == "hinge" else MLPMean()
        # 方差头：log σ² = 小 MLP(t,bmi)
        self.var_net = nn.Sequential(nn.Linear(2, 8), nn.Tanh(), nn.Linear(8, 1))
        self.n_women = n_women
        self.u = nn.Embedding(n_women, 1) if n_women else None
        if self.u is not None:
            nn.init.normal_(self.u.weight, std=0.3)

    def forward(self, t, bmi, wid=None):
        mu = self.mean_net(t, bmi)
        logvar = self.var_net(torch.stack([t, bmi], dim=-1)).squeeze(-1)
        if self.u is not None and wid is not None:
            mu = mu + self.u(wid).squeeze(-1)
        return mu, logvar

# ---------------------------------------------------------------------------
# 3. 训练
# ---------------------------------------------------------------------------
knots_s = [(k - w_mu) / w_sd for k in KNOTS_WEEK]
model = NIPTModel(mode=MODE, knots_s=knots_s, n_women=n_women)
opt = torch.optim.Adam(model.parameters(), lr=LR)

t_s = torch.tensor(w_s.values, dtype=torch.float32)
b_s = torch.tensor(b_s.values, dtype=torch.float32)
y_t = torch.tensor(y, dtype=torch.float32)
wid_t = torch.tensor(wid, dtype=torch.long) if wid is not None else None

def nll(mu, logvar, y):
    var = torch.exp(logvar).clamp_min(1e-6)
    return 0.5 * ((y - mu) ** 2 / var + logvar + np.log(2 * np.pi)).mean()

print(f"[训练] mode={MODE}, 结点={KNOTS_WEEK}, 含随机截距={USE_WOMAN_EFFECT}, "
      f"样本={len(y)}, 孕妇={n_women}")
for ep in range(EPOCHS):
    opt.zero_grad()
    if wid_t is not None:
        mu, logvar = model(t_s, b_s, wid_t)
    else:
        mu, logvar = model(t_s, b_s)
    loss = nll(mu, logvar, y_t)
    loss.backward()
    opt.step()
    if (ep + 1) % 100 == 0:
        print(f"  epoch {ep+1}: NLL={loss.item():.4f}")

# 新孕妇（无随机效应）的边缘方差需加上随机截距方差 Var(u)
uvar = model.u.weight.var().detach().item() if model.u is not None else None

# ---------------------------------------------------------------------------
# 4. 风险函数与分组结果
# ---------------------------------------------------------------------------
def C_late(T):
    T = np.asarray(T, float)
    return np.where(T <= 12, 0.0, np.where(T <= 27, (T - 12) / 15, 1.5))

def predict_new(T, bmi):
    """新孕妇（无随机效应）的 μ 与 σ²。
    T 为标量孕周，bmi 为数组（组内各孕妇BMI）→ 返回与该数组同形状的 μ、σ²。"""
    with torch.no_grad():
        t = torch.tensor((np.asarray(T, float) - w_mu) / w_sd, dtype=torch.float32)
        b = torch.tensor((np.asarray(bmi, float) - b_mu) / b_sd, dtype=torch.float32)
        if t.dim() == 0:
            t = t.unsqueeze(0).expand_as(b)   # 先升维再扩展
        mu = model.mean_net(t, b).numpy()
        logvar = model.var_net(torch.stack([t, b], dim=-1)).squeeze(-1).numpy()
    var = np.exp(logvar)
    if uvar is not None:          # 加上随机截距方差 = 新孕妇的边缘方差
        var = var + uvar
    return mu, var

# ---------------------------------------------------------------------------
# 4b. 分组不再硬编码：按模型算出的个人最优时点 T*(BMI) 做有序聚类（Jenks 自然断点）
# ---------------------------------------------------------------------------
def woman_Tstar(b):
    """单名孕妇（BMI=b）由模型算个人风险最优时点 T* = argmin_T Risk(T|b)"""
    with torch.no_grad():
        t = torch.tensor((TG - w_mu) / w_sd, dtype=torch.float32)[:, None]      # (nT,1)
        bv = torch.tensor((np.array([b]) - b_mu) / b_sd, dtype=torch.float32)[None, :]
        bb = bv.expand(len(TG), 1)
        mu = model.mean_net(t[:, 0], bb[:, 0]).numpy()                          # (nT,)
        logvar = model.var_net(torch.cat([t, bb], dim=-1)).squeeze(-1).numpy()
    var = np.exp(logvar) + (uvar if uvar is not None else 0.0)
    p = stats.norm.cdf((np.log(THRESHOLD) - mu) / np.sqrt(var))
    risk = p * CU + (1 - p) * C_late(TG)
    return float(TG[np.nanargmin(risk)])


def jenks_breaks(v, N):
    """1-D 最优分段（Jenks 自然断点）：有序 v 切成 N 段，段内离差平方和最小。
    返回 N+1 个断点下标（含首尾 0 与 n）。"""
    v = np.asarray(v, float)
    n = len(v)
    cum = np.concatenate([[0.0], np.cumsum(v)])
    cum2 = np.concatenate([[0.0], np.cumsum(v * v)])
    def sse(i, j):
        c = j - i
        s = cum[j] - cum[i]
        return (cum2[j] - cum2[i]) - s * s / c
    dp = np.full((N + 1, n + 1), np.inf)
    arg = np.full((N + 1, n + 1), -1, dtype=int)
    for j in range(1, n + 1):
        dp[1, j] = sse(0, j)
        arg[1, j] = 0
    for k in range(2, N + 1):
        for j in range(k, n + 1):
            sses = np.array([sse(i, j) for i in range(j)])
            cand = dp[k - 1, :j] + sses
            i0 = int(np.argmin(cand))
            dp[k, j] = cand[i0]
            arg[k, j] = i0
    breaks = [n]
    j, k = n, N
    while k > 1:
        j = arg[k, j]
        breaks.append(j)
        k -= 1
    breaks.append(0)
    return sorted(breaks)


# 每名孕妇的个人最优时点 T*
wbmi = df.groupby("孕妇代码")["bmi"].first().sort_values()
Tstar = np.array([woman_Tstar(b) for b in wbmi.values])
print(f"\n[聚类] 个人最优时点 T*(BMI): 范围 {Tstar.min():.1f}~{Tstar.max():.1f} 周, "
      f"中位 {np.median(Tstar):.1f} 周")
if Tstar.max() - Tstar.min() < 0.5:
    print("       T* 几乎无差异 → 不需要分组，统一时点即可。")
breaks = jenks_breaks(Tstar, N_GROUPS)

print(f"\n[结果] 按 T*(BMI) 聚为 {len(breaks)-1} 组（Cu={CU}，mode={MODE}）")
rows = []
for gi in range(len(breaks) - 1):
    lo_i, hi_i = breaks[gi], breaks[gi + 1]
    if hi_i - lo_i < MIN_GROUP_WOMEN:
        continue
    bmis_grp = wbmi.values[lo_i:hi_i]
    # 组级失败率曲线：对组内真实 BMI 平均
    pfs = []
    for T in TG:
        mu, var = predict_new(T, bmis_grp)
        pfs.append(stats.norm.cdf((np.log(THRESHOLD) - mu) / np.sqrt(var)).mean())
    pfs = np.array(pfs)
    Topt = TG[np.nanargmin(pfs * CU + (1 - pfs) * C_late(TG))]
    T90 = TG[pfs <= 0.10].min() if (pfs <= 0.10).any() else np.nan
    p12 = stats.norm.cdf((np.log(THRESHOLD) - predict_new(12.0, bmis_grp)[0]) /
                         np.sqrt(predict_new(12.0, bmis_grp)[1])).mean()
    rows.append({"组": gi + 1, "BMI区间": f"[{bmis_grp.min():.1f},{bmis_grp.max():.1f})",
                 "孕妇数": hi_i - lo_i, "个人T*中位": round(float(np.median(Tstar[lo_i:hi_i])), 1),
                 "风险最优T": round(float(Topt), 1), "T90": round(float(T90), 1),
                 "12周失败率": round(float(p12), 3)})
res = pd.DataFrame(rows)
print(res.to_string(index=False))
res.to_csv(os.path.join(BASE_DIR, "problem2.2_results.csv"), index=False, encoding="utf-8-sig")

# 打印学习到的折线斜率（MODE='hinge' 时可解释）
if MODE == "hinge":
    g = model.mean_net.gamma.detach().numpy()
    b1 = model.mean_net.b1.detach().numpy()
    cum = b1
    print("\n[折线解释] 标准化孕周下（1个标准化单位≈%.2f周）：" % w_sd)
    print(f"  基础斜率 b1={b1:.3f}")
    for k, dk in zip(KNOTS_WEEK, g):
        cum = cum + dk
        print(f"  结点 ~{k}周: 斜率改变 γ={dk:+.3f} → 之后斜率={cum:.3f}")