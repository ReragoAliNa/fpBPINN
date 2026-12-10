import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt

# 1. 固定种子与自动识别设备
torch.manual_seed(42)
np.random.seed(42)
if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")
print("Using device:", device)

# 2. 支持“可学习函数对齐先验”的贝叶斯线性层
class FPIBayesianLinear(nn.Module):
    def __init__(self, in_features, out_features):
        super().__init__()
        # 权重先验参数（阶段 0 学习校准，阶段 2 冻结作为物理先验）
        self.prior_w_mu = nn.Parameter(torch.empty(out_features, in_features))
        nn.init.xavier_normal_(self.prior_w_mu)
        self.prior_w_rho = nn.Parameter(torch.full((out_features, in_features), -1.5))

        self.prior_b_mu = nn.Parameter(torch.zeros(out_features))
        self.prior_b_rho = nn.Parameter(torch.full((out_features,), -1.5))

        # 变分后验参数（阶段 2 在观测数据与 PDE 约束下推断）
        self.post_w_mu = nn.Parameter(torch.zeros(out_features, in_features))
        self.post_w_rho = nn.Parameter(torch.full((out_features, in_features), -5.0))

        self.post_b_mu = nn.Parameter(torch.zeros(out_features))
        self.post_b_rho = nn.Parameter(torch.full((out_features,), -5.0))

    def forward_prior(self, x):
        # 阶段 0 使用：从先验分布采样函数，用于对齐物理高斯过程
        w_std = F.softplus(self.prior_w_rho)
        b_std = F.softplus(self.prior_b_rho)
        w = self.prior_w_mu + w_std * torch.randn_like(w_std)
        b = self.prior_b_mu + b_std * torch.randn_like(b_std)
        return F.linear(x, w, b)

    def forward(self, x, sample=True):
        # 阶段 2 使用：从后验分布采样或取均值
        if sample:
            w_std = F.softplus(self.post_w_rho)
            b_std = F.softplus(self.post_b_rho)
            w = self.post_w_mu + w_std * torch.randn_like(w_std)
            b = self.post_b_mu + b_std * torch.randn_like(b_std)
        else:
            w, b = self.post_w_mu, self.post_b_mu
        return F.linear(x, w, b)

    def init_posterior_from_prior(self):
        # 用阶段 0 学到的物理先验初始化阶段 2 的后验起点
        with torch.no_grad():
            self.post_w_mu.copy_(self.prior_w_mu)
            self.post_b_mu.copy_(self.prior_b_mu)

    def kl_divergence(self):
        # 计算后验 q(theta) 与 FPI 校准先验 p_phi*(theta) 之间的 KL 散度
        q_w_std = F.softplus(self.post_w_rho)
        p_w_std = F.softplus(self.prior_w_rho).detach()
        p_w_mu = self.prior_w_mu.detach()

        q_b_std = F.softplus(self.post_b_rho)
        p_b_std = F.softplus(self.prior_b_rho).detach()
        p_b_mu = self.prior_b_mu.detach()

        kl_w = torch.sum(
            torch.log(p_w_std / q_w_std)
            + (q_w_std**2 + (self.post_w_mu - p_w_mu)**2) / (2 * p_w_std**2) - 0.5
        )
        kl_b = torch.sum(
            torch.log(p_b_std / q_b_std)
            + (q_b_std**2 + (self.post_b_mu - p_b_mu)**2) / (2 * p_b_std**2) - 0.5
        )
        return kl_w + kl_b

# 3. 构建 FPI-BPINN 网络（内置随机傅里叶特征 RFF 以捕捉振荡频谱）
class FPI_BPINN(nn.Module):
    def __init__(self, rff_dim=16):
        super().__init__()
        # 随机傅里叶特征映射：避免常规 MLP 的低频偏好，精准匹配振荡核频谱
        self.register_buffer("B", torch.randn(1, rff_dim) * 2.0)
        in_dim = rff_dim * 2
        self.fc1 = FPIBayesianLinear(in_dim, 32)
        self.fc2 = FPIBayesianLinear(32, 32)
        self.fc3 = FPIBayesianLinear(32, 1)

    def encode(self, t):
        t_norm = (t - 5.0) / 5.0
        proj = t_norm @ self.B
        return torch.cat([torch.sin(proj), torch.cos(proj)], dim=-1)

    def forward_prior(self, t):
        h = self.encode(t)
        h = torch.tanh(self.fc1.forward_prior(h))
        h = torch.tanh(self.fc2.forward_prior(h))
        return self.fc3.forward_prior(h)

    def forward(self, t, sample=True):
        h = self.encode(t)
        h = torch.tanh(self.fc1(h, sample))
        h = torch.tanh(self.fc2(h, sample))
        return self.fc3(h, sample)

    def init_posterior_from_prior(self):
        self.fc1.init_posterior_from_prior()
        self.fc2.init_posterior_from_prior()
        self.fc3.init_posterior_from_prior()

    def total_kl(self):
        return self.fc1.kl_divergence() + self.fc2.kl_divergence() + self.fc3.kl_divergence()

model = FPI_BPINN(rff_dim=16).to(device)

# =========================================================================
# 阶段 0：函数先验学习（Functional Prior Calibration）
# =========================================================================
print("--- Stage 0: Calibrating Weight Prior to Match Physical GP Prior ---")
t_eval = torch.linspace(0, 10, 60, device=device).view(-1, 1)

# 构建物理领域知识先验：阻尼振荡高斯过程核函数 K(t, t')
with torch.no_grad():
    diff = t_eval - t_eval.T
    # RBF 平滑核 * 余弦振荡核（先验角频率约 2.0 rad/s）* 指数包络衰减
    envelope = torch.exp(-0.15 * (t_eval + t_eval.T))
    K_target = 0.6 * envelope * torch.exp(-0.5 * (diff / 3.0)**2) * torch.cos(2.0 * diff)
    K_target += 1e-4 * torch.eye(len(t_eval), device=device)
    mu_target = torch.zeros_like(t_eval)

prior_params = [p for n, p in model.named_parameters() if "prior_" in n]
opt_prior = torch.optim.Adam(prior_params, lr=5e-3)

for step in range(800):
    opt_prior.zero_grad()
    # 从当前权重先验抽样 64 条函数轨迹，计算样本均值与样本协方差矩阵
    samples = torch.stack([model.forward_prior(t_eval).squeeze(-1) for _ in range(64)], dim=0)
    mu_nn = samples.mean(dim=0, keepdim=True).T
    centered = samples - samples.mean(dim=0, keepdim=True)
    K_nn = (centered.T @ centered) / 63.0

    # 匹配一阶矩（均值）与二阶矩（函数空间协方差结构）
    loss_prior = torch.mean((mu_nn - mu_target)**2) + torch.mean((K_nn - K_target)**2)
    loss_prior.backward()
    opt_prior.step()

print(f"Stage 0 Finished | GP Covariance Alignment MSE: {loss_prior.item():.5f}")

# 用校准后的物理先验初始化后验参数
model.init_posterior_from_prior()

# =========================================================================
# 准备数据集与阶段 1/2：权重空间贝叶斯物理推断
# =========================================================================
sigma_u = 0.08
t_obs_np = np.linspace(0.5, 6.0, 15).reshape(-1, 1)
u_clean_np = np.exp(-0.2 * t_obs_np) * np.cos(np.sqrt(3.96) * t_obs_np)
u_obs_np = u_clean_np + np.random.normal(0, sigma_u, size=u_clean_np.shape)

t_obs = torch.tensor(t_obs_np, dtype=torch.float32, device=device)
u_obs = torch.tensor(u_obs_np, dtype=torch.float32, device=device)
t_ic = torch.tensor([[0.0]], device=device, requires_grad=True)
t_colloc = torch.linspace(0, 10, 200, device=device).view(-1, 1)
t_colloc.requires_grad_(True)

def grad(outputs, inputs):
    return torch.autograd.grad(
        outputs, inputs, grad_outputs=torch.ones_like(outputs), create_graph=True
    )[0]

post_params = [p for n, p in model.named_parameters() if "post_" in n]

# 阶段 1：均值预热（2500 轮）
print("--- Stage 1: Posterior Mean Pre-training ---")
opt_mean = torch.optim.Adam(post_params, lr=2e-3)
for epoch in range(2500):
    opt_mean.zero_grad()
    loss_data = torch.mean((model(t_obs, sample=False) - u_obs)**2)
    u_ic = model(t_ic, sample=False)
    loss_ic = (u_ic - 1.0)**2 + (grad(u_ic, t_ic) - 0.0)**2

    u = model(t_colloc, sample=False)
    du_dt = grad(u, t_colloc)
    d2u_dt2 = grad(du_dt, t_colloc)
    loss_pde = torch.mean((d2u_dt2 + 0.4 * du_dt + 4.0 * u)**2)

    loss = 10.0 * loss_data + 10.0 * loss_ic + loss_pde
    loss.backward()
    opt_mean.step()

# 阶段 2：基于 FPI 校准先验的变分贝叶斯推断（2000 轮）
print("--- Stage 2: FPI-BPINN Variational Inference ---")
opt_vi = torch.optim.Adam(post_params, lr=5e-4)
for epoch in range(2000):
    opt_vi.zero_grad()
    nll_data = torch.sum((model(t_obs, sample=True) - u_obs)**2) / (2 * sigma_u**2)
    u_ic = model(t_ic, sample=True)
    nll_ic = ((u_ic - 1.0)**2 + (grad(u_ic, t_ic) - 0.0)**2) / (2 * 0.05**2)

    u = model(t_colloc, sample=True)
    du_dt = grad(u, t_colloc)
    d2u_dt2 = grad(du_dt, t_colloc)
    nll_pde = torch.sum((d2u_dt2 + 0.4 * du_dt + 4.0 * u)**2) / (2 * 0.5**2)

    # 这里的 KL 散度拉向“第一阶段校准的物理先验”，而非死板的 0
    kl_loss = 0.02 * model.total_kl()
    loss = nll_data + nll_ic + nll_pde + kl_loss
    loss.backward()
    opt_vi.step()

# 4. 后验预测与可视化对比
t_test = torch.linspace(0, 10, 500, device=device).view(-1, 1)
with torch.no_grad():
    preds = np.array([model(t_test, sample=True).cpu().numpy() for _ in range(100)])

u_mean = preds.mean(axis=0).squeeze()
u_epistemic_std = preds.std(axis=0).squeeze()
u_total_std = np.sqrt(u_epistemic_std**2 + sigma_u**2)

t_np = t_test.cpu().numpy().squeeze()
u_exact = np.exp(-0.2 * t_np) * np.cos(np.sqrt(3.96) * t_np)

plt.figure(figsize=(10, 5))
plt.plot(t_np, u_exact, 'k-', linewidth=2, label='Exact Solution')
plt.plot(t_np, u_mean, 'r--', linewidth=2, label='FPI-BPINN Posterior Mean')
plt.fill_between(t_np, u_mean - 2*u_epistemic_std, u_mean + 2*u_epistemic_std,
                 color='red', alpha=0.3, label='Epistemic Uncertainty (±2σ)')
plt.fill_between(t_np, u_mean - 2*u_total_std, u_mean + 2*u_total_std,
                 color='orange', alpha=0.15, label='Total Uncertainty (±2σ)')
plt.scatter(t_obs_np, u_obs_np, color='blue', zorder=5, label='Noisy Observations (D_u)')
plt.axvline(6.0, color='gray', linestyle=':', label='Extrapolation Boundary (t=6)')
plt.xlabel('Time t')
plt.ylabel('Displacement u(t)')
plt.title('FPI-BPINN: Functional-Prior-Informed Bayesian PINN')
plt.legend()
plt.grid(True)
plt.show()
