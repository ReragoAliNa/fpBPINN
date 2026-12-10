import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt

# 1. 固定种子与设备
torch.manual_seed(42)
np.random.seed(42)
if torch.cuda.is_available():
    device = torch.device("cuda")
elif torch.backends.mps.is_available():
    device = torch.device("mps")
else:
    device = torch.device("cpu")
print("Using device:", device)

# 2. 贝叶斯线性层
class BayesianLinear(nn.Module):
    def __init__(self, in_features, out_features, prior_std=1.0):
        super().__init__()
        self.prior_std = prior_std
        self.w_mu = nn.Parameter(torch.empty(out_features, in_features))
        nn.init.xavier_normal_(self.w_mu)
        self.w_rho = nn.Parameter(torch.full((out_features, in_features), -6.0))

        self.b_mu = nn.Parameter(torch.zeros(out_features))
        self.b_rho = nn.Parameter(torch.full((out_features,), -6.0))

    def forward(self, x, sample=True):
        if sample:
            w_sigma = F.softplus(self.w_rho)
            b_sigma = F.softplus(self.b_rho)
            w = self.w_mu + w_sigma * torch.randn_like(w_sigma)
            b = self.b_mu + b_sigma * torch.randn_like(b_sigma)
        else:
            w, b = self.w_mu, self.b_mu
        return F.linear(x, w, b)

    def kl_divergence(self):
        w_sigma = F.softplus(self.w_rho)
        b_sigma = F.softplus(self.b_rho)
        kl_w = torch.sum(
            torch.log(self.prior_std / w_sigma)
            + (w_sigma**2 + self.w_mu**2) / (2 * self.prior_std**2) - 0.5
        )
        kl_b = torch.sum(
            torch.log(self.prior_std / b_sigma)
            + (b_sigma**2 + self.b_mu**2) / (2 * self.prior_std**2) - 0.5
        )
        return kl_w + kl_b

# 3. 构建 B-PINN（内置输入归一化 [0, 10] -> [-1, 1]）
class BPINN(nn.Module):
    def __init__(self, prior_std=1.0):
        super().__init__()
        self.fc1 = BayesianLinear(1, 32, prior_std)
        self.fc2 = BayesianLinear(32, 32, prior_std)
        self.fc3 = BayesianLinear(32, 32, prior_std)
        self.fc4 = BayesianLinear(32, 1, prior_std)

    def forward(self, t, sample=True):
        # 关键修复 1：归一化输入坐标，防止 Tanh 在 t=10 处饱和
        t_norm = (t - 5.0) / 5.0
        h = torch.tanh(self.fc1(t_norm, sample))
        h = torch.tanh(self.fc2(h, sample))
        h = torch.tanh(self.fc3(h, sample))
        return self.fc4(h, sample)

    def total_kl(self):
        return (self.fc1.kl_divergence() + self.fc2.kl_divergence()
                + self.fc3.kl_divergence() + self.fc4.kl_divergence())

model = BPINN(prior_std=1.0).to(device)

# 4. 准备数据集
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
        outputs, inputs,
        grad_outputs=torch.ones_like(outputs),
        create_graph=True
    )[0]

# 5. 阶段 A：先用确定性均值把物理波浪曲线稳稳学出来（3000 轮）
optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
print("--- Phase 1: Mean Pre-training ---")
for epoch in range(3000):
    optimizer.zero_grad()

    u_pred_obs = model(t_obs, sample=False)
    loss_data = torch.mean((u_pred_obs - u_obs)**2)

    u_ic = model(t_ic, sample=False)
    du_dt_ic = grad(u_ic, t_ic)
    loss_ic = (u_ic - 1.0)**2 + (du_dt_ic - 0.0)**2

    u = model(t_colloc, sample=False)
    du_dt = grad(u, t_colloc)
    d2u_dt2 = grad(du_dt, t_colloc)
    residual = d2u_dt2 + 0.4 * du_dt + 4.0 * u
    loss_pde = torch.mean(residual**2)

    # 关键修复 2：均衡权重，绝不让 PDE 压死初始条件和数据
    loss = 10.0 * loss_data + 10.0 * loss_ic + loss_pde
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 1000 == 0:
        print(f"Pretrain [{epoch+1}/3000] | Data: {loss_data.item():.5f}, "
              f"IC: {loss_ic.item():.5f}, PDE: {loss_pde.item():.5f}")

# 6. 阶段 B：开启贝叶斯随机采样与 KL 散度，学习不确定性分布（2000 轮）
optimizer_vi = torch.optim.Adam(model.parameters(), lr=5e-4)
print("--- Phase 2: Variational Inference ---")
for epoch in range(2000):
    optimizer_vi.zero_grad()

    u_pred_obs = model(t_obs, sample=True)
    nll_data = torch.sum((u_pred_obs - u_obs)**2) / (2 * sigma_u**2)

    u_ic = model(t_ic, sample=True)
    du_dt_ic = grad(u_ic, t_ic)
    nll_ic = ((u_ic - 1.0)**2 + (du_dt_ic - 0.0)**2) / (2 * 0.05**2)

    u = model(t_colloc, sample=True)
    du_dt = grad(u, t_colloc)
    d2u_dt2 = grad(du_dt, t_colloc)
    residual = d2u_dt2 + 0.4 * du_dt + 4.0 * u
    # 使用合理的 PDE 容差 sigma_f = 0.5，避免二阶导数噪声淹没数据
    nll_pde = torch.sum(residual**2) / (2 * 0.5**2)

    kl_loss = 0.01 * model.total_kl()
    loss = nll_data + nll_ic + nll_pde + kl_loss
    loss.backward()
    optimizer_vi.step()

    if (epoch + 1) % 500 == 0:
        print(f"VI [{epoch+1}/2000] | NLL_Data: {nll_data.item():.2f}, "
              f"NLL_PDE: {nll_pde.item():.2f}, KL: {kl_loss.item():.2f}")

# 7. 后验采样与画图
t_test = torch.linspace(0, 10, 500, device=device).view(-1, 1)
predictions = []
with torch.no_grad():
    for _ in range(100):
        predictions.append(model(t_test, sample=True).cpu().numpy())

predictions = np.array(predictions)
u_mean = predictions.mean(axis=0).squeeze()
u_epistemic_std = predictions.std(axis=0).squeeze()
u_total_std = np.sqrt(u_epistemic_std**2 + sigma_u**2)

t_np = t_test.cpu().numpy().squeeze()
u_exact = np.exp(-0.2 * t_np) * np.cos(np.sqrt(3.96) * t_np)

plt.figure(figsize=(10, 5))
plt.plot(t_np, u_exact, 'k-', linewidth=2, label='Exact Solution')
plt.plot(t_np, u_mean, 'r--', linewidth=2, label='B-PINN Posterior Mean')
plt.fill_between(t_np, u_mean - 2*u_epistemic_std, u_mean + 2*u_epistemic_std,
                 color='red', alpha=0.3, label='Epistemic Uncertainty (±2σ)')
plt.fill_between(t_np, u_mean - 2*u_total_std, u_mean + 2*u_total_std,
                 color='orange', alpha=0.15, label='Total Uncertainty (±2σ)')
plt.scatter(t_obs_np, u_obs_np, color='blue', zorder=5, label='Noisy Observations (D_u)')
plt.xlabel('Time t')
plt.ylabel('Displacement u(t)')
plt.title('B-PINN with Variational Inference & Uncertainty Quantification')
plt.legend()
plt.grid(True)
plt.show()
