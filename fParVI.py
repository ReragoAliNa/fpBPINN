import torch
import torch.nn as nn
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

# 2. 定义单个确定性 PINN 粒子网络（内置输入归一化与随机傅里叶特征 RFF）
class ParticlePINN(nn.Module):
    def __init__(self, rff_B):
        super().__init__()
        self.register_buffer("B", rff_B)  # 所有粒子共享同一组高频特征基
        in_dim = rff_B.shape[1] * 2
        self.net = nn.Sequential(
            nn.Linear(in_dim, 32),
            nn.Tanh(),
            nn.Linear(32, 32),
            nn.Tanh(),
            nn.Linear(32, 1)
        )

    def forward(self, t):
        t_norm = (t - 5.0) / 5.0
        proj = t_norm @ self.B
        feat = torch.cat([torch.sin(proj), torch.cos(proj)], dim=-1)
        return self.net(feat)

# 初始化 M = 16 个独立的神经网络粒子
num_particles = 16
shared_B = torch.randn(1, 16, device=device) * 2.0
particles = nn.ModuleList([ParticlePINN(shared_B).to(device) for _ in range(num_particles)])

# 3. 准备三类数据集 & 闭式高斯过程函数先验 K_inv
sigma_u = 0.08
t_obs_np = np.linspace(0.5, 6.0, 15).reshape(-1, 1)
u_clean_np = np.exp(-0.2 * t_obs_np) * np.cos(np.sqrt(3.96) * t_obs_np)
u_obs_np = u_clean_np + np.random.normal(0, sigma_u, size=u_clean_np.shape)

t_obs = torch.tensor(t_obs_np, dtype=torch.float32, device=device)
u_obs = torch.tensor(u_obs_np, dtype=torch.float32, device=device)
t_ic = torch.tensor([[0.0]], device=device, requires_grad=True)

# 物理配置点同时作为函数空间 SVGD 的评估投影点 X (N = 100)
t_colloc = torch.linspace(0, 10, 100, device=device).view(-1, 1)
t_colloc.requires_grad_(True)

# 构建闭式物理高斯过程先验协方差矩阵 K(X, X) 及其逆矩阵 K_inv
with torch.no_grad():
    diff = t_colloc - t_colloc.T
    envelope = torch.exp(-0.15 * (t_colloc + t_colloc.T))
    K_gp = 0.6 * envelope * torch.exp(-0.5 * (diff / 3.0)**2) * torch.cos(2.0 * diff)
    # 加入微小抖动项 (Jitter) 保证数值求逆稳定
    K_gp += 1e-3 * torch.eye(len(t_colloc), device=device)
    K_gp_inv = torch.linalg.inv(K_gp)

def grad(outputs, inputs):
    return torch.autograd.grad(
        outputs, inputs, grad_outputs=torch.ones_like(outputs), create_graph=True
    )[0]

# 4. 函数空间 SVGD 核函数及斥力梯度计算
def rbf_kernel_and_grad(F_particles):
    """
    F_particles: 形状 (M, N)，每行代表一个粒子在 N 个评估点上的函数输出向量
    返回:
      K_svgd: (M, M) 粒子间相似度核矩阵
      grad_K: (M, M, N) 核函数对第一组粒子的梯度，即函数空间排斥力
    """
    M, N = F_particles.shape
    # 计算粒子间平方欧氏距离 ||f_j - f_k||^2
    diff = F_particles.unsqueeze(1) - F_particles.unsqueeze(0)  # (M, M, N)
    dist_sq = torch.sum(diff**2, dim=-1)                         # (M, M)

    # 中位数启发式 (Median Heuristic) 自适应带宽 h
    median_dist = torch.median(dist_sq.detach())
    h = torch.clamp(median_dist / np.log(M + 1.0), min=1e-3)

    K_svgd = torch.exp(-dist_sq / h)                             # (M, M)
    # d/df_j exp(-||f_j - f_k||^2 / h) = -2/h * K(f_j, f_k) * (f_j - f_k)
    grad_K = (-2.0 / h) * K_svgd.unsqueeze(-1) * diff            # (M, M, N)
    return K_svgd, grad_K

# 5. 修复版 fParVI-PINN 训练循环（不断链的完整物理引力 + 函数空间排斥力）
optimizer = torch.optim.Adam(particles.parameters(), lr=3e-3)
epochs = 2500

print("--- Starting Fixed fParVI-PINN Training ---")
for epoch in range(epochs):
    optimizer.zero_grad()

    F_list = []
    total_nll_and_prior = 0.0

    for j in range(num_particles):
        model_j = particles[j]
        f_j = model_j(t_colloc).squeeze(-1)  # 形状 (N,)
        F_list.append(f_j)

        # 1) 观测数据负对数似然（直接连回 model_j 权重，不断链）
        u_pred_obs = model_j(t_obs)
        nll_data = torch.sum((u_pred_obs - u_obs)**2) / (2 * sigma_u**2)

        # 2) 初始条件负对数似然
        u_ic = model_j(t_ic)
        du_dt_ic = grad(u_ic, t_ic)
        nll_ic = ((u_ic - 1.0)**2 + (du_dt_ic - 0.0)**2) / (2 * 0.05**2)

        # 3) PDE 物理残差负对数似然
        du_dt = grad(f_j.unsqueeze(-1), t_colloc)
        d2u_dt2 = grad(du_dt, t_colloc)
        residual = d2u_dt2 + 0.4 * du_dt + 4.0 * f_j.unsqueeze(-1)
        nll_pde = torch.sum(residual**2) / (2 * 0.5**2)

        # 4) 闭式高斯过程函数先验项：0.5 * f^T K_gp^{-1} f
        alpha_gp = torch.linalg.solve(K_gp, f_j.unsqueeze(-1)).squeeze(-1)
        prior_gp = 0.05 * 0.5 * torch.dot(f_j, alpha_gp)

        total_nll_and_prior += (nll_data + nll_ic + nll_pde + prior_gp)

    # 拼装 (M, N) 函数矩阵，计算函数空间排斥力（防止 16 个粒子重叠）
    F_mat = torch.stack(F_list, dim=0)
    _, grad_K = rbf_kernel_and_grad(F_mat.detach())
    repulsion = torch.sum(grad_K, dim=0) / num_particles  # (M, N)

    # 总损失 = 物理与先验负对数后验 + 函数空间排斥代理项
    # 排斥力权重设为 1.0，使粒子在有数据处收紧、在 t>6 无数据处自然散开
    surrogate_repulsion = -1.0 * torch.sum(F_mat * repulsion.detach())
    loss = (total_nll_and_prior / num_particles) + surrogate_repulsion

    loss.backward()
    torch.nn.utils.clip_grad_norm_(particles.parameters(), max_norm=5.0)
    optimizer.step()

    if (epoch + 1) % 500 == 0:
        with torch.no_grad():
            std_curve = F_mat.std(dim=0)
        print(f"Epoch [{epoch+1}/{epochs}] | Loss: {loss.item():.2f} | Mean Particle Std: {std_curve.mean().item():.4f}")

# 6. 测试预测与可视化（16 个粒子直接给出后验均值与置信区间）
t_test = torch.linspace(0, 10, 500, device=device).view(-1, 1)
with torch.no_grad():
    particle_preds = np.array([p(t_test).cpu().numpy() for p in particles])

u_mean = particle_preds.mean(axis=0).squeeze()
u_epistemic_std = particle_preds.std(axis=0).squeeze()
u_total_std = np.sqrt(u_epistemic_std**2 + sigma_u**2)

t_np = t_test.cpu().numpy().squeeze()
u_exact = np.exp(-0.2 * t_np) * np.cos(np.sqrt(3.96) * t_np)

plt.figure(figsize=(10, 5))
# 顺便画出 16 条单独的粒子预测曲线（浅灰色细线），直观看到粒子多样性
for j in range(num_particles):
    plt.plot(t_np, particle_preds[j].squeeze(), color='gray', alpha=0.25, linewidth=0.8)

plt.plot(t_np, u_exact, 'k-', linewidth=2, label='Exact Solution')
plt.plot(t_np, u_mean, 'r--', linewidth=2, label='fParVI-PINN Particle Mean (M=16)')
plt.fill_between(t_np, u_mean - 2*u_epistemic_std, u_mean + 2*u_epistemic_std,
                 color='red', alpha=0.3, label='Epistemic Uncertainty (±2σ)')
plt.fill_between(t_np, u_mean - 2*u_total_std, u_mean + 2*u_total_std,
                 color='orange', alpha=0.15, label='Total Uncertainty (±2σ)')
plt.scatter(t_obs_np, u_obs_np, color='blue', zorder=5, label='Noisy Observations (D_u)')
plt.axvline(6.0, color='gray', linestyle=':', label='Extrapolation Boundary (t=6)')
plt.xlabel('Time t')
plt.ylabel('Displacement u(t)')
plt.title('fParVI-PINN: Function-Space Particle Variational Inference')
plt.legend()
plt.grid(True)
plt.show()
