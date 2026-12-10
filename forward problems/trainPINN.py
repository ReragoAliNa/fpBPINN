import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

print("Using device:", device)

class SpringPINN(nn.Module):
        def __init__(self):
                super().__init__()
                self.net = nn.Sequential(
                        nn.Linear(1, 32),
                        nn.Tanh(),
                        nn.Linear(32, 32),
                        nn.Tanh(),
                        nn.Linear(32, 32),
                        nn.Tanh(),
                        nn.Linear(32, 1)
                )

        def forward(self, t):
                return self.net(t)

m, c, k = 1.0, 0.4, 4.0

def physics_loss(model, t_collocation):
        t_collocation.requires_grad_(True)
        u = model(t_collocation)

        u_t = torch.autograd.grad(
                u, t_collocation, grad_outputs=torch.ones_like(u), create_graph=True
        )[0]

        u_tt = torch.autograd.grad(
                u_t, t_collocation, grad_outputs=torch.ones_like(u_t), create_graph=True
        )[0]

        residual = m * u_tt + c * u_t + k * u
        return torch.mean(residual ** 2)

def initial_condition_loss(model):
        t0 = torch.tensor([[0.0]], device=device, requires_grad=True)
        u0 = model(t0)
        u0_t = torch.autograd.grad(
                u0, t0, grad_outputs=torch.ones_like(u0), create_graph=True
        )[0]

        loss_u0 = (u0 - 1.0) ** 2
        loss_v0 = (u0_t - 0.0) ** 2
        return torch.mean(loss_u0 + loss_v0)

model = SpringPINN().to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
t_collocation = torch.linspace(0, 10, 200, device=device).view(-1, 1)

for epoch in range(5000):
        optimizer.zero_grad()
        loss_ode = physics_loss(model, t_collocation)
        loss_ic = initial_condition_loss(model)

        loss = loss_ode + loss_ic

        loss.backward()
        optimizer.step()

        if (epoch + 1) % 1000 == 0:
                print(f"Epoch {epoch+1:4d} | Loss: {loss.item():.6f} (ODE: {loss_ode.item():.6f}, IC: {loss_ic.item():.6f})")

t_test = torch.linspace(0, 10, 500, device=device).view(-1, 1)
with torch.no_grad():
        u_pred = model(t_test).cpu().numpy()

t_np = t_test.cpu().numpy()
u_exact = np.exp(-0.2 * t_np) * np.cos(np.sqrt(3.96) * t_np)

plt.figure(figsize=(8, 4))
plt.plot(t_np, u_exact, 'k-', linewidth=2, label='Exact Solution')
plt.plot(t_np, u_pred, 'r--', linewidth=2, label='PINN Prediction')
plt.scatter([0], [1], color='blue', zorder=5, label='Initial Condition (t=0)')
plt.xlabel('Time t')
plt.ylabel('Displacement u(t)')
plt.title('1D Damped Harmonic Oscillator solved by PINN')
plt.legend()
plt.grid(True)
plt.show()
