import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt

torch.manual_seed(42)
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
print(f"{device}")

class PINN(nn.Module):
        def __init__(self):
                super().__init__()
                self.net = nn.Sequential(
                        nn.Linear(1,32),
                        nn.Tanh(),
                        nn.Linear(32,32),
                        nn.Tanh(),
                        nn.Linear(32,32),
                        nn.Tanh(),
                        nn.Linear(32,1)
                )
        def forward(self, t):
                return self.net(t)
model = PINN().to(device)

t_ic = torch.tensor([[0.0]], requires_grad=True, device=device)
t_colloc = torch.linspace(0,10,200, device=device).view(-1,1)
t_colloc.requires_grad_(True)

def grad(outputs, inputs):
        return torch.autograd.grad(
                outputs, inputs,
                grad_outputs=torch.ones_like(outputs),
                create_graph=True
        )[0]

optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
epochs = 100000

for epoch in range(epochs):
        optimizer.zero_grad()

        u_ic = model(t_ic)
        du_dt_ic = grad(u_ic, t_ic)
        loss_ic = (u_ic - 1.0)**2 + (du_dt_ic -0.0)**2

        u_colloc = model(t_colloc)
        du_dt = grad(u_colloc, t_colloc)
        d2u_dt2 = grad(du_dt, t_colloc)

        residual = d2u_dt2 + 0.4*du_dt + 4.0*u_colloc
        loss_pde = torch.mean(residual**2)

        loss = loss_ic + loss_pde
        loss.backward()
        optimizer.step()

        if (epoch + 1) % 1000 == 0:
                print(f"Epoch [{epoch+1}/{epochs}] | Total Loss: {loss.item():.6f}"
                      f"(IC: {loss_ic.item():.6f}, PDE: {loss_pde.item():.6f})")

t_test = torch.linspace(0, 10, 500, device=device).view(-1,1)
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

