# PINN

PINN is an abbreviation of Physics-Informed Neural Network.

## Core idea

Let a model learn physical laws by encoding them into a loss function.
A physical law can be represented as a PDE/ODE equation associated with initial conditions and boundary conditions.

## Example: a damped harmonic oscillator

$$ \frac{d^{2}u}{dt^{2}}+0.4\frac{du}{dt}+4u=0$$
**parameters**: \(m=1\), \(c=0.4\), \(k=4\) (domain \(t \in [0, 10]\))
**IC**: \(u(0)=1, \frac{\mathrm{d}u}{\mathrm{d}t}(0)=0\)
**Analytic Solution**$$u(t)=e^{-0.2t}\cos (\sqrt{3.96}\,t)$$
where \(\delta = \frac{c}{2m} = 0.2\) and \(\omega_d = \sqrt{\frac{k}{m} - \delta^2} = \sqrt{3.96}\). (Note: Because the initial velocity is \(0\), the \(\sin(\omega_d t)\) term vanishes).

```python
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
```
I run it on Mac.
```python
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
```
Create a PINN class for a spring.

```python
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
```
Calculate velocity, acceleration, and define loss.

```python
def initial_condition_loss(model):
        t0 = torch.tensor([[0.0]], device=device, requires_grad=True)
        u0 = model(t0)
        u0_t = torch.autograd.grad(
                u0, t0, grad_outputs=torch.ones_like(u0), create_graph=True
        )[0]

        loss_u0 = (u0 - 1.0) ** 2      
        loss_v0 = (u0_t - 0.0) ** 2    
        return torch.mean(loss_u0 + loss_v0)
```
Calculate the loss occurring at \(t=0\).

```python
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
                print(f"Epoch {epoch+1:4d} | Loss: {loss.item():.6f}")
```
Train the model.

```python
t_test = torch.linspace(0, 10, 500, device=device).view(-1, 1)
with torch.no_grad():
        u_pred = model(t_test).cpu().numpy()

t_np = t_test.cpu().numpy()
u_exact = np.exp(-0.2 * t_np) * np.cos(np.sqrt(3.96) * t_np)
```
Create a standard solution curve to check the rusult, where epochs are 5,000. And it almost equals to the standard curve if trained through 100,000 epochs.
![alt text](image.png)

