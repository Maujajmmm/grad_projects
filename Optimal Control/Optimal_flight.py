import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from torchdiffeq import odeint_adjoint as odeint
import math
import imageio
import os





# Define the neural network
class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()
        self.fc1 = torch.nn.Linear(1, 64)
        self.fc2 = torch.nn.Linear(64, 64)
        self.fc3 = torch.nn.Linear(64, 1)
        self.sigmoid = nn.Sigmoid()
        self.tanh = nn.Tanh()

    def forward(self, x):
        x = self.sigmoid(self.fc1(x))
        x = self.tanh(self.fc2(x))
        x = self.tanh(self.fc3(x))*0.05236
        return x


net = Net()
optimizer = optim.Adam(net.parameters(), lr=0.0001)

t0 = 0
t1 = 10
N=1000


def real_f(x, w):
    dxdt = [-0.877 * x[0] + x[2] - 0.088 * x[0] * x[2]
            + 0.47 * x[0] ** 2 - 0.019 * x[1] ** 2 - x[0] ** 2 * x[2] + 3.846 * x[0] ** 3
            - (0.215 - 0.28 * x[0] ** 2 - 0.47 * x[0] ** 2 * w - 0.63 * w ** 2) * w,
            x[2],
            -4.208 * x[0] - 0.396 * x[2] - 0.47 * x[0] ** 2 - 3.564 * x[0] ** 3
            - (20.967 - 6.265 * x[0] ** 2 - 46 * x[0] * w - 61.4 * w ** 2) * w
            ]
    return dxdt

x_eval = torch.linspace(t0, t1, N)
y_eval = net(torch.unsqueeze(x_eval, 1))/0.05236
plt.plot(x_eval.detach().numpy(), y_eval.detach().numpy())


# Initial conditions for the state variables and value for ksi
x0 = 0.4655
x1 = 0
x2 = 0

# Combine initial conditions into a state vector
initial_state = [x0, x1, x2]
# Time points for integration (you need to define the appropriate time range)
t = torch.linspace(t0, t1, N)
t_eval = torch.linspace(t0, t1, N)
w_eval = net(torch.unsqueeze(t_eval, 1))

initial_state_tensor = torch.tensor(initial_state)
# Define a custom ODE solver using RK4 method
def rk4_step(func, y, dt, w):
    k1 = dt * torch.tensor(func(y, w[0]))
    k2 = dt * torch.tensor(func(y + 0.5 * k1, w[1]))
    k3 = dt * torch.tensor(func(y + 0.5 * k2, w[1]))
    k4 = dt * torch.tensor(func(y + k3, w[2]))
    return y + (k1 + 2 * k2 + 2 * k3 + k4) / 6

def getw1w2w3(w_func, t):
    return w_func(t)

def custom_odeint(func, y0, t):
    y = y0
    dt = 1/(N-1)
    result = [y]
    for i in range(1, len(t)):
        t_triple = torch.linspace(t[i-1], t[i], 3)
        w = net(torch.unsqueeze(t_triple, 1))
        y = rk4_step(func, y, dt, w)
        result.append(y)
    return torch.cat(result, dim=0)

# Use custom_odeint with the wrapper function and initial_state_tensor
result = custom_odeint(real_f, initial_state_tensor, t)
print(result[::3])
# Extract the numpy arrays from the result tensors

plt.plot(t, result[::3])
plt.plot(t, result[1::3])
plt.plot(t, result[2::3])
plt.show()

for i in range(1000):

    def real_f(x, t):
        t_tensor = torch.tensor(t).float()

        # Calculate w using the neural network w_net
        w = net(t_tensor)
        dxdt = [-0.877 * x[0] + x[2] - 0.088 * x[0] * x[2]
                + 0.47 * x[0] ** 2 - 0.019 * x[1] ** 2 - x[0] ** 2 * x[2] + 3.846 * x[0] ** 3
                - (0.215 - 0.28 * x[0] ** 2 - 0.47 * x[0] ** 2 * w - 0.63 * w ** 2) * w,
                x[2],
                -4.208 * x[0] - 0.396 * x[2] - 0.47 * x[0] ** 2 - 3.564 * x[0] ** 3
                - (20.967 - 6.265 * x[0] ** 2 - 46 * x[0] * w - 61.4 * w ** 2) * w
                ]
        return dxdt

    result = odeint(real_f, initial_state, t)
    x0_values = result[:, 0]
    x1_values = result[:, 1]
    x2_values = result[:, 2]
    loss = torch.norm(torch.tensor([x0_values[-1], x1_values[-1], x2_values[-1]]))
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()

result = odeint(real_f, initial_state, t)
x0_values = result[:, 0]
x1_values = result[:, 1]
x2_values = result[:, 2]
plt.plot(t, x0_values)
plt.plot(t, x1_values)
plt.plot(t, x2_values)
plt.show()

# for i in range(48000):
#     # x_sample = torch.sort(torch.rand(N)*(x1-x0)+x0)[0] #Random sample
#     x_sample = torch.linspace(t0, t1, N+1) #uniform sample
#     w = net(torch.unsqueeze(x_sample, 1))
#     optimizer.step()
#     optimizer.zero_grad()