import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
import math
import imageio
import os
import time as timetime

# Check for GPU
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

torch.manual_seed(1)
N = 100
t0 = 0.0
y0 = torch.tensor(0.0, device=device)  # Move y0 to device
t1 = 60
y1 = torch.tensor(0.0, device=device)
a = torch.tensor(24.19, device=device)  # Move constants to device
b = torch.tensor(1.13, device=device)
r = torch.tensor(0.1, device=device)
retirement_age = 40
delta_t = (t1 - t0) / N
file_name = []


def income(t):
    return torch.where(t > retirement_age, torch.tensor(0, device=device), t * 2 + 40)


def rhs(t, y, k_func, retirement_age):
    return y * r + k_func(t, retirement_age)


def rk4_step(rhs, t, y, dt, k_func, retirement_age):
    k1 = rhs(t, y, k_func, retirement_age)
    k2 = rhs(t + 0.5 * dt, y + 0.5 * dt * k1, k_func, retirement_age)
    k3 = rhs(t + 0.5 * dt, y + 0.5 * dt * k2, k_func, retirement_age)
    k4 = rhs(t + dt, y + dt * k3, k_func, retirement_age)
    return y + dt / 6.0 * (k1 + 2 * k2 + 2 * k3 + k4)


def gety1(t0, y0, rhs, t1, N, k_func, retirement_age):
    dt = (t1 - t0) / N
    y_old = y0
    t_old = torch.unsqueeze(torch.tensor(t0, device=device), 0)
    for i in range(N):
        y_next = rk4_step(rhs, t_old, y_old, dt, k_func, retirement_age)
        y_old = y_next
        t_old = dt + t_old
    return torch.squeeze(y_old)


class invest(nn.Module):
    def __init__(self):
        super(invest, self).__init__()
        self.fc1 = torch.nn.Linear(1, 32)
        self.fc2 = torch.nn.Linear(32, 32)
        self.fc3 = torch.nn.Linear(32, 1)
        self.sigmoid = nn.Sigmoid()
        self.tanh = nn.Tanh()
        self.relu = nn.ReLU()

    def forward(self, t, retirement_age):

        t = self.sigmoid(self.fc1(t))
        t = self.relu(self.fc2(t))
        t = self.fc3(t)

        return t


net = invest().to(device)  # Move model to device
optimizer = optim.Adam(net.parameters(), lr=0.01)


def loss_fn(output, delta_t):
    integral = torch.trapezoid(output, dx=delta_t)
    return integral


def happiness(money):
    return torch.where(money <= 0, torch.tensor(-200, device=device), torch.log(money / a) / torch.log(b))


start_time = timetime.time()

for i in range(20000):
    t = torch.linspace(t0, t1, N, device=device)
    optimizer.zero_grad()
    k = net(torch.unsqueeze(t, 1), retirement_age)
    happy_points = happiness(income(t) + torch.squeeze(k))
    loss_integral = -loss_fn(torch.squeeze(happy_points), delta_t)
    loss = loss_integral + torch.max((gety1(t0, y0, rhs, t1, N, net, retirement_age) - y0), y0-y0)**2
    loss.backward()
    optimizer.step()

    if i % 100 == 0:
        print(f"Epoch {i}, happiness over life: {-loss_integral.item():.6f}")
        now_time = timetime.time()
        elapsed = now_time - start_time
        print(f"Elapsed time (seconds): {elapsed :.2f}")
        print(f"Epoch {i}, Final retirement amount: {-gety1(t0, y0, rhs, t1, N, net, retirement_age).item():.6f}")

        # Visualization
        plt.figure(figsize=(10, 4))
        plt.subplot(1, 2, 1)
        plt.plot(t.cpu().numpy(), k.detach().cpu().numpy(), color='blue')
        plt.xlabel("Time")
        plt.ylabel("Investment/Devestment")
        plt.title("Investment Curve")

        plt.subplot(1, 2, 2)
        plt.plot(t.cpu().numpy(), happy_points.detach().cpu().numpy(), color='red')
        plt.xlabel("Time")
        plt.ylabel("Well-being")
        plt.title(-loss_integral.item())

        plt.tight_layout()
        filename = f"{i}.png"
        plt.savefig(filename)
        file_name.append(filename)
        plt.close()

with imageio.get_writer('My_gif_high_learning_rate.gif', mode='I') as writer:
    for filename in file_name:
        image = imageio.imread(filename)
        writer.append_data(image)
for filename in set(file_name):
    os.remove(filename)
