import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
from torchdiffeq import odeint_adjoint as odeint
import math
import imageio
import os


file_name = []


# Define the neural network
class Net(nn.Module):
    def __init__(self):
        super(Net, self).__init__()
        self.fc1 = torch.nn.Linear(1, 64)
        self.fc2 = torch.nn.Linear(64, 1)
        self.sigmoid = nn.Sigmoid()
        self.tanh = nn.Tanh()

    def forward(self, x):
        input = x
        x = self.sigmoid(self.fc1(x))
        x = self.tanh(self.fc2(x))*input + 1
        return x
    def clamp_weights(self):
        for layer in [self.fc1, self.fc2]:  # Specify the layers with weights to be clamped
            if hasattr(layer, "weight"):
                layer.weight.data.clamp_(-1, 1)

x_net = Net()
optimizer = optim.Adam(x_net.parameters(), lr=0.01)

def integrate(x_net, a, b, N):
    t_space = torch.linspace(a, b, N+1)
    x_space = torch.square(x_net(torch.unsqueeze(t_space, 1)))
    integral = torch.trapezoid(torch.squeeze(x_space), t_space)
    return integral




t0 =0
t1 = 2
N = 10
for i in range(20000):
    # x_sample = torch.sort(torch.rand(N)*(x1-x0)+x0)[0] #Random sample
    t_sample = torch.linspace(t0, t1, N+1) #uniform sample
    x = x_net(torch.unsqueeze(t_sample, 1))

    loss = integrate(x_net, t0, t1, N)
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()
    x_net.clamp_weights()

    if i % 1000 == 0 and i != 0:
        print(N)
        print(f"Epoch {i}, Loss: {loss.item():.6f}")
        # Evaluate the neural network
        x_eval = torch.linspace(t0, t1, N)
        y_eval = x_net(torch.unsqueeze(x_eval, 1))
        plt.plot(x_eval.detach().numpy(), y_eval.detach().numpy())
        plt.title(i)
        filename = f'{i}.png'
        plt.savefig(filename)
        file_name.append(filename)
        plt.close()

with imageio.get_writer('My_gif_high_learning_rate.gif', mode ='I') as writer:
    for filename in file_name:
        image = imageio.imread(filename)
        writer.append_data(image)
for filename in set(file_name):
    os.remove(filename)