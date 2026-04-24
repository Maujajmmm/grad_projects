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


u_net = Net()
optimizer = optim.Adam(u_net.parameters(), lr=0.0001)

def integrate(u_net, a, b, N):
    t_space = torch.linspace(a, b, N+1)
    u_space = u_net(torch.unsqueeze(t_space), 1)
    integral = torch.trapezoid(u_space, dx = (b-a)/N)
    # the mean squared error between the output and target
    return integral