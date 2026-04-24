
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
import math
import imageio
import os

torch.manual_seed(1)
N = 24
x0 = 0
y0 = 0
x1 = 2.5
y1 = -2*x1/(np.pi)
g = -1
delta_x = (x1-x0)/N
file_name = []
epsilon = 10**-7

# def estimate_derivative(rhs, x, delta_x):
#     return 0.5*(rhs(x+delta_x) - rhs(x))/(delta_x) + 0.5*(rhs(x)-rhs(x-delta_x))/(delta_x)



# def rk4_step(rhs, t, y, dt):
#     """
#     Perform one step of the fourth-order Runge-Kutta method.
#
#     Parameters:
#         rhs (function): The right-hand side of the differential equation, which takes two arguments:
#             t (float): The current time.
#             y (float): The current value of the dependent variable.
#         t (float): The current time.
#         y (float): The current value of the dependent variable.
#         dt (float): The time step size.
#
#     Returns:
#         The updated value of the dependent variable at time t+dt.
#     """
#
#     k1 = rhs(t, y)
#     k2 = rhs(t + 0.5*dt, y + 0.5*dt*k1)
#     k3 = rhs(t + 0.5*dt, y + 0.5*dt*k2)
#     k4 = rhs(t + dt, y + dt*k3)
#
#     return y + dt/6.0 * (k1 + 2*k2 + 2*k3 + k4)

# def gety1(t0, y0, rhs, t1):
#     dt = (t1-t0)/N
#     y_old = y0
#     t_old = t0
#     for i in range(N):
#         y_next = rk4_step(rhs, t_old, y_old, dt)
#         y_old = y_next
#         t_old += dt
#     return y_old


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
        input = x
        x = self.sigmoid(self.fc1(x))
        x = self.tanh(self.fc2(x))
        x = self.fc3(x)
        x = torch.multiply(torch.abs(x),(torch.abs(input-(x0+x1)/2)-(x1-x0)/2)) + (y1-y0)/(x1-x0)*input-(y1-y0)/(x1-x0)*x0-y0
        return x

# Initialize the neural network and optimizer
net = Net()
optimizer = optim.Adam(net.parameters(), lr=0.0001)

# Define the loss function
# def loss_fn(output, delta_x):
#     # Compute the integral of the output
#     integral = torch.trapezoid(torch.square(output), dx = delta_x)
#     # Compute the mean squared error between the output and target
#     loss =  torch.square(integral)
#     return loss

def calculate_cycloid():
    theta = np.linspace(0,np.pi, 100)
    x = x1/(np.pi)*(theta - np.sin(theta))
    y = -x1/(np.pi)*(1 - np.cos(theta))
    return x, y

# def calculate_m(y_tensor, i, delta_x):
#     x1 = i * delta_x
#     x2 = (i + 1) * delta_x
#     return (y_tensor[0]-y_tensor[1])/(x1-x2)

# def calculate_time_estimated(y_tensor, x_tensor, M):
#     time = 0
#     for i in range(len(y_tensor)):
#         pass
#     return time

def calculate_precise_time(y_tensor, x_tensor):
    time = 0
    # my_rand = np.random.random()
    d_y_vector = torch.squeeze(y_tensor[1:]-y_tensor[:-1])
    #print(d_y_vector)
    d_x_vector = x_tensor[1:]-x_tensor[:-1]
    #print(d_x_vector)
    m_vector = d_y_vector/d_x_vector
    #print(m_vector)
    #print(1/m_vector)
    b_vector = -m_vector*x_tensor[:-1]+torch.squeeze(y_tensor[:-1])
    #print(b_vector)
    time_vector = (m_vector**2+1)**0.5 * (-m_vector*x_tensor[:-1] - b_vector + epsilon)**0.5*2*1/m_vector - (m_vector**2+1)**0.5 * (-m_vector*x_tensor[1:] - b_vector + epsilon)**0.5*2*1/m_vector
    # my_rand = np.random.random()
    # for i in range(len(y_tensor)-1):
    #     m = calculate_m(y_tensor[i:i+2], i, delta_x)
    #     b = calculate_b(y_tensor[i:i+2], i, delta_x)
    #     x1 = i*delta_x
    #     x2 = (i+1)*delta_x
    #     time += -2/m*((m**2+1)*(-m*(x2)-b) + epsilon*my_rand)**0.5 + 2/m*((m**2+1)*(-m*(x1)-b)+ epsilon*my_rand)**0.5
    #print(time_vector)
    return time_vector

# def calculate_b(y_tensor, i, delta_x):
#     x1 = i * delta_x
#     x2 = (i + 1) * delta_x
#     return -(y_tensor[0]-y_tensor[1])/(x2-x1)*x1 + y_tensor[0]

for i in range(48000):
    # x_sample = torch.sort(torch.rand(N)*(x1-x0)+x0)[0] #Random sample
    x_sample = torch.linspace(x0, x1, N+1) #uniform sample
    y = net(torch.unsqueeze(x_sample, 1))

    time = calculate_precise_time(y, x_sample)
    loss = torch.sum(time)

    loss.backward()
    optimizer.step()
    optimizer.zero_grad()

    # if i % 2000 == 0:
    #     N += 2

    if i % 100 == 0 and i != 0:
        print(N)
        print(f"Epoch {i}, Loss: {loss.item():.6f}")
        # Evaluate the neural network
        x_eval = torch.linspace(x0, x1, N)
        y_eval = net(torch.unsqueeze(x_eval, 1))
        x_real, y_real = calculate_cycloid()
        plt.plot(x_real, y_real)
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

