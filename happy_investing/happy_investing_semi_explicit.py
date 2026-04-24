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
t0 = 0
y0 = torch.tensor(0.0, device=device)  # Move y0 to device
t1 = 60
y1 = torch.tensor(1000000.0, device=device)
a = torch.tensor(15000, device=device)  # h(money)=log_b(x/a)
b = torch.tensor(1.26, device=device)
r = torch.tensor(0.12, device=device)
retirement_age = 40
delta_t = 1
file_name = []
base_pay = 40000
yearly_raise = 5000
percent_raise = 0.05
percent_raise_boolean = True




def contributions(a, b, income_function, m, c, time_domain):
    return b**(m*time_domain+c+torch.log(a)/torch.log(b))-income_function(time_domain)


def gety1(y0, t0, t1, r, k_tensor):
    y_old = y0
    for i in range(int(t1 - t0)):
        y_next = y_old * (1+r) - k_tensor[i]
        y_old = y_next

    return torch.squeeze(y_old)


def get_all_y(y0, t0, t1, r, k_tensor):
    y_old = y0
    y_list = torch.ones(int(t1 - t0))
    # print(t0_scalar)
    # print(t1_scalar)
    for i in range(int(t1 - t0)):
        y_next = y_old * (1+r) - k_tensor[i]
        y_old = y_next
        y_list[i] = y_old
    return torch.squeeze(y_list)

class invest(nn.Module):
    def __init__(self, base, proportion_of_happiness):
        super(invest, self).__init__()
        self.params = nn.Parameter(torch.tensor([0.1757,  proportion_of_happiness*torch.log(base/a)/torch.log(b)]), requires_grad=True)

    def forward(self):
        return self.params


def get_total_happiness(a, b, m, c, t1):
    return m/2*t1**2+(c)*t1


net = invest(base_pay, 0.9).to(device)  # Move model to device
optimizer = optim.Adam(net.parameters(), lr=0.01)

start_time = timetime.time()


def income(t):
    if percent_raise_boolean == False:
        return torch.where(t > retirement_age, torch.tensor(0, device=device), t * yearly_raise + base_pay)
    else:
        return torch.where(t > retirement_age, torch.tensor(0, device=device), base_pay * (1 + percent_raise) ** t)




for i in range(302):
    t = torch.arange(t0, t1, step=1, device=device)
    optimizer.zero_grad()
    k = net()

    cont = contributions(a,b, income,k[0], k[1], t)
    # print(cont)
    final_amount = gety1(y0, t0, t1, r, cont)
    # print(final_amount)
    # print(loss_integral)
    loss = (final_amount-y1)**2
    loss.backward()
    optimizer.step()

    if (i+1) % 300 == 0:
        print(f"Epoch {i}, happiness over life: {get_total_happiness(a,b,k[0],k[1],t1).item():.6f}")
        now_time = timetime.time()
        elapsed = now_time - start_time
        print(f"Elapsed time (seconds): {elapsed :.2f}")
        print(f"Epoch {i}, Final retirement amount: {final_amount.item():.6f}")
        print(k)

        # Visualization
        plt.figure(figsize=(16, 4))
        plt.subplot(1, 4, 1)
        plt.plot(t[int(t0):int(retirement_age)].detach().cpu().numpy(), cont[int(t0):int(retirement_age)].detach().cpu().numpy(), color='magenta')
        plt.xlabel("Time")
        plt.ylabel("Investment/Devestment")
        plt.title("Investment (pre-retirement)")

        plt.subplot(1, 4, 2)
        plt.plot(t[int(retirement_age):int(t1)].detach().cpu().numpy(), cont[int(retirement_age):int(t1)].detach().cpu().numpy(), color='blue')
        plt.xlabel("Time")
        plt.ylabel("Investment/Devestment")
        plt.title("Investment (post-retirement)")

        # Create the plot
        plt.subplot(1, 4, 3)
        y = t.detach().cpu().numpy() * k[0].detach().cpu().numpy() + k[1].detach().cpu().numpy()

        plt.plot(t.detach().cpu().numpy(), y, color='green', label='Happiness Curve')

        # Highlight the area under the curve
        plt.fill_between(t.detach().cpu().numpy(), y, color='blue', alpha=0.2, label='Area Under Curve')

        # Add labels, title, and limits
        plt.xlabel("Time")
        plt.ylabel("Well-being")
        area = k[0].detach().cpu().numpy() / 2 * t1 ** 2 + k[1].detach().cpu().numpy() * t1 - \
               (k[0].detach().cpu().numpy() / 2 * t0 ** 2 + k[1].detach().cpu().numpy() * t0)
        plt.title(f"Life time Happiness: {area}")
        plt.ylim([0, 40])
        plt.legend()


        plt.subplot(1, 4, 4)
        plt.plot(t.detach().cpu().numpy(), get_all_y(y0, t0, t1, r, cont).detach().cpu().numpy(), color='orange')
        plt.xlabel("Time")
        plt.ylabel("Investments value")
        plt.title('Investment Portfolio')
        plt.show()


