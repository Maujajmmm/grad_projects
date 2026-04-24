import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
import math
import imageio
import os
import time as timetime

def get_income_and_invest(start_date, death_date, starting_investment, desired_investments_at_death, retirement_age, assumed_interest_rate, base_pay, yearly_raise, percent_raise=0, percent_raise_boolean=False):
    # Always use CPU
    device = torch.device('cpu')
    print(f"Using device: {device}")

    torch.manual_seed(1)
    starting_investment = torch.tensor(starting_investment, device=device)
    desired_investments_at_death = torch.tensor(desired_investments_at_death, device=device)
    a = torch.tensor(15000, device=device)  # h(money)=log_b(x/a)
    b = torch.tensor(1.26, device=device)
    r = torch.tensor(assumed_interest_rate, device=device)
    delta_t = 1
    file_name = []





    def contributions(a, b, income_function, m, c, time_domain):
        return b**(m*time_domain+c+torch.log(a)/torch.log(b))-income_function(time_domain)

    def get_total_happiness(a, b, m, c, death_date):
        return m / 2 * death_date ** 2 + (c) * death_date

    def gety1(starting_investment, start_date, death_date, r, k_tensor):
        y_old = starting_investment
        for i in range(int(death_date - start_date)):
            y_next = y_old * (1+r) - k_tensor[i]
            y_old = y_next

        return torch.squeeze(y_old)

    class invest(nn.Module):
        def __init__(self, base, proportion_of_happiness):
            super(invest, self).__init__()
            self.params = nn.Parameter(torch.tensor([0.1757,  proportion_of_happiness*torch.log(base/a)/torch.log(b)]), requires_grad=True)

        def forward(self):
            return self.params

    def get_all_y(starting_investment, start_date, death_date, r, k_tensor):
        y_old = starting_investment
        y_list = torch.ones(int(death_date - start_date))
        # print(t0_scalar)
        # print(t1_scalar)
        for i in range(int(death_date - start_date)):
            y_next = y_old * (1 + r) - k_tensor[i]
            y_old = y_next
            y_list[i] = y_old
        return torch.squeeze(y_list)


    prop = 0.9 #proportion of happiness you could have without investing, mixture of reasonable with most happiness


    net = invest(base_pay, prop).to(device)  # Move model to device
    optimizer = optim.Adam(net.parameters(), lr=0.01)


    def income(t):
        if percent_raise_boolean == False:
            return torch.where(t > retirement_age, torch.tensor(0, device=device), t * yearly_raise + base_pay)
        else:
            return torch.where(t > retirement_age, torch.tensor(0, device=device), base_pay * (1 + percent_raise)**t)

    for i in range(201):
        t = torch.arange(start_date, death_date, step=1, device=device)
        optimizer.zero_grad()
        k = net()

        cont = contributions(a,b, income,k[0], k[1], t)
        # print(cont)
        final_amount = gety1(starting_investment, start_date, death_date, r, cont)
        # print(final_amount)
        # print(loss_integral)
        loss = (final_amount-desired_investments_at_death)**2
        loss.backward()
        optimizer.step()
    slope = k.detach().cpu().numpy()[0]
    y_int = k.detach().cpu().numpy()[1]

    return (
        get_total_happiness(a, b, k[0], k[1], death_date).item(),  # total happiness
        t.detach().cpu().numpy(),  # time_domain
        cont.detach().cpu().numpy(), # contributions to your portfolio (can be negative (contribution) or position (divestment))
        t.detach().cpu().numpy()*slope+y_int,  # happiness curve
        get_all_y(starting_investment, start_date, death_date, r, cont).detach().cpu().numpy(),  # investment portfolio
        income(t).detach().cpu().numpy() + cont.detach().cpu().numpy()  # what you're living off of
    )

start_time = timetime.time()
print(get_income_and_invest(0, 50, 500000, 0, 30, 0.08, 200000, 6000))
print(timetime.time() - start_time)