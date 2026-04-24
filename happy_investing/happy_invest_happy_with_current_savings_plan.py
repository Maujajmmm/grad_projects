import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import matplotlib.pyplot as plt
import math
import imageio
import os
import time as timetime


def get_income_and_invest(start_date, death_date, starting_investment, desired_investments_at_death, retirement_age,
                          assumed_interest_rate, base_pay, yearly_raise, current_annual_saving_rate, percent_raise=0,
                          percent_raise_boolean=False):
    # Always use CPU
    device = torch.device('cpu')
    print(f"Using device: {device}")

    torch.manual_seed(1)
    starting_investment = torch.tensor(starting_investment, device=device)
    desired_investments_at_death = torch.tensor(desired_investments_at_death, device=device)
    a = torch.tensor(15000, device=device)  # h(money)=log_b(x/a)
    b = torch.tensor(1.26, device=device)
    r = torch.tensor(assumed_interest_rate, device=device)

    time_domain = torch.arange(start_date, death_date, step=1, device=device)


    def income(t):
        if percent_raise_boolean == False:
            return torch.where(t > retirement_age, torch.tensor(0, device=device), t * yearly_raise + base_pay)
        else:
            return torch.where(t > retirement_age, torch.tensor(0, device=device), base_pay * (1 + percent_raise) ** t)

    def contribution_func(current_annual_savings_rate, t):
        return torch.where(t > retirement_age, torch.tensor(0, device=device), -current_annual_savings_rate)



    my_income = income(time_domain)
    def get_retirement(starting_investment, start_date, retirement_age, r, k_tensor):
        y_old = starting_investment
        for i in range(int(retirement_age - start_date)+1):
            y_next = y_old * (1 + r) - k_tensor[i]
            y_old = y_next

        return torch.squeeze(y_old)
    contributions = contribution_func(current_annual_saving_rate, time_domain)
    # print(get_retirement(starting_investment, start_date, retirement_age, r, contributions))
    retirement_amount = get_retirement(starting_investment, start_date, retirement_age, r, contributions)

    def calculate_withdrawal(retirement_amount, desired_investments_at_death, r, retirement_age, death_date):
        T = death_date - retirement_age-1  # Total number of years in retirement
        # print(f"Years in retirement: {T}")

        # Special case for zero return rate (r = 0)
        if r == 0:
            return (retirement_amount - desired_investments_at_death) / T

        # Correct formula to account for desired investments left at death
        annual_withdrawal = ((retirement_amount - desired_investments_at_death * (1 + r) ** -T) * r) / (
                    1 - (1 + r) ** -T)

        return annual_withdrawal
    withdrawal = calculate_withdrawal(retirement_amount, desired_investments_at_death, r, retirement_age, death_date)


    def get_annuity_for_retirement(withdrawls, t):
        return torch.where(t <= retirement_age, torch.tensor(0, device=device), withdrawls)

    # print(get_annuity_for_retirement(withdrawal, time_domain))
    retirement_income = get_annuity_for_retirement(withdrawal, time_domain)

    def happiness_func(arr):
        # Initialize the output array with -9999
        result = np.full_like(arr, -9999, dtype=float)

        # Apply the formula only to non-negative values
        positive_mask = arr > 0
        result[positive_mask] = np.log(arr[positive_mask] / a) / np.log(b)

        return result

    # print(np.sum(happiness_func(my_income + contributions + retirement_income)))

    def get_all_y(starting_investment, start_date, death_date, r, invest_devest):
        y_old = starting_investment
        y_list = [y_old]
        for i in range(int(death_date - start_date)):
            # print(invest_devest[i])
            y_next = (y_old) * (1 + r) + invest_devest[i]
            y_old = y_next
            y_list.append(y_old)

        return np.array(y_list)

    # print(contributions.shape)
    # print(retirement_income.shape)
    # print(get_all_y(starting_investment, start_date, death_date, r, -contributions - retirement_income))
    # print(-contributions - retirement_income)
    return (
        np.sum(happiness_func(my_income+contributions + retirement_income)),  # total happiness
        time_domain,  # time_domain
        contributions + retirement_income, # contributions to your portfolio (can be negative (contribution) or position (divestment))
        happiness_func(my_income+contributions + retirement_income),  # happiness curve
        get_all_y(starting_investment, start_date, death_date, r, -contributions - retirement_income),  # investment portfolio
        my_income + contributions + retirement_income  # what you're living off of
    )


start_time = timetime.time()
print(get_income_and_invest(0, 50, 500000, 1000000, 30, 0.08, 200000, 3000, 80000))
print(timetime.time() - start_time)