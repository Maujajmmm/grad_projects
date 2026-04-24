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
N = 60
t0 = 0
y0 = torch.tensor(0.0, device=device)  # Move y0 to device
t1 = 60
y1 = torch.tensor(0.0, device=device)
a = torch.tensor(24.19, device=device)  # Move constants to device
b = torch.tensor(1.13, device=device)
r = torch.tensor(0.1, device=device)
retirement_age = 40
delta_t = 1
file_name = []


def income(t):
    return torch.where(t > retirement_age, torch.tensor(0, device=device), t * 2 + 40)



def gety1(y0, t0, t1, N, k_tensor):
    y_old = y0
    t0_scalar = t0.item() if isinstance(t0, torch.Tensor) else t0
    t1_scalar = t1.item() if isinstance(t1, torch.Tensor) else t1
    for i in range(int(t1_scalar - t0_scalar)):
        idx = int(i / (t1_scalar - t0_scalar) * N)  # Calculate the index as a scalar
        # print(idx)
        y_next = y_old * 1.1 - k_tensor[idx]
        y_old = y_next

    return torch.squeeze(y_old)
def get_all_y(y0, t0, t1, N, k_tensor):
    y_old = y0

    t0_scalar = t0.item() if isinstance(t0, torch.Tensor) else t0
    t1_scalar = t1.item() if isinstance(t1, torch.Tensor) else t1
    y_list = torch.ones(int(t1_scalar - t0_scalar))
    # print(t0_scalar)
    # print(t1_scalar)
    for i in range(int(t1_scalar - t0_scalar)):
        idx = int(i / (t1_scalar - t0_scalar) * N)  # Calculate the index as a scalar
        # print(idx)
        y_next = y_old * 1.1 - k_tensor[idx]
        y_old = y_next
        y_list[i] = y_old
    return torch.squeeze(y_list)

class invest(nn.Module):
    def __init__(self):
        super(invest, self).__init__()
        self.params = nn.Parameter(torch.cat((
            torch.full((N // 3,), -10.0),  # First third with -10
            torch.linspace(-10.0, 50.0, N // 3),  # Second third with linspace from -10 to 50
            torch.linspace(400.0, 800.0, N - 2 * (N // 3))  # Final third with linspace from 400 to 800
        )), requires_grad=True)

    def forward(self, t, retirement_age):


        return self.params


net = invest().to(device)  # Move model to device
optimizer = optim.Adam(net.parameters(), lr=0.2)


def loss_fn(output, delta_t):
    integral = torch.trapezoid(output, dx=delta_t)
    return integral


def happiness(money):
    return torch.where(money <= 0, torch.tensor(-200, device=device), torch.log(money / a) / torch.log(b))


def extend_tensor(tensor, target_length):
    """
    Extends a 1D tensor by repeating each element enough times to reach the target length.

    Args:
        tensor (torch.Tensor): The input 1D tensor.
        target_length (int): The desired length of the output tensor.

    Returns:
        torch.Tensor: The extended tensor.
    """
    # Compute the number of times each element should be repeated
    num_elements = len(tensor)
    if target_length % num_elements != 0:
        raise ValueError("Target length must be a multiple of the tensor length.")

    repeat_count = target_length // num_elements

    # Repeat each element the required number of times
    extended_tensor = tensor.repeat_interleave(repeat_count)

    return extended_tensor

def add_tensors_segmentwise(tensor1, tensor2):
    """
    Adds tensor2 to tensor1 segmentwise. Each element of tensor2 is added to
    a corresponding segment of tensor1.

    Args:
        tensor1 (torch.Tensor): The larger tensor (e.g., size 100).
        tensor2 (torch.Tensor): The smaller tensor (e.g., size 10).

    Returns:
        torch.Tensor: The result of adding tensor2 to tensor1 segmentwise.
    """
    # Ensure the segment size is consistent
    segment_size = len(tensor1) // len(tensor2)
    if len(tensor1) % len(tensor2) != 0:
        raise ValueError("The size of tensor1 must be evenly divisible by the size of tensor2.")

    # Create a view of tensor1 segmented by the size of tensor2
    tensor1_segments = tensor1.view(len(tensor2), segment_size)

    # Add tensor2 to each segment
    result_segments = tensor1_segments + tensor2.view(-1, 1)

    # Flatten the result back to the original shape of tensor1
    return result_segments.view(-1)

start_time = timetime.time()

for i in range(100001):
    t = torch.arange(t0, t1, step=1, device=device)
    optimizer.zero_grad()
    k = net(torch.unsqueeze(t, 1), retirement_age)

    # print(k)
    # print(income(t))

    final_amount = gety1(y0, t0, t1, N, k) - y0


    happy_points = happiness(add_tensors_segmentwise(income(t),torch.squeeze(k)))
    # print(add_tensors_segmentwise(income(t), torch.squeeze(k)))
    # print(happy_points)
    # print(happy_points)
    loss_integral = -loss_fn(torch.squeeze(happy_points), delta_t)
    # print(loss_integral)
    loss = loss_integral*100 + 0.01*final_amount**2
    loss.backward()
    optimizer.step()

    if i % 2000 == 0:
        k2 = extend_tensor(k, int(t1-t0))
        print(f"Epoch {i}, happiness over life: {-loss_integral.item():.6f}")
        now_time = timetime.time()
        elapsed = now_time - start_time
        print(f"Elapsed time (seconds): {elapsed :.2f}")
        print(f"Epoch {i}, Final retirement amount: {final_amount.item():.6f}")
        print(k)

        # Visualization
        plt.figure(figsize=(16, 4))
        plt.subplot(1, 4, 1)
        plt.plot(t[int(t0):int(retirement_age)].detach().cpu().numpy(), k2[int(t0):int(retirement_age)].detach().cpu().numpy(), color='blue')
        plt.xlabel("Time")
        plt.ylabel("Investment/Devestment")
        plt.title("Investment (pre-retirement)")

        plt.subplot(1, 4, 2)
        plt.plot(t[int(retirement_age):int(t1)].detach().cpu().numpy(), k2[int(retirement_age):int(t1)].detach().cpu().numpy(), color='blue')
        plt.xlabel("Time")
        plt.ylabel("Investment/Devestment")
        plt.title("Investment (post-retirement)")

        plt.subplot(1, 4, 3)
        plt.plot(t.detach().cpu().numpy(), happy_points.detach().cpu().numpy(), color='red')
        plt.xlabel("Time")
        plt.ylabel("Well-being")
        plt.title(f"Life time Happiness: {-loss_integral.item()}")

        plt.subplot(1, 4, 4)
        plt.plot(t.detach().cpu().numpy(), get_all_y(y0, t0, t1, N, k).detach().cpu().numpy(), color='red')
        plt.xlabel("Time")
        plt.ylabel("Investments value")
        plt.title('Investment Portfolio')

        plt.tight_layout()
        filename = f"{i}.png"
        plt.savefig(filename)
        file_name.append(filename)
        plt.close()

with imageio.get_writer('My_gif_high_learning_rate.gif', mode='I', loop=0) as writer:
    for filename in file_name:
        image = imageio.imread(filename)
        writer.append_data(image)
for filename in set(file_name):
    os.remove(filename)
