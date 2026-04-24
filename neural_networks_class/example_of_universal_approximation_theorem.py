import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import numpy as np
import imageio
import os

# Create dataset
t = torch.linspace(-2, 2, 50).view(-1, 1)
y_true = t ** 3 - t


for i in range(10):
    nodes = i*5
    # Define neural network: 1 hidden layer with 1 node
    class SimpleNet(nn.Module):
        def __init__(self):
            super(SimpleNet, self).__init__()
            self.hidden = nn.Linear(1, nodes)  # 1 hidden node
            self.relu = nn.ReLU()
            self.output = nn.Linear(nodes, 1)

        def forward(self, x):
            x = self.hidden(x)
            x = self.relu(x)
            x = self.output(x)
            return x


    net = SimpleNet()
    criterion = nn.MSELoss()
    optimizer = optim.Adam(net.parameters(), lr=0.1)

    # Training loop
    epochs = 300
    os.makedirs("frames", exist_ok=True)  # folder to store images
    filenames = []

    for epoch in range(epochs):
        optimizer.zero_grad()
        y_pred = net(t)
        loss = criterion(y_pred, y_true)
        loss.backward()
        optimizer.step()

        # Save plot every few epochs
        if epoch % 5 == 0 or epoch == epochs - 1:
            plt.figure()
            plt.plot(t.detach().numpy(), y_true.detach().numpy(), label="True function")
            plt.plot(t.detach().numpy(), y_pred.detach().numpy(), color="red", label="Model prediction")
            plt.title(f"Epoch {epoch + 1}, Loss: {loss.item():.4f}")
            plt.legend()
            filename = f"frames/epoch_{epoch}.png"
            plt.savefig(filename)
            plt.close()
            filenames.append(filename)

    # Create GIF
    with imageio.get_writer(f"{nodes}_node.gif", mode="I", duration=0.1, loop=0) as writer:
        for filename in filenames:
            image = imageio.imread(filename)
            writer.append_data(image)

    print("GIF saved as training_progress.gif")