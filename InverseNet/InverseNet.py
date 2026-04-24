import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import numpy as np
import imageio
import os

np.random.seed(0)
torch.manual_seed(0)
# Define the neural network architecture
class SimpleNet(nn.Module):
    def __init__(self):
        super(SimpleNet, self).__init__()
        self.fc1 = nn.Linear(9, 128)  # Input layer to hidden layer
        self.sig = nn.Sigmoid()
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(128, 128)
        self.fc3 = nn.Linear(128, 128)
        self.fc4 = nn.Linear(128, 9)  # Hidden layer to output layer

    def forward(self, x):
        x = self.fc1(x)
        x = self.relu(x)
        x = self.fc2(x)
        x = self.relu(x)
        x = self.fc3(x)
        x = self.relu(x)
        x = self.fc4(x)
        return x

# Generate random input data and corresponding target (identity matrix)
def generate_data():
    input_data = torch.rand(3, 3) * 2 - 1  # Random values between -1 and 1
    target = torch.eye(3)  # Identity matrix
    return input_data, target

sample, target_sample = generate_data()


def save_array_as_image(data, filename, epoch, loss, cmap='viridis', fontsize=24):
    """
    Save a 2D NumPy array as an image with numbers.

    Parameters:
    - data: 2D NumPy array
    - filename: Name of the output image file (default is 'output_image.png')
    - cmap: Colormap for the background (default is 'viridis')
    - fontsize: Font size for the numbers (default is 12)
    """
    fig, ax = plt.subplots()

    # Plot the 2D array with numbers as text
    for j in range(len(data)):
        for i in range(len(data[j])):
            ax.text(2-i, j, str(data[j, i]), ha='left', va='top', fontsize=fontsize)

    # Optional: Set axis labels and title
    ax.set_title(f'Epoch [{epoch}], Loss: {loss.item()}')
    ax.set_xticks(np.arange(len(data[0])))
    ax.set_yticks(np.arange(len(data)))
    ax.set_xticklabels(np.arange(1, len(data[0]) + 1))
    ax.set_yticklabels(np.arange(1, len(data) + 1))
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_frame_on(False)

    # Save the plot as an image
    plt.grid(False)  # Add grid lines for better visibility
    plt.savefig(filename)
    plt.close()

file_name = []
# Training the model
def train_model(model, criterion, optimizer, num_epochs=35000):
    for epoch in range(num_epochs):
        input_data, target = generate_data()

        # Forward pass
        output = model(torch.flatten(input_data))
        out_2 = model(output)
        # Compute the loss
        loss = criterion(torch.matmul(torch.reshape(output, (3,3)),input_data), target) + criterion(torch.flatten(input_data), out_2)

        # Backward pass and optimization
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if epoch % 100 == 0:
            loss = criterion(torch.matmul(torch.reshape(model(torch.flatten(sample)), (3, 3)), sample), target)
            print(f'Epoch [{epoch}/{num_epochs}], Loss: {loss.item()}')
            print(torch.matmul(sample, torch.reshape(model(torch.flatten(sample)), (3,3))))
            filename = f'{epoch + 1}.png'
            file_name.append(filename)
            save_array_as_image(np.round(torch.matmul(sample, torch.reshape(model(torch.flatten(sample)), (3,3))).detach().numpy()), filename, epoch, loss)

# Create an instance of the model, loss function, and optimizer
model = SimpleNet()
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.00001)

# Train the model
train_model(model, criterion, optimizer)

with imageio.get_writer('brain.gif', mode='I', loop = 0) as writer:
    for filename in file_name:
        image = imageio.imread(filename)
        writer.append_data(image)

for filename in set(file_name):
    os.remove(filename)