import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from torch.autograd import Function
np.random.seed(42)
torch.manual_seed(42)
df = pd.read_csv('sampleheart.csv')

# Splitting the data into features (X) and labels (y)
X = df.iloc[:, 1:].values
y = df.iloc[:, 0].values

# Splitting the data into training and testing sets
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.3, random_state=42)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42)

# Convert data to PyTorch tensors
X_train_tensor = torch.FloatTensor(X_train)
y_train_tensor = torch.FloatTensor(y_train)
X_val_tensor = torch.FloatTensor(X_val)
y_val_tensor = torch.FloatTensor(y_val)
X_test_tensor = torch.FloatTensor(X_test)
y_test_tensor = torch.FloatTensor(y_test)


class SinActivationFunction(Function):
    @staticmethod
    def forward(ctx, input):
        ctx.save_for_backward(input)
        return input.sin()

    @staticmethod
    def backward(ctx, grad_output):
        input, = ctx.saved_tensors
        grad_input = grad_output * input.cos()  # Derivative of sin(x) is cos(x)
        return grad_input

# Define the sine activation function module
class SinActivation(torch.nn.Module):
    def forward(self, input):
        return SinActivationFunction.apply(input)

# Define the neural network for binary classification
class NeuralNetwork(nn.Module):
    def __init__(self, input_size, hidden_size, output_size):
        super(NeuralNetwork, self).__init__()
        self.fc1 = nn.Linear(input_size, hidden_size)
        self.sin = SinActivation()
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(hidden_size, hidden_size)
        self.fc3 = nn.Linear(hidden_size, output_size)

    def forward(self, x):
        x = self.fc1(x)
        x = self.sin(x)
        x = self.fc2(x)
        x = self.sin(x)
        x = self.fc3(x)
        return torch.sigmoid(x)  # Using sigmoid activation for binary classification


# Define hyperparameters
input_size = 22
hidden_size = 1024
output_size = 11
learning_rate = 0.001
num_epochs = 1000
patience = 10  # Number of epochs without improvement before early stopping

# Initialize the model
model = NeuralNetwork(input_size, hidden_size, output_size)

# Define binary cross-entropy loss function
criterion = nn.BCELoss()  # Binary Cross-Entropy Loss

# Define optimizer
optimizer = optim.Adam(model.parameters(), lr=learning_rate)

# Early stopping variables
best_val_loss = np.inf
early_stopping_counter = 0
y_train_tensor = y_train_tensor.unsqueeze(1).expand(-1, output_size)
y_val_tensor = y_val_tensor.unsqueeze(1).expand(-1, output_size)
# Training loop
for epoch in range(num_epochs):
    # Forward pass
    outputs = model(X_train_tensor)
    loss = criterion(outputs, y_train_tensor)

    # Backpropagation and optimization
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    # Validation
    with torch.no_grad():
        val_outputs = model(X_val_tensor)
        val_loss = criterion(val_outputs, y_val_tensor)

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            early_stopping_counter = 0
        else:
            early_stopping_counter += 1

        if early_stopping_counter >= patience:
            print(f'Early stopping at epoch {epoch + 1} due to no improvement in validation loss.')
            break

    if (epoch + 1) % 10 == 0:
        print(f'Epoch [{epoch + 1}/{num_epochs}], Loss: {loss.item():.4f}, Validation Loss: {val_loss.item():.4f}')

# Evaluation on the test set for accuracy
with torch.no_grad():
    test_outputs = model(X_test_tensor)
    test_predictions = (test_outputs >= 0.5).float()  # Convert to 0 or 1 based on threshold
    test_predictions = (test_predictions.mean(dim=1) >= 0.5).float()
    test_accuracy = torch.sum(test_predictions == y_test_tensor) / len(y_test_tensor)
    print(f'Test Accuracy: {test_accuracy.item():.4f}')