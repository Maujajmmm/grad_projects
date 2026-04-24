import numpy as np
from sklearn.datasets import load_iris
from sklearn.datasets import load_breast_cancer
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.model_selection import StratifiedKFold, train_test_split
from torch.utils.data import TensorDataset, DataLoader

def rescale_to_range(col, a, b, eps=1e-12):
    """Linearly rescale 1D array col to range [a,b]. If constant column, map to midpoint."""
    col = col.astype(float)
    mn, mx = col.min(), col.max()
    if abs(mx - mn) < eps:
        return np.full_like(col, 0.5 * (a + b))
    return a + (col - mn) * (b - a) / (mx - mn)

def angles_from_X(X):
    """
    Map features of X to hyperspherical angles:
      - first N-1 columns -> [0, pi]
      - last column        -> [0, 2*pi)
    Returns theta array shape (n_samples, N)
    """
    X = np.asarray(X, dtype=float)
    n, N = X.shape
    thetas = np.empty_like(X)

    # map columns 0..N-2 -> [0, pi]
    for j in range(N - 1):
        thetas[:, j] = rescale_to_range(X[:, j], 0.0, np.pi)

    # last column -> [0, 2*pi)
    thetas[:, N - 1] = rescale_to_range(X[:, N - 1], 0.0, 2*np.pi)
    return thetas

def hypersphere_from_angles(thetas, R=1.0):
    """
    Given thetas shape (n_samples, N) produce coordinates on S^N in R^{N+1}.
    Uses the convention:
      x1 = R * cos(theta1)
      x2 = R * sin(theta1) * cos(theta2)
      ...
      xN = R * sin(theta1)*...*sin(theta_{N-1}) * cos(theta_N)
      x_{N+1} = R * sin(theta1)*...*sin(theta_{N-1}) * sin(theta_N)
    Returns array shape (n_samples, N+1).
    """
    thetas = np.asarray(thetas, dtype=float)
    n, N = thetas.shape
    out = np.empty((n, N + 1), dtype=float)

    # compute cos and sin arrays
    cos_t = np.cos(thetas)
    sin_t = np.sin(thetas)

    # x1
    out[:, 0] = R * cos_t[:, 0]

    # intermediate coordinates x2..xN
    # keep track of product of sines: sin_prod = sin(theta1)*...*sin(theta_{k-1})
    sin_prod = np.ones(n, dtype=float)
    for k in range(1, N):
        sin_prod = sin_prod * sin_t[:, k - 1]          # product up to theta_{k-1}
        out[:, k] = R * sin_prod * cos_t[:, k]         # x_{k+1} for 0-indexed arrays

    # last coordinate x_{N+1} (k = N)
    sin_prod = sin_prod * sin_t[:, N - 1]             # include sin(theta_N)
    out[:, N] = R * sin_prod

    return out


breast = load_breast_cancer()
X = breast.data
y = breast.target
y = y * 2 - 1

thetas = angles_from_X(X)
X_on_sphere = hypersphere_from_angles(thetas, R=1.0)



class SimpleClassifier(nn.Module):
    def __init__(self, input_dim, num_classes, hidden_dim=1000):
        super(SimpleClassifier, self).__init__()
        # Three hidden layers of width 100
        self.fc1 = nn.Linear(input_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, hidden_dim)
        self.fc3 = nn.Linear(hidden_dim, hidden_dim)
        # Output layer
        self.out = nn.Linear(hidden_dim, input_dim)

    def forward(self, x):
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        x = F.relu(self.fc3(x))
        x = self.out(x)  # logits (no softmax here)
        return x


def set_seed(seed=42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

def accuracy_from_logits(logits, targets):
    preds = torch.argmax(logits, dim=1)
    return (preds == targets).float().mean().item()


class AngleLoss(nn.Module):
    """
    Loss = mean(angle(u,v)) + λ * (sum(dot(u,v)) - 1)^2
    """
    def __init__(self, eps=1e-8, lam=1.0):
        super().__init__()
        self.eps = eps
        self.lam = lam  # weight for the dot-product constraint

    def forward(self, u, v, scalar):
        u = u.float()
        v = v.float() * scalar.float()

        # cosine similarity
        dot = torch.sum(u * v, dim=-1)                 # [batch]
        norm_u = torch.norm(u, dim=-1)
        norm_v = torch.norm(v, dim=-1)
        cos_theta = dot / (norm_u * norm_v + self.eps)

        # angle
        theta = torch.acos(torch.clamp(cos_theta, -1.0 + self.eps, 1.0 - self.eps))
        angle_loss = theta.mean()

        # dot product constraint
        dot_sum = dot.sum()
        constraint = (dot_sum - 10.0) ** 2

        # total loss
        loss = angle_loss + constraint#+ ((dot**2-1)**2).sum()
        return loss

def angle_accuracy(u, v, scalar, eps=1e-8):
    """
    Accuracy = mean( 1 if angle(u,v)<pi/2 else 0 )
    """
    u = u.float()
    v = v.float() * scalar.float()

    dot = torch.sum(u * v, dim=-1)
    norm_u = torch.norm(u, dim=-1)
    norm_v = torch.norm(v, dim=-1)
    cos_theta = dot / (norm_u * norm_v + eps)
    cos_theta = torch.clamp(cos_theta, -1.0 + eps, 1.0 - eps)

    theta = torch.acos(cos_theta)  # [batch]
    correct = (theta < (torch.pi / 2)).float()
    return correct.mean()

n_splits = 5
skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
n_epochs = 80
batch_size = 16
hidden_dim = 100
lr = 0.001

fold_accuracies = []

set_seed(42)
for fold, (train_idx, test_idx) in enumerate(skf.split(X_on_sphere, y), 1):
    # create fold datasets
    X_trainval = X_on_sphere[train_idx]
    y_trainval = y[train_idx]
    X_test = X_on_sphere[test_idx]
    y_test = y[test_idx]

    # split trainval -> train / val (80/20)
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval, test_size=0.2, stratify=y_trainval, random_state=fold*10
    )

    # convert to tensors
    X_train_t = torch.tensor(X_train, dtype=torch.float32, device=device)
    y_train_t = torch.tensor(y_train, dtype=torch.long, device=device)
    X_val_t = torch.tensor(X_val, dtype=torch.float32, device=device)
    y_val_t = torch.tensor(y_val, dtype=torch.long, device=device)
    X_test_t = torch.tensor(X_test, dtype=torch.float32, device=device)
    y_test_t = torch.tensor(y_test, dtype=torch.long, device=device)

    train_loader = DataLoader(TensorDataset(X_train_t, y_train_t), batch_size=batch_size, shuffle=True)
    val_loader   = DataLoader(TensorDataset(X_val_t, y_val_t), batch_size=batch_size, shuffle=False)

    # fresh model for this fold
    input_dim = X_on_sphere.shape[1]   # N+1
    num_classes = len(np.unique(y))
    model = SimpleClassifier(input_dim, num_classes, hidden_dim=hidden_dim).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = AngleLoss()

    best_val_acc = 0.0
    best_state = None

    # training loop
    for epoch in range(1, n_epochs + 1):
        model.train()
        running_loss = 0.0
        running_acc = 0.0
        nb = 0
        for xb, yb in train_loader:
            optimizer.zero_grad()
            flux = model(xb)
            loss = criterion(flux, xb, yb.unsqueeze(1))
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            running_acc += angle_accuracy(flux, xb, yb.unsqueeze(1))
            nb += 1
        train_loss = running_loss / nb
        train_acc = running_acc / nb

        # validation
        model.eval()
        val_loss = 0.0
        val_acc = 0.0
        nvb = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                flux = model(xb)
                loss = criterion(flux, xb, yb.unsqueeze(1))
                val_loss += loss.item()
                val_acc += angle_accuracy(flux, xb, yb.unsqueeze(1))
                nvb += 1
        val_loss = val_loss / nvb
        val_acc = val_acc / nvb

        # keep best val model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        # optional per-epoch print (every 20 epochs)
        if epoch % 20 == 0 or epoch == 1:
            print(f"Fold {fold} Epoch {epoch:03d} | train loss {train_loss:.4f}, acc {train_acc:.4f} | val loss {val_loss:.4f}, acc {val_acc:.4f}")

    # load best model (by val acc) and evaluate on fold test set
    model.load_state_dict(best_state)
    model.to(device)
    model.eval()
    with torch.no_grad():
        flux = model(X_test_t)
        test_acc = angle_accuracy(flux, X_test_t, y_test_t.unsqueeze(1))
        fold_accuracies.append(test_acc)
    print(f"Fold {fold} finished. Best val acc: {best_val_acc:.4f} | Test acc: {test_acc:.4f}\n")

# -------------------------
# Summary
# -------------------------
fold_accuracies = np.array(fold_accuracies)
print("Per-fold test accuracies:", np.round(fold_accuracies, 4))
print("Mean test accuracy: {:.4f} ± {:.4f}".format(fold_accuracies.mean(), fold_accuracies.std(ddof=0)))

