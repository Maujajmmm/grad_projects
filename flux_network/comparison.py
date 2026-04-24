import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
import warnings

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
    thetas[:, N - 1] = rescale_to_range(X[:, N - 1], 0.0, np.pi)
    return thetas

# Try to import XGBoost; fall back if not available
try:
    from xgboost import XGBClassifier
    has_xgb = True
except Exception:
    has_xgb = False

# -------------------------
# Config
# -------------------------
RANDOM_STATE = 42
N_SPLITS = 5
TEST_SIZE_INNER = 0.2   # train/val split inside each fold's training set
N_EPOCHS_MLP = 200
VERBOSE = False

# -------------------------
# Data
# -------------------------
data = load_breast_cancer()
X = data.data          # (n_samples, n_features)
y = data.target        # 0/1 labels
thetas = angles_from_X(X)
X = hypersphere_from_angles(thetas, R=1.0)

# -------------------------
# Classifier factory
# -------------------------
def make_classifiers(random_state=RANDOM_STATE):
    cls = {}
    cls['RandomForest'] = RandomForestClassifier(n_estimators=200, random_state=random_state)
    cls['KNN'] = KNeighborsClassifier(n_neighbors=5)
    if has_xgb:
        cls['XGBoost'] = XGBClassifier(use_label_encoder=False, eval_metric='logloss', random_state=random_state, verbosity=0)
    else:
        cls['XGBoost'] = GradientBoostingClassifier(n_estimators=200, random_state=random_state)
    # MLP with 3 hidden layers 100 units each to match earlier request
    cls['MLP'] = MLPClassifier(hidden_layer_sizes=(100,100,100), activation='relu',
                              max_iter=N_EPOCHS_MLP, random_state=random_state)
    return cls

# -------------------------
# Helper: obtain probability scores for AUC
# -------------------------
def get_positive_scores(clf, X):
    """
    Return a 1D array of scores for the positive class.
    Prefer predict_proba[:,1], else decision_function, else raise ValueError.
    """
    if hasattr(clf, "predict_proba"):
        probs = clf.predict_proba(X)
        # some classifiers may return shape (n_samples, n_classes)
        if probs.shape[1] == 2:
            return probs[:, 1]
        # if multiclass >2, still return second column (not expected here)
        return probs[:, -1]
    elif hasattr(clf, "decision_function"):
        return clf.decision_function(X)
    else:
        raise ValueError(f"Classifier {clf.__class__.__name__} has neither predict_proba nor decision_function")

# -------------------------
# Cross-validation loop with metrics
# -------------------------
skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=RANDOM_STATE)
model_names = list(make_classifiers().keys())

# store lists per model
results = {name: {"acc": [], "auc": []} for name in model_names}

fold_idx = 0
for train_val_idx, test_idx in skf.split(X, y):
    fold_idx += 1
    # Outer test set
    X_trainval, X_test = X[train_val_idx], X[test_idx]
    y_trainval, y_test = y[train_val_idx], y[test_idx]

    # Inner train/val split (not strictly needed for this script, but kept for consistency)
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval, test_size=TEST_SIZE_INNER, stratify=y_trainval, random_state=RANDOM_STATE + fold_idx
    )

    # Standardize features (fit on train only)
    scaler = StandardScaler().fit(X_train)
    X_train_s = scaler.transform(X_train)
    X_val_s   = scaler.transform(X_val)
    X_test_s  = scaler.transform(X_test)

    # fresh classifiers
    classifiers = make_classifiers(random_state=RANDOM_STATE + fold_idx)

    for name, clf in classifiers.items():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            clf.fit(X_train_s, y_train)

        # Accuracy on test set
        y_pred_test = clf.predict(X_test_s)
        acc_test = accuracy_score(y_test, y_pred_test)
        results[name]["acc"].append(acc_test)

        # ROC AUC (try to get scores)
        try:
            scores = get_positive_scores(clf, X_test_s)
            # roc_auc_score requires at least two distinct target scores
            auc_test = roc_auc_score(y_test, scores)
        except Exception as e:
            # If we can't compute scores, append nan and continue
            auc_test = float("nan")
            if VERBOSE:
                print(f"Could not compute AUC for {name} on fold {fold_idx}: {e}")

        results[name]["auc"].append(auc_test)

    # optional per-fold print
    if VERBOSE:
        print(f"Fold {fold_idx} results:")
        for name in model_names:
            print(f"  {name}: acc={results[name]['acc'][-1]:.4f}, auc={results[name]['auc'][-1]}")

# -------------------------
# Summary printing
# -------------------------
print("\nPer-fold test accuracies and ROC AUCs, then mean ± std:\n")
for name in model_names:
    accs = np.array(results[name]["acc"], dtype=float)
    aucs = np.array(results[name]["auc"], dtype=float)

    print(f"Model: {name}")
    for i, (a, u) in enumerate(zip(accs, aucs), 1):
        auc_str = f"{u:.4f}" if not np.isnan(u) else "nan"
        print(f"  Fold {i}: Accuracy = {a:.4f}, AUC = {auc_str}")
    print(f"  -> Accuracy mean = {accs.mean():.4f} ± {accs.std(ddof=0):.4f}")
    if np.all(np.isnan(aucs)):
        print("     AUC: all folds NaN (no scoring available)")
    else:
        # ignore NaNs when computing mean/std for AUC
        auc_mean = np.nanmean(aucs)
        auc_std = np.nanstd(aucs, ddof=0)
        print(f"     AUC mean = {auc_mean:.4f} ± {auc_std:.4f}")
    print()
