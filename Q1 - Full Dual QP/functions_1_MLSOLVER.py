"""
functions_1_MLSOLVER.py  --  Question 1: solution of the dual SVM problem

Functions marked GIVEN are already written: do not modify them.
All the other functions were written by the group.

Do NOT change the names, the arguments and the output shapes.

CONVENTIONS (the same in all the questions)
  * X is a matrix (P, n), one row per pattern (n = 784 pixels);  y is an array (P,).
  * alpha is ONE 1-D array (P,).
  * Q is the (P, P) matrix of the quadratic term of the dual problem.
  * C, gamma and kernel are ALWAYS input arguments (no global variables).
  * kernel is the string 'poly' or 'gaussian':
    we use the Gaussian kernel.
"""

import os
import time
import numpy as np
from cvxopt import matrix, solvers               # QP solver used for the dual problem
from sklearn.model_selection import KFold
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay
import matplotlib
matplotlib.use("Agg")                            # the plot is only SAVED, never shown on screen
import matplotlib.pyplot as plt


# ----------------------------------------------------------------------------------------------
# DATA
# ----------------------------------------------------------------------------------------------
def load_mnist(path, kind='train'): 
    """GIVEN. Load MNIST data from `path` (the folder that contains the files not compressed)"""
    labels_path = os.path.join(path,
                               '%s-labels.idx1-ubyte'
                               % kind)
    images_path = os.path.join(path,
                               '%s-images.idx3-ubyte'
                               % kind)

    with open(labels_path, 'rb') as lbpath:
        labels = np.frombuffer(lbpath.read(), dtype=np.uint8,
                               offset=8)

    with open(images_path, 'rb') as imgpath:
        images = np.frombuffer(imgpath.read(), dtype=np.uint8,
                               offset=16).reshape(len(labels), 784)

    return images, labels


def data_extraction(path):
    """GIVEN. We are only interested in the items with label 1 and 5.
    Only a subset of 1000 samples per class will be used (the first 1000 of each class)."""
    X_all_labels, y_all_labels = load_mnist(path, kind='train')

    indexLabel1 = np.where((y_all_labels==1))
    xLabel1 =  X_all_labels[indexLabel1][:1000,:].astype('float64')
    yLabel1 = y_all_labels[indexLabel1][:1000].astype('float64')

    indexLabel5 = np.where((y_all_labels==5))
    xLabel5 =  X_all_labels[indexLabel5][:1000,:].astype('float64')
    yLabel5 = y_all_labels[indexLabel5][:1000].astype('float64')

    return xLabel1, yLabel1, xLabel5, yLabel5


def scale_data(X_fit, X_other): 
    """Scaling of the data (it is necessary before the optimization), e.g. with MinMaxScaler or StandardScaler.
    X_fit is used to fit the scaler, then the same scaler is applied to X_other.
    Inputs : X_fit (P1, n) data used to fit the scaling,  X_other (P2, n)
    Output : X_fit_scaled (P1, n),  X_other_scaled (P2, n)
    """
    scalar = MinMaxScaler()
    X_fit_scaled = scalar.fit_transform(X_fit)
    X_other_scaled = scalar.transform(X_other)
    return X_fit_scaled, X_other_scaled


# ----------------------------------------------------------------------------------------------
# KERNEL AND DUAL PROBLEM
# ----------------------------------------------------------------------------------------------
def polynomial_kernel(X, Z, gamma):
    """Polynomial kernel for ALL the pairs at once (no loop over the patterns):
    Inputs : X (P1, n),  Z (P2, n),  gamma (degree of the polynomial)
    Output : K (P1, P2)
    """
    K = (1 + np.dot(X, Z.T)) ** gamma
    return K    


def gaussian_kernel(X, Z, gamma):
    """Gaussian (RBF) kernel for ALL the pairs at once (no loop over the patterns):
    Inputs : X (P1, n),  Z (P2, n),  gamma
    Output : K (P1, P2)  
    """
    P1 = X.shape[0]
    P2 = Z.shape[0]
    norm_X = np.reshape(np.sum(X**2, axis=1), (P1, 1))  # (P1, 1)
    norm_Z = np.reshape(np.sum(Z**2, axis=1), (1, P2))  # (1, P2)
    XZ = np.dot(X, Z.T)  # (P1, P2)
    D = norm_X + norm_Z - 2 * XZ  # (P1, P2): squared distances
    K = np.exp(-gamma * D)
    return K


def kernel_matrix(X, Z, gamma, kernel):
    """GIVEN. Calls the kernel chosen with the string kernel ('poly' or 'gaussian').  Output: K (P1, P2)."""
    if kernel == 'poly':
        return polynomial_kernel(X, Z, gamma)
    if kernel == 'gaussian':
        return gaussian_kernel(X, Z, gamma)
    raise ValueError("kernel must be 'poly' or 'gaussian'")


def build_Q(X, y, gamma, kernel):
    """Matrix of the quadratic term of the dual problem
    Inputs : X (P, n),  y (P,),  gamma,  kernel
    Output : Q (P, P)  
    """
    P = X.shape[0]
    K = kernel_matrix(X, X, gamma, kernel)  # (P, P)
    y_i = np.reshape(y, (P, 1))  # (P, 1)
    y_j = np.reshape(y, (1, P))  # (1, P)
    Y = np.dot(y_i, y_j)  # (P, P): Y_ij = y_i y_j
    Q = Y * K  # (P, P)
    return Q


def dual_objective(alpha, Q): 
    """Objective function of the dual problem  
    Inputs : alpha (P,),  Q (P, P)
    Output : a scalar (float)
    """
    Q_alpha = np.dot(Q, alpha)  # (P,)
    f = 1/2 * np.dot(alpha, Q_alpha) - np.sum(alpha)  
    return f

def dual_gradient(alpha, Q):
    """Gradient of the dual objective 
    Inputs : alpha (P,),  Q (P, P)
    Output : array (P,)
    """
    P = alpha.shape[0]
    grad = np.dot(Q, alpha) - np.ones(P)  # (P,)
    return grad

# ----------------------------------------------------------------------------------------------
# OPTIMALITY CONDITIONS (KKT)
# ----------------------------------------------------------------------------------------------
def R_S_sets(alpha, y, C, tol): 
    """Index sets of the KKT conditions of the dual problem:
    tol : alpha_i is considered equal to 0 (or to C) when it is closer than tol to the bound
          (choose tol small with respect to C). 
    Inputs : alpha (P,),  y (P,),  C,  tol
    Output : R, S   1-D arrays of indices
    """
    below_C = alpha < C - tol
    above_0 = alpha > tol
    R = (below_C & (y == 1)) | (above_0 & (y == -1))
    S = (below_C & (y == -1)) | (above_0 & (y == 1))
    R = np.where(R)[0]
    S = np.where(S)[0]
    return R, S


def m_M(alpha, grad, y, C, tol):
    """The two quantities of the optimality condition:
    Inputs : alpha (P,),  grad (P,) = grad f(alpha),  y (P,),  C,  tol (as in R_S_sets)
    Output : m, M   (two floats)
    """
    R, S = R_S_sets(alpha, y, C, tol)
    v = -y * grad                      # -y_i * grad_i
    if R.shape[0] == 0:
        m = float("-inf")
    else:
        m = float(np.max(v[R]))
    if S.shape[0] == 0:
        M = float("inf")
    else:
        M = float(np.min(v[S]))
    return m, M


# ----------------------------------------------------------------------------------------------
# CLASSIFIER
# ----------------------------------------------------------------------------------------------
def compute_b(alpha, X, y, C, gamma, kernel, tol):
    """Bias b* of the decision function, obtained from the KKT conditions.
    Inputs : alpha (P,), X (P, n) training data, y (P,), C, gamma, kernel, tol
    Output : b (float)
    """
    free = (alpha > tol) & (alpha < C - tol)     # free support vectors: 0 < alpha_i < C
    F = np.where(free)[0]
    if F.shape[0] > 0:
        K_F = kernel_matrix(X, X[F], gamma, kernel)  # (P, |F|)
        s = np.dot((alpha * y), K_F)  # (|F|,)
        b_values = y[F] - s  # (|F|,)
        b = np.sum(b_values) / F.shape[0]  # average over the free support vectors
    else:
        Q = build_Q(X, y, gamma, kernel)
        grad = dual_gradient(alpha, Q)
        m, M = m_M(alpha, grad, y, C, tol)
        if m == float("-inf"):
            b = M
        elif M == float("inf"):
            b = m
        else:
            b = (m + M) / 2.0   
    return float(b)


def decision_function(alpha, b, X_train, y_train, X_new, gamma, kernel):
    """Decision function of the SVM for ALL the new patterns at once (no loop over the patterns):
    Inputs : alpha (P,), b, X_train (P, n), y_train (P,), X_new (N, n), gamma, kernel
             (the kernel matrix between X_train and X_new is (P, N))
    Output : y_pred (N,)   predicted labels in {+1, -1}
    """
    K = kernel_matrix(X_train, X_new, gamma, kernel)
    weights = alpha * y_train                          
    z = np.dot(weights, K) + b                         
    y_pred = np.where(z >= 0, 1, -1) 
    return y_pred


# ----------------------------------------------------------------------------------------------
# TRAINING
# ----------------------------------------------------------------------------------------------

def train_svm_dual(X, y, C, gamma, kernel, tol):
    """Solves the dual SVM problem. A routine specific for Quadratic Programming
    is preferable; any routine that uses the gradient of the objective function is allowed.

    Inputs : X (P, n), y (P,) training data;  C, gamma, kernel;
             tol = tolerance used in R_S_sets / m_M  (you can add the parameters of the solver if you need them)
    Output : alpha_star (P,),
             info of the solver 
             t_opt = seconds spent in the optimization (computation of Q included)
    """
    P = X.shape[0]
    solvers.options['show_progress'] = False     # no prints of the progress of the solver
    # Tolerances of the interior point method: the defaults (abstol 1e-7, reltol 1e-6, feastol 1e-7)
    # stop with m(alpha) - M(alpha) of order 1e-3; with 1e-10 the KKT conditions are satisfied much better.
    solvers.options['abstol'] = 1e-10
    solvers.options['reltol'] = 1e-10
    solvers.options['feastol'] = 1e-10
    t_start = time.time()
    Q = build_Q(X, y, gamma, kernel)
    g = -np.ones(P)
    I = np.zeros((P, P))
    idx = np.arange(P)
    I[idx, idx] = 1.0
    G = np.concatenate((-I, I))
    h = np.concatenate((np.zeros(P), C * np.ones(P)))
    A = np.reshape(y, (1, P))
    solver_output = solvers.qp(matrix(Q), matrix(g), matrix(G), matrix(h), matrix(A), matrix(0.0))
    alpha_star = np.array(solver_output['x']).flatten()
    t_opt = time.time() - t_start
    grad = dual_gradient(alpha_star, Q)
    m, M = m_M(alpha_star, grad, y, C, tol)
    info = {
        'status': solver_output['status'],
        'nit': solver_output['iterations'],
        'fun': dual_objective(alpha_star, Q),
        'kkt_violation': m - M,
    }
    return alpha_star, info, t_opt


# ----------------------------------------------------------------------------------------------
# HYPER-PARAMETERS SELECTION: K-FOLD CROSS-VALIDATION
# ----------------------------------------------------------------------------------------------
def kfold_cv(X_train, y_train, C, gamma, kernel, tol, K=5, split_seed=0):
    """K-fold cross-validation of ONE choice of the hyper-parameters (C, gamma).
    X_train is NOT scaled: in each fold, scale_data must be fitted on the K-1 training folds only. 
    Inputs : X_train (P, n), y_train (P,), C, gamma, kernel, tol, K, split_seed (seed of the KFold split)
    Output :  mean_train_acc, mean_val_acc ( accuracies averaged over the K folds)
    """
    kf = KFold(n_splits=K, shuffle=True, random_state=split_seed)
    train_accuracies = 0.0
    val_accuracies = 0.0
    for train_index, val_index in kf.split(X_train):
        X_tr, X_val = scale_data(X_train[train_index], X_train[val_index])   # scaler fitted on the K-1 training folds only
        y_tr = y_train[train_index]
        y_val = y_train[val_index]
        alpha, info, t = train_svm_dual(X_tr, y_tr, C, gamma, kernel, tol)
        b = compute_b(alpha, X_tr, y_tr, C, gamma, kernel, tol)
        y_tr_pred = decision_function(alpha, b, X_tr, y_tr, X_tr, gamma, kernel)
        y_val_pred = decision_function(alpha, b, X_tr, y_tr, X_val, gamma, kernel)
        train_accuracies += accuracy_score(y_tr, y_tr_pred)
        val_accuracies += accuracy_score(y_val, y_val_pred)
    mean_train_acc = train_accuracies / K
    mean_val_acc = val_accuracies / K
    return mean_train_acc, mean_val_acc


# ----------------------------------------------------------------------------------------------
# HYPER-PARAMETERS SELECTION: GRID SEARCH
# ----------------------------------------------------------------------------------------------
# The grid search must NOT be executed in the submitted code, but its implementation must stay visible for review.
def grid_search(X_train, y_train, grid, kernel, tol, K=5, split_seed=0):
    """Grid search of the hyper-parameters with kfold_cv.

    Inputs : X_train (P, n) NOT scaled, y_train (P,)
             grid = dictionary of lists, e.g. {"C": [...], "gamma": [...]}
             kernel, tol, K, split_seed : as in kfold_cv
    Output : (best, best_val_acc, results):
             best = dictionary with the best values {"C": ..., "gamma": ...},
             best_val_acc = the corresponding mean validation accuracy,
             results = list with (C, gamma, mean_train_acc, mean_val_acc) for every point of the grid
    """
    best = None
    best_val_acc = -1.0
    results = []
    for C in grid["C"]:
        for gamma in grid["gamma"]:
            acc_train, acc_val = kfold_cv(X_train, y_train, C, gamma, kernel, tol, K, split_seed)
            results.append((C, gamma, acc_train, acc_val))
            if acc_val > best_val_acc:      # strict ">": in case of ties the first point found is kept
                best_val_acc = acc_val
                best = {"C": C, "gamma": gamma}
    return best, best_val_acc, results

# ----------------------------------------------------------------------------------------------
# PLOT  (GIVEN)
# ----------------------------------------------------------------------------------------------
def plot_confusion_matrix(y_true, y_pred, labels, display_labels, title, path):
    """GIVEN. Saves (does not show) the confusion matrix as a png.
    labels         : values of y, in the order of the rows/columns, e.g. [1, -1]
    display_labels : names written on the axes, in the same order, e.g. ['1', '5']
    path           : name of the png file, e.g. 'cm_1_GroupName.png'"""
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=display_labels)
    fig, ax = plt.subplots()
    disp.plot(ax=ax)
    ax.set_title(title)
    fig.savefig(path, dpi=150)
    plt.close(fig)
