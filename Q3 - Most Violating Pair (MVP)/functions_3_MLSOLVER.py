"""
functions_3_MLSOLVER.py  --  Question 3: Most Violating Pair (MVP) decomposition method, q = 2, analytic solution

Use the same kernel and the same hyper-parameters (C, gamma) of Question 1 and Question 2.

Functions marked GIVEN are already written: do not modify them.
The functions scale_data, kernels, Q_columns, R_S_sets, m_M and decision_function are copied unchanged
from Question 2 (functions_2_MLSOLVER.py). compute_b uses the free support vectors as in Question 1/2; in the
branch "no free support vector" it builds the sets L (alpha_i = 0) and U (alpha_i = C) and takes the midpoint of
the interval [b_low, b_up] given by the KKT conditions.
Do NOT change names, arguments and output shapes.

CONVENTIONS: same as Question 1.
  At each iteration only the two variables of the most violating pair are updated.
  The subproblem with q = 2 is solved ANALYTICALLY, so cvxopt is not needed in this question.
"""

import os
import time
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import accuracy_score, confusion_matrix, ConfusionMatrixDisplay
import matplotlib
matplotlib.use("Agg")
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
    Inputs : X (P1, n),  Z (P2, n),  gamma 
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
    norm_X = np.reshape(np.sum(X**2, axis=1), (P1, 1))
    norm_Z = np.reshape(np.sum(Z**2, axis=1), (1, P2))
    XZ = np.dot(X, Z.T)
    D = norm_X + norm_Z - 2 * XZ
    K = np.exp(-gamma * D)
    return K


def kernel_matrix(X, Z, gamma, kernel):
    """GIVEN. Calls the kernel chosen with the string kernel ('poly' or 'gaussian').  Output: K (P1, P2)."""
    if kernel == 'poly':
        return polynomial_kernel(X, Z, gamma)
    if kernel == 'gaussian':
        return gaussian_kernel(X, Z, gamma)
    raise ValueError("kernel must be 'poly' or 'gaussian'")


def Q_columns(X, y, idx, gamma, kernel):
    """Columns of Q with indices idx, computed ONLY for those indices:
    Inputs : X (P, n), y (P,), idx (1-D array of indices), gamma, kernel
    Output : array (P, len(idx)),  column j = Q[:, idx[j]]
    The kernel is evaluated only between X and the patterns X[idx].
    """
    P = X.shape[0]
    n_idx = len(idx)
    K = kernel_matrix(X, X[idx], gamma, kernel)
    y_i = np.reshape(y, (P, 1))
    y_j = np.reshape(y[idx], (1, n_idx))
    Q_cols = np.dot(y_i, y_j) * K
    return Q_cols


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
    v = -y * grad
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
    For a free support vector i (tol < alpha_i < C - tol):  y_i (sum_j alpha_j y_j k(x_j, x_i) + b) = 1,
    hence  b = y_i - sum_j alpha_j y_j k(x_j, x_i).  We average b over all the free support vectors.
    If there is no free support vector, the KKT conditions on L (alpha_i = 0) and U (alpha_i = C)
    only give an interval [b_low, b_up] for b, and b is taken as its midpoint.
    Inputs : alpha (P,), X (P, n) training data, y (P,), C, gamma, kernel, tol
    Output : b (float)
    """
    # F = free support vectors (strictly between the two bounds, up to tol)
    perfect = (alpha > tol) & (alpha < C - tol)
    F = np.where(perfect)[0]
    if F.shape[0] > 0:
        # for every free SV the KKT condition is an equality, so it gives b exactly
        K_F = kernel_matrix(X, X[F], gamma, kernel)      # (P, |F|): kernel between all patterns and the free SVs
        s = np.dot((alpha * y), K_F)                     # s_i = sum_j alpha_j y_j k(x_j, x_i)  for i in F
        b_values = y[F] - s                              # one value of b for each free SV
        b = np.sum(b_values) / F.shape[0]                # average: more robust to round-off errors
    else:
        # no free SV: the KKT conditions are only inequalities -> an interval for b
        L = np.where(alpha <= tol)[0]                    # alpha_i = 0  (lower bound)
        U = np.where(alpha >= C - tol)[0]                # alpha_i = C  (upper bound)
        SV = np.where(alpha > tol)[0]                    # only the SVs contribute to s (alpha_j = 0 gives 0)
        K_SV = kernel_matrix(X[SV], X, gamma, kernel)    # (|SV|, P)
        s = np.dot((alpha[SV] * y[SV]), K_SV)            # s_i for all the P patterns
        b_i = y - s                                      # value of b if pattern i were free (all P patterns)

        # indices that give  b >= b_i  and indices that give  b <= b_i
        #   i in L:  y_i (s_i + b) >= 1   ->  b >= b_i if y_i = +1,   b <= b_i if y_i = -1
        #   i in U:  y_i (s_i + b) <= 1   ->  b <= b_i if y_i = +1,   b >= b_i if y_i = -1
        low = np.union1d(L[y[L] == 1], U[y[U] == -1])
        up = np.union1d(L[y[L] == -1], U[y[U] == 1])

        # b_low = max of the lower limits, b_up = min of the upper limits, b = midpoint
        if low.shape[0] == 0:
            b = np.min(b_i[up])                          # no lower limit: take the upper one
        elif up.shape[0] == 0:
            b = np.max(b_i[low])                         # no upper limit: take the lower one
        else:
            b = 0.5 * (np.max(b_i[low]) + np.min(b_i[up]))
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
# MOST VIOLATING PAIR (MVP) DECOMPOSITION METHOD
# ----------------------------------------------------------------------------------------------
def select_mvp(alpha, grad, y, C, tol):
    """Most violating pair
    Inputs : alpha (P,), grad (P,) = grad f(alpha), y (P,), C, tol (as in R_S_sets)
    Output : i, j   (two integers)
    i = index in R(alpha) with the largest  -y_i grad_i   (this value is m(alpha))
    j = index in S(alpha) with the smallest -y_j grad_j   (this value is M(alpha))
    """
    P = alpha.shape[0]
    R, S = R_S_sets(alpha, y, C, tol)
    v = -y * grad                                    # v_h = -y_h grad_h  for all the P patterns

    # boolean masks of length P: True if the index belongs to R (or to S)
    in_R = np.zeros(P, dtype=bool)
    in_R[R] = True
    in_S = np.zeros(P, dtype=bool)
    in_S[S] = True

    # outside R we put -inf (it can never be the max), outside S we put +inf (it can never be the min):
    # in this way argmax / argmin directly return the index in the ORIGINAL numbering 0..P-1
    v_R = np.where(in_R, v, float("-inf"))
    v_S = np.where(in_S, v, float("inf"))
    i = np.argmax(v_R)                               # v_i = m(alpha)
    j = np.argmin(v_S)                               # v_j = M(alpha)
    return int(i), int(j)


def max_feasible_step(alpha_W, d, C):
    """Largest step t_max >= 0 such that 0 <= alpha_W + t d <= C .
    Inputs : alpha_W (2,) current values of alpha_i, alpha_j;  d (2,) = (y_i, -y_j);  C
    Output : t_max (float)
    Each component of d is +1 or -1:
      d_k = +1 -> alpha_k increases and hits C after  C - alpha_k
      d_k = -1 -> alpha_k decreases and hits 0 after  alpha_k
    t_max is the smaller of the two.
    """
    t_max = float("inf")
    for k in range(2):
        if d[k] > 0:
            t_k = (C - alpha_W[k]) / d[k]            # alpha_k increases: distance from C
        else:
            t_k = alpha_W[k] / (-d[k])               # alpha_k decreases: distance from 0
        t_max = min(t_max, t_k)                      # the first bound reached stops the step
    return t_max


def analytic_solution(alpha_W, grad_W, Q_WW, d, C):
    """Analytic solution of the subproblem with q = 2 (exact line search along d):
        t* = - grad_W^T d / (d^T Q_WW d)   if d^T Q_WW d > 0,   t* = +inf otherwise
        t  = min(t*, t_max)    with t_max = max_feasible_step(alpha_W, d, C)
    Inputs : alpha_W (2,), grad_W (2,) components i, j of grad f(alpha), Q_WW (2, 2), d (2,) = (y_i, -y_j), C
    Output : alpha_W_new (2,) = alpha_W + t d
    """
    # along d:  phi(t) = f(alpha + t d) = f(alpha) + t der0 + 1/2 t^2 dQd   (a parabola in t)
    # d = (y_i, -y_j) keeps y^T alpha = 0, so we only have to respect the box [0, C]
    t_max = max_feasible_step(alpha_W, d, C)         # how far we can move staying in [0, C]
    der0 = np.dot(grad_W, d)                         # phi'(0) = grad_W^T d  (< 0 for the MVP: descent direction)
    dQd = np.dot(d, np.dot(Q_WW, d))                 # phi'' = d^T Q_WW d  (>= 0, Q is positive semidefinite)
    if dQd <= 0:
        # case 1: phi is a decreasing line -> go until the bound
        t = t_max
    else:
        t_star = -der0 / dQd                         # minimum of the parabola (phi'(t_star) = 0)
        if t_star >= t_max:
            # case 2: the minimum is outside the box -> stop on the bound
            t = t_max
        else:
            # case 3: the minimum is inside the box -> exact minimizer
            t = t_star
    alpha_W_new = alpha_W + t * d
    return alpha_W_new


def mvp_method(X, y, C, gamma, kernel, tol, eps, max_iter):
    """MVP decomposition method (SMO with the most violating pair).

    The stopping criterion of the OUTER loop is m(alpha) - M(alpha) <= eps.
    Columns of Q: the columns already computed are STORED in the dictionary `columns`
    (index -> column), so each column is computed only once and the whole Q is never built.
    f(alpha) is updated at every iteration with the exact change along the step (f is quadratic),
    so f(alpha_star) is obtained without building Q.

    Inputs : X (P, n), y (P,),  C, gamma, kernel;
             tol (as in R_S_sets);  eps (tolerance of the stopping criterion);  max_iter (maximum number of iterations)
    Output : alpha_star (P,),
             info  = dictionary with the keys
                     'status'     'optimal' if the stopping criterion is satisfied, otherwise the reason of the stop
                     'nit'        number of iterations
                     'f0'         value of f in alpha^0
                     'f_star'     value of f in alpha_star  (computed without building the whole Q)
                     'm_minus_M'  m(alpha_star) - M(alpha_star)
                     'n_columns'  number of DISTINCT columns of Q computed during the optimization
             t_opt = seconds spent in the optimization (computation of the columns of Q included)
    """
    P = X.shape[0]
    t_start = time.time()
    alpha = np.zeros(P)
    grad = -np.ones(P)                       # grad f(0) = Q*0 - e
    f0 = 0.0
    f = f0                                   # current value of f(alpha), updated at every iteration
    columns = {}                             # columns of Q already computed: index -> column
    nit = 0
    status = 'maximum number of iterations reached'
    m, M = m_M(alpha, grad, y, C, tol)
    while nit < max_iter:
        if m - M <= eps:
            status = 'optimal'
            break
        i, j = select_mvp(alpha, grad, y, C, tol)
        W = np.array([i, j])
        for h in (i, j):                     # compute only the columns not computed yet
            if h not in columns:
                col = Q_columns(X, y, np.array([h]), gamma, kernel)   # (P, 1)
                columns[h] = col[:, 0]
        Q_cols = np.column_stack((columns[i], columns[j]))   # (P, 2): columns i and j of Q
        Q_WW = Q_cols[W, :]                  # rows i and j of Q_cols -> (2, 2) submatrix of Q
        d = np.array([y[i], -y[j]])
        alpha_W = alpha[W]
        grad_W = grad[W]
        alpha_W_new = analytic_solution(alpha_W, grad_W, Q_WW, d, C)
        delta = alpha_W_new - alpha_W        # how much alpha_i and alpha_j have moved

        # f is quadratic: the exact change is  grad_W^T delta + 1/2 delta^T Q_WW delta
        # (grad_W is the gradient BEFORE the update)
        f = f + np.dot(grad_W, delta)                       # linear part
        f = f + 0.5 * np.dot(delta, np.dot(Q_WW, delta))    # quadratic part
        # only the two columns of W are needed to update the gradient
        grad = grad + np.dot(Q_cols, delta)
        alpha[W] = alpha_W_new
        nit += 1
        m, M = m_M(alpha, grad, y, C, tol)
    if status != 'optimal' and m - M <= eps:
        status = 'optimal'
    t_opt = time.time() - t_start
    f_star = float(f)
    info = {
        'status': status,
        'nit': nit,
        'f0': f0,
        'f_star': f_star,
        'm_minus_M': m - M,
        'n_columns': len(columns),
    }
    return alpha, info, t_opt


# ----------------------------------------------------------------------------------------------
# PLOT  (GIVEN)
# ----------------------------------------------------------------------------------------------
def plot_confusion_matrix(y_true, y_pred, labels, display_labels, title, path):
    """GIVEN. Saves (does not show) the confusion matrix as a png.
    labels         : values of y, in the order of the rows/columns, e.g. [1, -1]
    display_labels : names written on the axes, in the same order, e.g. ['1', '5']
    path           : name of the png file, e.g. 'cm_3_GroupName.png'"""
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=display_labels)
    fig, ax = plt.subplots()
    disp.plot(ax=ax)
    ax.set_title(title)
    fig.savefig(path, dpi=150)
    plt.close(fig)
