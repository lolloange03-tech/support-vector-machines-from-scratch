"""
functions_2_MLSOLVER.py  --  Question 2: decomposition method for the dual SVM problem (working set of even size q >= 4)

Use the same kernel and the same hyper-parameters (C, gamma) of Question 1.

Functions marked GIVEN are already written: do not modify them.
The functions scale_data, kernels, build_Q, dual_objective, dual_gradient, R_S_sets, m_M and
decision_function are copied unchanged from Question 1 (functions_1_MLSOLVER.py). compute_b is the one of
Question 1, with a small change in the branch "no free support vector": it uses only the columns of the
support vectors instead of building the whole Q.
Do NOT change names, arguments and output shapes.

CONVENTIONS: same as Question 1.
  At each iteration only the variables in the working set W are updated
"""

import os
import time
import numpy as np
from cvxopt import matrix, solvers               # QP solver used for the subproblems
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


def Q_columns(X, y, idx, gamma, kernel):
    """Columns of Q with indices idx, computed ONLY for those indices:
    Inputs : X (P, n), y (P,), idx (1-D array of indices), gamma, kernel
    Output : array (P, len(idx)),  column j = Q[:, idx[j]]
    The kernel is evaluated only between X and the patterns X[idx].
    """
    P = X.shape[0]
    n_idx = len(idx)
    K = kernel_matrix(X, X[idx], gamma, kernel)  # (P, |idx|)
    y_i = np.reshape(y, (P, 1))  # (P, 1)
    y_j = np.reshape(y[idx], (1, n_idx))  # (1, |idx|)
    Q_cols = np.dot(y_i, y_j) * K  # (P, |idx|): Q_ij = y_i y_j k(x_i, x_j)
    return Q_cols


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
    perfect = (alpha > tol) & (alpha < C - tol)
    F = np.where(perfect)[0]
    if F.shape[0] > 0:
        K_F = kernel_matrix(X, X[F], gamma, kernel)  # (P, |F|)
        s = np.dot((alpha * y), K_F)  # (|F|,)
        b_values = y[F] - s  # (|F|,)
        b = np.sum(b_values) / F.shape[0]  # average over the free support vectors
    else:
        SV = np.where(alpha > tol)[0]
        K_SV = kernel_matrix(X, X[SV], gamma, kernel)
        s_all = np.dot(K_SV, alpha[SV] * y[SV])
        grad = y * s_all - np.ones(X.shape[0])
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
# DECOMPOSITION METHOD
# ----------------------------------------------------------------------------------------------
def select_working_set(alpha, grad, y, C, q, tol):
    """Selection rule of the working set (SVMLight procedure).
    Inputs : alpha (P,), grad (P,) = grad f(alpha), y (P,), C, q (even, >= 4), tol (as in R_S_sets)
    Output : W  1-D array of DISTINCT indices (at most q)
    q/2 indices are taken from R(alpha) with the largest values of -y_i grad_i,
    q/2 indices are taken from S(alpha) with the smallest values of -y_i grad_i.
    """
    R, S = R_S_sets(alpha, y, C, tol)
    v = -y * grad  # -y_i * grad_i
    half = q // 2
    order_R = np.argsort(v[R])  # increasing order
    I = R[order_R[::-1][:half]]  # the q/2 largest values in R
    order_S = np.argsort(v[S])  # increasing order
    J = S[order_S[:half]]  # the q/2 smallest values in S
    W = np.union1d(I, J)  # union (sorted, without duplicates): an index can be both in R and in S
    return W


def solve_subproblem(Q_WW, p_W, y_W, rhs, C):
    """Solves the subproblem in the variables of the working set with the QP solver of cvxopt:
        min 1/2 a^T Q_WW a + p_W^T a    s.t.  y_W^T a = rhs,  0 <= a <= C
    Inputs : Q_WW (|W|, |W|), p_W (|W|,), y_W (|W|,),
            rhs = right-hand side of the equality constraint of the subproblem (float), C
    Output : a_star (|W|,),
             info = dictionary with the keys 'status', 'nit' (iterations of the inner solver)
    """
    nW = Q_WW.shape[0]
    solvers.options['show_progress'] = False     # no prints of the progress of the solver
    solvers.options['abstol'] = 1e-10            # same tolerances used in Question 1
    solvers.options['reltol'] = 1e-10
    solvers.options['feastol'] = 1e-10
    # cvxopt form:  min 1/2 x^T P x + q^T x   s.t.  G x <= h,  A x = b
    # here:         P = Q_WW,  q = p_W,  A = y_W^T,  b = rhs,  G and h for the bounds 0 <= a <= C
    I = np.zeros((nW, nW))  # identity matrix (|W|, |W|)
    idx = np.arange(nW)
    I[idx, idx] = 1.0
    G = np.concatenate((-I, I))                 # -a <= 0  and  a <= C
    h = np.concatenate((np.zeros(nW), C * np.ones(nW)))
    A = np.reshape(y_W, (1, nW))
    solver_output = solvers.qp(matrix(Q_WW), matrix(p_W), matrix(G), matrix(h), matrix(A), matrix(float(rhs)))
    a_star = np.array(solver_output['x']).flatten()
    info = {
        'status': solver_output['status'],
        'nit': solver_output['iterations'],
    }
    return a_star, info


def decomposition_method(X, y, C, gamma, kernel, q, tol, eps, max_iter):
    """Decomposition method for the dual SVM problem.
       The stopping criterion of the OUTER loop is m(alpha) - M(alpha) <= eps.
       Columns of Q: the q columns of the working set are computed at every iteration
       (they are NOT stored), so the whole Q is never built.

    Inputs : X (P, n), y (P,),  C, gamma, kernel;  q (even, >= 4);
             tol (as in R_S_sets);  eps (tolerance of the stopping criterion);  max_iter (maximum number of outer iterations)
    Output : alpha_star (P,),
             info  = dictionary with the keys
                     'status'     'optimal' if the stopping criterion is satisfied, otherwise the reason of the stop
                     'n_outer'    number of outer iterations
                     'n_inner'    total number of iterations of the inner solver
                     'f0'         value of f in alpha^0
                     'f_star'     value of f in alpha_star
                     'm_minus_M'  m(alpha_star) - M(alpha_star)
             t_opt = seconds spent in the optimization (computation of the columns of Q included)
    """
    P = X.shape[0]
    t_start = time.time()
    alpha = np.zeros(P)  # feasible starting point: y^T alpha = 0
    grad = -np.ones(P)  # grad f(0) = Q 0 - e = -e
    f0 = 0.0  # f(0) = 0
    n_outer = 0
    n_inner = 0
    status = 'maximum number of iterations reached'
    m, M = m_M(alpha, grad, y, C, tol)
    while n_outer < max_iter:
        # 1) stopping criterion
        if m - M <= eps:  # optimality conditions satisfied (within eps)
            status = 'optimal'
            break
        # 2) working set
        W = select_working_set(alpha, grad, y, C, q, tol)
        # 3) columns of Q of the working set
        Q_W = Q_columns(X, y, W, gamma, kernel)  # (P, |W|): only the columns of the working set
        Q_WW = Q_W[W, :]  # (|W|, |W|)
        # 4) subproblem in the variables of W (the other variables are fixed)
        alpha_W = alpha[W]
        # linear term: grad_W = Q_WW alpha_W + Q_WN alpha_N - e_W  =>  Q_WN alpha_N - e_W = grad_W - Q_WW alpha_W
        p_W = grad[W] - np.dot(Q_WW, alpha_W)
        # equality constraint: y_W^T a = - y_N^T alpha_N = y_W^T alpha_W  (because y^T alpha = 0)
        rhs = np.dot(y[W], alpha_W)
        alpha_W_new, sub_info = solve_subproblem(Q_WW, p_W, y[W], rhs, C)
        n_inner += sub_info['nit']
        # 5) update of the gradient and of alpha, then the new m(alpha), M(alpha)
        grad = grad + np.dot(Q_W, alpha_W_new - alpha_W)  # only the columns of W are needed
        alpha[W] = alpha_W_new
        n_outer += 1
        m, M = m_M(alpha, grad, y, C, tol)
    # the loop can end because of max_iter exactly when the last update satisfied the stopping criterion
    if status != 'optimal' and m - M <= eps:
        status = 'optimal'
    t_opt = time.time() - t_start
    # f(alpha) = 1/2 alpha^T Q alpha - e^T alpha  with  Q alpha = grad + e  (no need of the whole Q)
    f_star = 1/2 * np.dot(alpha, grad + np.ones(P)) - np.sum(alpha)
    info = {
        'status': status,
        'n_outer': n_outer,
        'n_inner': n_inner,
        'f0': f0,
        'f_star': f_star,
        'm_minus_M': m - M,
    }
    return alpha, info, t_opt


# ----------------------------------------------------------------------------------------------
# PLOT  (GIVEN)
# ----------------------------------------------------------------------------------------------
def plot_confusion_matrix(y_true, y_pred, labels, display_labels, title, path):
    """GIVEN. Saves (does not show) the confusion matrix as a png.
    labels         : values of y, in the order of the rows/columns, e.g. [1, -1]
    display_labels : names written on the axes, in the same order, e.g. ['1', '5']
    path           : name of the png file, e.g. 'cm_2_GroupName.png'"""
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=display_labels)
    fig, ax = plt.subplots()
    disp.plot(ax=ax)
    ax.set_title(title)
    fig.savefig(path, dpi=150)
    plt.close(fig)
