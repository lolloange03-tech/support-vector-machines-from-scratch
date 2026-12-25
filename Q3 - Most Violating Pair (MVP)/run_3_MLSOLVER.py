"""
run_3_MLSOLVER.py  --  Question 3 (Most Violating Pair, q = 2, analytic solution of the subproblems)
This is the ONLY file executed during the verification: it must print ONLY the requested values,
save the confusion matrices on the training set and on the test set as cm_3_MLSOLVER_train.png and
cm_3_MLSOLVER_test.png, and must NOT show them.
"""

import numpy as np
from sklearn.model_selection import train_test_split
from functions_3_MLSOLVER import *

# ---------------- data (GIVEN) ----------------
path = "."
xLabel1, yLabel1, xLabel5, yLabel5 = data_extraction(path)

X_data = np.concatenate((xLabel1, xLabel5), axis=0)
Y_data = np.concatenate((yLabel1, yLabel5), axis=0)
Y_data = np.where(Y_data == 5, -1, Y_data)

SEED_SPLIT = 2053531
X_train_raw, X_test_raw, y_train, y_test = train_test_split(X_data, Y_data, test_size=0.2, random_state=SEED_SPLIT)

# ---------------- scaling (copy scale_data from Question 1) ----------------
X_train, X_test = scale_data(X_train_raw, X_test_raw)

# ---------------- hyper-parameters ----------------
kernel = "gaussian"
C = 10
gamma = 0.005
tol = 1e-5         # alpha_i is considered at a bound (0 or C) when it is closer than tol

# ---------------- parameters of the MVP method ----------------
eps = 1e-5         # stop when m(alpha) - M(alpha) <= eps
max_iter = 100000  # with q = 2 the iterations are many but each one is cheap

# ---------------- training ----------------
# alpha_star = solution of the dual problem found by the MVP method, info = dictionary with the results of the
# method (status, iterations, f, m - M, number of columns of Q), t_opt = time of the optimization
alpha_star, info, t_opt = mvp_method(X_train, y_train, C, gamma, kernel, tol, eps, max_iter)
b = compute_b(alpha_star, X_train, y_train, C, gamma, kernel, tol)
y_pred_train = decision_function(alpha_star, b, X_train, y_train, X_train, gamma, kernel)
y_pred_test = decision_function(alpha_star, b, X_train, y_train, X_test, gamma, kernel)
acc_train = accuracy_score(y_train, y_pred_train) * 100
acc_test = accuracy_score(y_test, y_pred_test) * 100
cm_test = confusion_matrix(y_test, y_pred_test, labels=[1, -1])

# ---------------- output ----------------
# Print 6 = the confusion matrix on the test set as NUMBERS (the png files are saved separately by the GIVEN plots below):
print("1. Kernel:", kernel)
print("2. C:", C)
print("3. gamma:", gamma)
print("4. Accuracy on the training set (%):", acc_train)
print("5. Accuracy on the test set (%):", acc_test)
print("6. Confusion matrix on the test set (rows = true 1, 5; columns = predicted 1, 5):", cm_test)
print("7. Time for the optimization (seconds):", t_opt)
print("8. Number of iterations:", info['nit'])
print("9. KKT violation m(alpha*) - M(alpha*):", info['m_minus_M'])
print("10. Final value of the dual objective f(alpha*):", info['f_star'])
print("11. Solver status:", info['status'])
print("12. Number of columns of Q computed:", info['n_columns'])

# ---------------- plots (GIVEN): confusion matrices on the training set and on the test set ----------------
plot_confusion_matrix(y_train, y_pred_train, labels=[1, -1], display_labels=["1", "5"],
                      title="Confusion matrix (training set) - Q3", path="cm_3_MLSOLVER_train.png")
plot_confusion_matrix(y_test, y_pred_test, labels=[1, -1], display_labels=["1", "5"],
                      title="Confusion matrix (test set) - Q3", path="cm_3_MLSOLVER_test.png")
