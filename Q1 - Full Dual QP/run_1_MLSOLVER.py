"""
run_1_MLSOLVER.py  --  Question 1 (full dual SVM problem, solved with cvxopt)
This is the ONLY file executed during the verification: it must print ONLY the Q1 requested values,
save the confusion matrices on the training set and on the test set as cm_1_MLSOLVER_train.png and
cm_1_MLSOLVER_test.png, and must NOT show them.
"""

import numpy as np
from sklearn.model_selection import train_test_split
from functions_1_MLSOLVER import *

# ---------------- data (GIVEN) ----------------
path = "."   # folder with train-images.idx3-ubyte and train-labels.idx1-ubyte
xLabel1, yLabel1, xLabel5, yLabel5 = data_extraction(path)

# Binary classification (digits 1 and 5): the labels of the two classes are converted into +1 and -1
X_data = np.concatenate((xLabel1, xLabel5), axis=0)
Y_data = np.concatenate((yLabel1, yLabel5), axis=0)
Y_data = np.where(Y_data == 5, -1, Y_data)     # convert the label 5 in -1 (the label 1 stays +1)

SEED_SPLIT = 2053531          # matricola number of a group member (seed of the random split)
X_train_raw, X_test_raw, y_train, y_test = train_test_split(X_data, Y_data, test_size=0.2, random_state=SEED_SPLIT)

# ---------------- scaling (write scale_data in the functions file) ----------------
X_train, X_test = scale_data(X_train_raw, X_test_raw)

# ---------------- hyper-parameters ----------------
# Values found with grid_search + 5-fold cross-validation on the training set (test set never used).
# Best mean validation accuracy 0.990625, reached also by (10, 0.01), (100, 0.005), (100, 0.01):
# among the ties we keep the first one found, i.e. the smallest C and gamma (simplest model).
kernel = "gaussian"              # 'poly' or 'gaussian'
C = 10
gamma = 0.005
tol = 1e-5              # tolerance used to decide if alpha_i is at a bound (R, S, free support vectors)

# ---------------- grid search (DEVELOPMENT ONLY) ----------------
# The grid search must NOT be executed in the submitted code: keep these lines commented.
# The grid search works on the NOT scaled training set (the scaling is done inside each fold).
# grid = {"C": [0.1, 1, 10, 100], "gamma": [0.001, 0.005, 0.01, 0.05]}
# print(grid_search(X_train_raw, y_train, grid, kernel, tol))

# ---------------- training ----------------
# alpha_star = optimal solution of the dual problem, info = output of the solver, t_opt = optimization time;
# then the bias b from the KKT conditions and the predictions on the training and test sets.
alpha_star, info, t_opt = train_svm_dual(X_train, y_train, C, gamma, kernel, tol)
b = compute_b(alpha_star, X_train, y_train, C, gamma, kernel, tol)
y_pred_train = decision_function(alpha_star, b, X_train, y_train, X_train, gamma, kernel)
y_pred_test = decision_function(alpha_star, b, X_train, y_train, X_test, gamma, kernel)
acc_train = accuracy_score(y_train, y_pred_train) * 100
acc_test = accuracy_score(y_test, y_pred_test) * 100
cm_test = confusion_matrix(y_test, y_pred_test, labels=[1, -1])


# ---------------- output ----------------
# A value that your method cannot provide must be printed as the text Not Available.
# Print 6 = the confusion matrix on the test set as NUMBERS 
# rows = true class, columns = predicted class, both in the order digit 1 (+1), digit 5 (-1).
print("1. Kernel:", kernel)
print("2. C:", C)
print("3. gamma:", gamma)
print("4. Accuracy on the training set (%):", acc_train)
print("5. Accuracy on the test set (%):", acc_test)
print("6. Confusion matrix on the test set (rows = true 1, 5; columns = predicted 1, 5):", cm_test)
print("7. Time for the optimization (seconds):", t_opt)
print("8. Number of iterations:", info['nit'])
print("9. KKT violation m(alpha*) - M(alpha*):", info['kkt_violation'])
print("10. Final value of the dual objective f(alpha*):", info['fun'])
print("11. Solver status:", info['status'])

# ---------------- plots (GIVEN): confusion matrices on the training set and on the test set ----------------
plot_confusion_matrix(y_train, y_pred_train, labels=[1, -1], display_labels=["1", "5"],
                      title="Confusion matrix (training set) - Q1", path="cm_1_MLSOLVER_train.png")
plot_confusion_matrix(y_test, y_pred_test, labels=[1, -1], display_labels=["1", "5"],
                      title="Confusion matrix (test set) - Q1", path="cm_1_MLSOLVER_test.png")
