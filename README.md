# Support Vector Machines — Optimization Methods

This repository contains implementations of **Support Vector Machines (SVMs)** developed as part of the *Optimization Methods for Machine Learning* course.

The project focuses on nonlinear binary classification and on the optimization algorithms used to solve the SVM dual problem. The implementations explore different approaches to quadratic programming and decomposition methods.

## Project Overview

The project is organized into three main parts, each addressing a different optimization strategy.

### Q1 — Full Dual Quadratic Programming

Implementation of the SVM dual optimization problem using a full quadratic programming approach.

Main topics:
- SVM dual formulation
- Nonlinear classification through kernel functions
- Gaussian (RBF) and polynomial kernels
- Hyperparameter selection through K-fold cross-validation
- Grid search over regularization and kernel parameters

### Q2 — Decomposition Method

Implementation of a decomposition algorithm for solving the SVM dual problem using a working set of variables.

Main topics:
- Working set selection
- Reduced quadratic programming subproblems
- Feasibility constraints
- Optimality conditions and stopping criteria
- Iterative optimization of the dual variables

### Q3 — Most Violating Pair (MVP)

Implementation of the Most Violating Pair strategy, based on selecting two variables that provide the greatest violation of the optimality conditions.

Main topics:
- KKT conditions
- Sequential Minimal Optimization (SMO)
- Working set selection with two variables
- Analytical solution of the reduced subproblem
- Convergence-related optimality criteria

## Dataset and Experimental Setup

The experiments use the **MNIST handwritten digit dataset**, formulated as a binary classification problem to distinguish between digits **1 and 5**.

The experimental procedure includes:
- Data preprocessing and feature scaling
- Training and test set separation
- Model training using the selected optimization strategy
- Hyperparameter tuning where required
- Evaluation and comparison of the resulting models

## Implementation

The project focuses on the optimization mechanisms underlying SVM training rather than relying on high-level SVM implementations.

High-level SVM libraries such as `scikit-learn.svm` and LIBSVM are not used to implement the SVM optimization algorithms.

## Repository Structure

The repository is organized into three folders corresponding to the project assignments:

```text
support-vector-machines-from-scratch/
│
├── Q1 - Full Dual QP/
│
├── Q2 - Decomposition Method/
│
├── Q3 - Most Violating Pair (MVP)/
│
├── README.md
└── .gitignore
```

Each folder contains the implementation and the related files for the corresponding question.

## Key Concepts

- Support Vector Machines
- Convex Quadratic Programming
- Wolfe Duality
- Kernel Methods
- Gaussian and Polynomial Kernels
- Karush–Kuhn–Tucker (KKT) Conditions
- Decomposition Algorithms
- Sequential Minimal Optimization (SMO)
- Most Violating Pair (MVP)
- Hyperparameter Optimization
- Cross-Validation

## Academic Context

Developed as a university project for the **Optimization Methods for Machine Learning** course.

The project explores the relationship between machine learning models and mathematical optimization, with particular emphasis on the formulation, implementation, and solution of constrained quadratic optimization problems.