"""
mlfromscratch.supervised
===========================

Supervised learning algorithms: regression and classification.
"""

from mlfromscratch.supervised.regression import (
    BayesianRegression,
    ElasticNet,
    LassoRegression,
    LinearRegression,
    PolynomialRegression,
    PolynomialRidgeRegression,
    RidgeRegression,
)

from mlfromscratch.supervised.classification import (
    Adaboost,
    ClassificationTree,
    DecisionTree,
    GradientBoosting,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    KNN,
    LDA,
    LogisticRegression,
    MultiClassLDA,
    MultilayerPerceptron,
    NaiveBayes,
    Perceptron,
    RandomForest,
    RegressionTree,
    SupportVectorMachine,
    XGBoost,
    XGBoostRegressionTree,
)

__all__ = [
    # Regression
    "BayesianRegression",
    "ElasticNet",
    "LassoRegression",
    "LinearRegression",
    "PolynomialRegression",
    "PolynomialRidgeRegression",
    "RidgeRegression",
    # Classification
    "Adaboost",
    "ClassificationTree",
    "DecisionTree",
    "GradientBoosting",
    "GradientBoostingClassifier",
    "GradientBoostingRegressor",
    "KNN",
    "LDA",
    "LogisticRegression",
    "MultiClassLDA",
    "MultilayerPerceptron",
    "NaiveBayes",
    "Perceptron",
    "RandomForest",
    "RegressionTree",
    "SupportVectorMachine",
    "XGBoost",
    "XGBoostRegressionTree",
]
