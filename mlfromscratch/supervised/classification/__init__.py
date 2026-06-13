"""
mlfromscratch.supervised.classification
==========================================

Classification algorithms.
"""

from mlfromscratch.supervised.classification.logistic_regression import LogisticRegression
from mlfromscratch.supervised.classification.perceptron import Perceptron
from mlfromscratch.supervised.classification.multilayer_perceptron import MultilayerPerceptron
from mlfromscratch.supervised.classification.decision_tree import (
    ClassificationTree,
    DecisionTree,
    RegressionTree,
    XGBoostRegressionTree,
)
from mlfromscratch.supervised.classification.random_forest import RandomForest
from mlfromscratch.supervised.classification.gradient_boosting import (
    GradientBoosting,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
)
from mlfromscratch.supervised.classification.xgboost import XGBoost
from mlfromscratch.supervised.classification.adaboost import Adaboost
from mlfromscratch.supervised.classification.naive_bayes import NaiveBayes
from mlfromscratch.supervised.classification.knn import KNN
from mlfromscratch.supervised.classification.svm import SupportVectorMachine
from mlfromscratch.supervised.classification.lda import LDA, MultiClassLDA

__all__ = [
    "LogisticRegression",
    "Perceptron",
    "MultilayerPerceptron",
    "DecisionTree",
    "ClassificationTree",
    "RegressionTree",
    "XGBoostRegressionTree",
    "RandomForest",
    "GradientBoosting",
    "GradientBoostingClassifier",
    "GradientBoostingRegressor",
    "XGBoost",
    "Adaboost",
    "NaiveBayes",
    "KNN",
    "SupportVectorMachine",
    "LDA",
    "MultiClassLDA",
]
