BST, SDN, and Intrusion Detection Project
Description

This project implements tree-based data structures and machine learning models for network traffic analysis and security.

Tasks
Task 1: Binary Search Tree

Implemented Binary Search Tree with insert, search, delete, and traversal operations

Step-by-step tree construction shown using three input lists

Run:

cd task1_bst
python run_task1.py

Task 2: SDN Traffic Classification

Decision Tree classification on SDN traffic dataset

Compared entropy (ID3-style) and gini (CART) criteria

Evaluated using accuracy and confusion matrix

Run:

cd task2_sdn_decision_tree
python sdn_decision_tree.py

Task 3: Intrusion Detection (ISCXIDS2012)

Binary classification of network flows into Normal and Attack

Used ensemble decision trees (ExtraTreesClassifier)

Tuned decision threshold to minimize false alert rate

Run:

cd task3_ids2012_intrusion
python ids_intrusion_xml.py

Task 4: Network Traffic Prediction

Regression-based prediction of hourly network traffic

Used ensemble tree regression (ExtraTreesRegressor)

Evaluated using Mean Squared Error (MSE) and R² score

Run:

cd task4_ids2012_regression
python traffic_regression_xml.py

Requirements

Python 3.10+

numpy

pandas

scikit-learn
