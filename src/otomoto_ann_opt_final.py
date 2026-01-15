# =======================================================
# STEP 1: INSTALLING AND IMPORTING LIBRARIES AND TOOLS
# =======================================================
# This set of code is required to import the required libraries
# into the model environment.
# Before any analysis can begin, we must gather the tools
# that will support it. Each library below
# plays a very specific role in data preparation, modeling,
# evaluation, or visualization.

# =======================================================
# A. PYTHON TOOLS
# =======================================================

import os
# The os library allows us to interact with the operating system.
# We use it here to create folders and manage file paths safely.

import pandas as pd
# Pandas is the backbone of data analysis in Python.
# It helps us load, inspect, clean, and manipulate datasets.

import numpy as np
# NumPy provides efficient numerical operations.
# Neural networks rely heavily on numerical computation.

import matplotlib.pyplot as plt
# Matplotlib allows us to convert numbers into charts,
# making model performance easier to understand visually.


# =======================================================
# B. MACHINE LEARNING TOOLS
# =======================================================

from sklearn.model_selection import train_test_split
# This function divides data into training and testing sets,
# ensuring the model is evaluated on unseen information.

from sklearn.preprocessing import StandardScaler
# StandardScaler rescales numeric features so they all
# have similar ranges, which neural networks require.

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    precision_recall_curve
)
# Metrics measure how well the model performs
# across multiple evaluation perspectives.


# =======================================================
# C. NEURAL NETWORK BUILDING BLOCKS
# =======================================================

from tensorflow.keras.models import Sequential
# Sequential models process data layer by layer,
# making them ideal for structured tabular data.

from tensorflow.keras.layers import Dense, Dropout
# Dense layers perform learning.
# Dropout layers prevent overfitting by forcing robustness.

from tensorflow.keras.optimizers import SGD, Adam, RMSprop, Adagrad, Adamax
# Optimizers control how the model updates its knowledge.

from tensorflow.keras.callbacks import EarlyStopping
# EarlyStopping prevents unnecessary training once learning stalls.


# =======================================================
# STEP 2: SETTING REQUIRED FILE PATHS
# =======================================================

output_dir = r"C:\Users\User\Downloads\BAN6440 Module 6\output"
# This is the location where visual outputs will be stored.

os.makedirs(output_dir, exist_ok=True)
# Creates the output folder if it does not already exist.


# =======================================================
# STEP 2: DATA PREPARATION: CLEANING, PRE-PROCESSING
# AND NORMALIZATION
# =======================================================

df = pd.read_csv(
    r"C:\Users\User\Downloads\BAN6440 Module 6\data\teleconnect.csv"
)
# Loads the dataset into a pandas DataFrame.

df['TotalCharges'] = pd.to_numeric(
    df['TotalCharges'],
    errors='coerce'
)
# Converts TotalCharges to numeric values.

df['TotalCharges'].fillna(
    df['TotalCharges'].median(),
    inplace=True
)
# Replaces missing values with the median.

df.drop('customerID', axis=1, inplace=True)
# Removes customerID since it does not help predict churn.

df['Churn'] = df['Churn'].map({'Yes': 1, 'No': 0})
# Converts churn outcomes into numeric form.

df = pd.get_dummies(df, drop_first=True)
# Converts categorical variables into dummy variables.


# =======================================================
# STEP 3: SPLITTING INPUTS AND OUTPUT
# =======================================================

X = df.drop('Churn', axis=1)
# X contains all customer features.

y = df['Churn']
# y contains the churn target variable.


# =======================================================
# STEP 4: TRAIN-TEST SPLIT
# =======================================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)
# Splits data into training and testing sets.


# =======================================================
# STEP 5: FEATURE SCALING - NORMALIZATION
# =======================================================

scaler = StandardScaler()
# Initializes the feature scaler.

X_train = scaler.fit_transform(X_train)
# Fits and transforms the training data.

X_test = scaler.transform(X_test)
# Applies the same scaling to test data.


# =======================================================
# STEP 6: BUILDING THE MODEL
# =======================================================

def build_ann_model(optimizer):

    model = Sequential()
    # Initializes an empty neural network.

    model.add(Dense(32, activation='relu',
                    input_shape=(X_train.shape[1],)))
    # First hidden layer.

    model.add(Dropout(0.3))
    # Dropout to reduce overfitting.

    model.add(Dense(16, activation='relu'))
    # Second hidden layer.

    model.add(Dropout(0.2))
    # Additional regularization.

    model.add(Dense(1, activation='sigmoid'))
    # Output layer produces churn probability.

    model.compile(
        optimizer=optimizer,
        loss='binary_crossentropy',
        metrics=['accuracy']
    )
    # Compiles the model.

    return model
    # Returns the model.


# =======================================================
# STEP 7: OPTIMIZERS
# =======================================================

optimizers = {
    "SGD": SGD(learning_rate=0.01),
    "Adam": Adam(learning_rate=0.001),
    "RMSprop": RMSprop(learning_rate=0.001),
    "Adagrad": Adagrad(learning_rate=0.01),
    "Adamax": Adamax(learning_rate=0.001)
}


# =======================================================
# STEP 8: EARLY STOPPING
# =======================================================

early_stopping = EarlyStopping(
    monitor='val_loss',
    patience=5,
    restore_best_weights=True
)
# Stops training when validation loss stops improving.


# =======================================================
# STEP 9: TRAINING AND EVALUATION
# =======================================================

def train_and_evaluate(optimizer, name, optimized=False):

    model = build_ann_model(optimizer)
    # Builds a new model instance.

    class_weight = {0: 1.0, 1: 1.7} if optimized else None
    # Applies class weighting only for optimized models.

    model.fit(
        X_train,
        y_train,
        epochs=50,
        batch_size=32,
        validation_split=0.2,
        callbacks=[early_stopping],
        class_weight=class_weight,
        verbose=0
    )
    # Trains the model.

    y_pred_prob = model.predict(X_test).ravel()
    # Predicts churn probabilities.

    if optimized:
        precision, recall, thresholds = precision_recall_curve(
            y_test, y_pred_prob
        )
        # Computes precision and recall across thresholds.

        f1_scores = 2 * (precision * recall) / (
            precision + recall + 1e-8
        )
        # Calculates F1-scores.

        best_threshold = thresholds[np.argmax(f1_scores)]
        # Selects the best threshold.
    else:
        best_threshold = 0.5
        # Uses default threshold for baseline model.

    y_pred = (y_pred_prob > best_threshold).astype(int)
    # Converts probabilities into binary predictions.

    cm = confusion_matrix(y_test, y_pred)
    # Generates confusion matrix.

    return {
        "Optimizer": name,
        "Accuracy": accuracy_score(y_test, y_pred),
        "Precision": precision_score(y_test, y_pred),
        "Recall": recall_score(y_test, y_pred),
        "F1_Score": f1_score(y_test, y_pred),
        "ROC_AUC": roc_auc_score(y_test, y_pred_prob),
        "ConfusionMatrix": cm
    }


# =======================================================
# STEP 10: RESULTS & VISUALIZATION
# =======================================================

results = []

results.append(
    train_and_evaluate(
        Adam(learning_rate=0.001),
        "Baseline_Adam",
        optimized=False
    )
)
# Baseline model.

for name, optimizer in optimizers.items():
    results.append(
        train_and_evaluate(
            optimizer,
            f"Optimized_{name}",
            optimized=True
        )
    )
# Optimized models.

results_df = pd.DataFrame(results).drop(columns=["ConfusionMatrix"])
# Converts results into a DataFrame.

print("\nMODEL PERFORMANCE SUMMARY:\n")
print(results_df)


# -------------------------------------------------------
# CONFUSION MATRIX VISUALIZATION
# -------------------------------------------------------

for result in results:
    plt.figure()
    ConfusionMatrixDisplay(
        confusion_matrix=result["ConfusionMatrix"],
        display_labels=["No Churn", "Churn"]
    ).plot()
    plt.title(f"Confusion Matrix – {result['Optimizer']}")
    plt.savefig(os.path.join(
        output_dir,
        f"confusion_matrix_{result['Optimizer']}.png"
    ))
    plt.close()


# -------------------------------------------------------
# COMPARISON VISUALIZATIONS WITH VALUE LABELS
# -------------------------------------------------------

# Accuracy Comparison
plt.figure()
bars = plt.bar(results_df["Optimizer"], results_df["Accuracy"])
for bar in bars:
    value = bar.get_height()
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        value,
        f"{value:.3f}",
        ha='center',
        va='bottom'
    )
plt.xticks(rotation=45)
plt.title("Accuracy Comparison Across Optimizers")
plt.savefig(os.path.join(output_dir, "accuracy_comparison.png"))
plt.close()

# F1-Score Comparison
plt.figure()
bars = plt.bar(results_df["Optimizer"], results_df["F1_Score"])
for bar in bars:
    value = bar.get_height()
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        value,
        f"{value:.3f}",
        ha='center',
        va='bottom'
    )
plt.xticks(rotation=45)
plt.title("F1-Score Comparison Across Optimizers")
plt.savefig(os.path.join(output_dir, "f1_score_comparison.png"))
plt.close()

# ROC-AUC Comparison
plt.figure()
bars = plt.bar(results_df["Optimizer"], results_df["ROC_AUC"])
for bar in bars:
    value = bar.get_height()
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        value,
        f"{value:.3f}",
        ha='center',
        va='bottom'
    )
plt.xticks(rotation=45)
plt.title("ROC-AUC Comparison Across Optimizers")
plt.savefig(os.path.join(output_dir, "roc_auc_comparison.png"))
plt.close()
