# RF + Split comparison
import pandas as pd
import numpy as np
import joblib
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

# load dataset
df = pd.read_csv("dataset_clean_rf_fix_bersih.csv")
X = df.drop(columns=["label"])
y = df["label"]
print("Dataset shape:", df.shape)

# train test split option
splits = {
    "60_40" : 0.4,
    "70_30" : 0.3,
    "80_20" : 0.2,
    "90_10" : 0.1
}

# output folder
os.makedirs("modelsc", exist_ok=True)
os.makedirs("resultsc", exist_ok=True)
# result storage
results = []

# training loop
for name, test_size in splits.items():
    print("\n==========================")
    print("Split:", name)
    print("==========================")
    
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=42,
        stratify=y
    )
    
    # rf model
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        min_samples_split=4,
        min_samples_leaf=2,
        max_features="sqrt",
        class_weight="balanced",
        random_state=42,
        n_jobs=-1
    )
    
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    
    # metric
    acc = accuracy_score(y_test, y_pred)
    precission = precision_score(
        y_test,
        y_pred,
        average="weighted",
        zero_division=0
    )
    recall = recall_score(
        y_test,
        y_pred,
        average="weighted"
    )
    f1 = f1_score(
        y_test,
        y_pred,
        average="weighted"
    )
    cm = confusion_matrix(y_test, y_pred)
    
    # save model
    model_path = f"modelsc/random_forest_{name}.pkl"
    joblib.dump(model, model_path)
    
    # save confusion matrix csv
    cm_df = pd.DataFrame(cm)
    cm_df.to_csv(f"resultsc/confusion_matrix_{name}.csv", index=False)
    
    #confusion matrix visual
    plt.figure(figsize=(6,5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues"
    )
    plt.title(f"Confusion Matrix ({name})")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(f"resultsc/confusion_matrix_{name}.png")
    plt.close()
    
    # feature importance
    importance = model.feature_importances_
    feature_importance = pd.DataFrame({
        "feature": X.columns,
        "importance": importance
    })
    
    feature_importance = feature_importance.sort_values(
        by="importance",
        ascending=False
    )
    
    feature_importance.to_csv(
        f"resultsc/feature_importance_{name}.csv",
        index=False
    )
    
    # fi plot
    plt.figure(figsize=(20,6))
    
    sns.barplot(
        x="importance",
        y="feature",
        data=feature_importance.head(15)
    )
    
    plt.title(f"Top Feature Importance ({name})")
    plt.tight_layout()
    plt.savefig(f"resultsc/feature_importance_{name}.png")
    plt.close()
    
    # store result
    results.append({
        "split":name,
        "accuracy":acc,
        "precission":precission,
        "recall":recall,
        "f1_score":f1
    })
    
# result comparison table
results_df = pd.DataFrame(results)
results_df.to_csv("resultsc/model_comparison.csv", index=False)
print("\n==============================")
print("MODEL COMPARISON")
print("==============================")
print(results_df)

# find best model
best_model = results_df.loc[results_df["f1_score"].idxmax()]
print("\n==============================")
print("BEST MODEL")
print("==============================")

print(best_model)
print("\nBest split:", best_model["split"])
print("Best F1-score:", best_model["f1_score"])
    