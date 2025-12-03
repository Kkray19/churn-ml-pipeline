from pathlib import Path
import joblib
import matplotlib.pyplot as plt
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix, RocCurveDisplay
from .config import MODEL_DIR, FIGURES_DIR
from .data_utils import load_raw_data, split_features_target, build_preprocessor, train_test_split_data
from .models import get_models, evaluate_model


def main():
    df = load_raw_data()
    X, y = split_features_target(df)
    X_train, X_test, y_train, y_test = train_test_split_data(X, y)
    preprocessor = build_preprocessor(X_train)
    candidates = get_models()
    best_name = None
    best_auc = -1.0
    best_pipeline = None

    for name, clf in candidates.items():
        pipe = Pipeline(
            steps=[
                ("preprocessor", preprocessor),
                ("model", clf),
            ]
        )
        pipe.fit(X_train, y_train)
        auc = evaluate_model(pipe, X_test, y_test)
        print(f"{name} ROC AUC: {auc:.4f}")
        if auc > best_auc:
            best_auc = auc
            best_name = name
            best_pipeline = pipe

    print(f"Best model: {best_name} (ROC AUC = {best_auc:.4f})")
    y_pred = best_pipeline.predict(X_test)
    print(classification_report(y_test, y_pred))

    model_path = MODEL_DIR / "best_model.joblib"
    joblib.dump(best_pipeline, model_path)
    print(f"Saved best model to {model_path}")

    cm = confusion_matrix(y_test, y_pred, labels=["No", "Yes"])
    fig_cm, ax_cm = plt.subplots()
    disp = RocCurveDisplay.from_estimator(
        best_pipeline, X_test, y_test, name=best_name, ax=None
    )

    fig_roc = disp.figure_
    fig_roc.tight_layout()
    roc_path = FIGURES_DIR / "roc_curve.png"
    fig_roc.savefig(roc_path, dpi=150)

    fig_cm.clear()
    plt.close(fig_cm)

    from sklearn.metrics import ConfusionMatrixDisplay

    disp_cm = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["No", "Yes"],
    )
    fig_cm, ax = plt.subplots()
    disp_cm.plot(ax=ax)
    fig_cm.tight_layout()
    cm_path = FIGURES_DIR / "confusion_matrix.png"
    fig_cm.savefig(cm_path, dpi=150)
    plt.close(fig_cm)

    print(f"Saved ROC curve to {roc_path}")
    print(f"Saved confusion matrix to {cm_path}")


if __name__ == "__main__":
    main()
