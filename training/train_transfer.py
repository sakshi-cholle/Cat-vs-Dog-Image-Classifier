import os
import glob
import time
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np
import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, roc_auc_score

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(BASE_DIR)
ONNX_PATH = os.path.join(PROJECT_DIR, "backend", "mobilenetv2-12.onnx")
MODEL_OUT = os.path.join(PROJECT_DIR, "backend", "classifier.joblib")
FEATURE_CACHE = os.path.join(BASE_DIR, "features_mobilenetv2.npz")

TRAIN_DIR = os.path.join(BASE_DIR, "train")
TEST_DIR = os.path.join(BASE_DIR, "test")

FEATURE_LAYER = "onnx_node!GlobalAveragePool_97"
INPUT_SIZE = (224, 224)
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)
VALID_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
CLASSES = ["Cat", "Dog"]  # 0 = cats, 1 = dogs


def collect_images(split_dir):
    paths, labels = [], []
    for label, folder in enumerate(["cats", "dogs"]):
        d = os.path.join(split_dir, folder)
        for p in sorted(glob.glob(os.path.join(d, "*"))):
            if p.lower().endswith(VALID_EXTS):
                paths.append(p)
                labels.append(label)
    return paths, np.array(labels, dtype=np.int32)


def _extract_chunk(args):
    chunk_paths, chunk_labels, onnx_path = args
    cv2.setNumThreads(1)
    net = cv2.dnn.readNetFromONNX(onnx_path)
    feats = []
    valid_labels = []
    skipped = 0
    for p, y in zip(chunk_paths, chunk_labels):
        im = cv2.imread(p)
        if im is None or im.size == 0:
            skipped += 1
            continue
        im = cv2.resize(im, INPUT_SIZE)
        blob = cv2.dnn.blobFromImage(
            im, 1.0 / 255.0, INPUT_SIZE, (0, 0, 0), swapRB=True, crop=False
        )
        blob = (blob - MEAN) / STD
        net.setInput(blob)
        out = net.forward(FEATURE_LAYER)
        feats.append(out.reshape(-1).astype(np.float32))
        valid_labels.append(y)
    if not feats:
        return np.empty((0, 1280), dtype=np.float32), np.empty((0,), dtype=np.int32), skipped
    return np.vstack(feats), np.array(valid_labels, dtype=np.int32), skipped


def extract_features(paths, labels, name, n_workers=8):
    t0 = time.time()
    n = len(paths)
    chunk_size = max(1, (n + n_workers - 1) // n_workers)
    chunks = [
        (paths[i : i + chunk_size], labels[i : i + chunk_size], ONNX_PATH)
        for i in range(0, n, chunk_size)
    ]
    print(f"Extracting {name} features for {n} images using {len(chunks)} workers...", flush=True)
    with ThreadPoolExecutor(max_workers=len(chunks)) as ex:
        results = list(ex.map(_extract_chunk, chunks))
    X = np.vstack([r[0] for r in results])
    y = np.concatenate([r[1] for r in results])
    skipped = sum(r[2] for r in results)
    dt = time.time() - t0
    print(f"Done {name}: {X.shape}, skipped={skipped}, time={dt:.1f}s ({len(y)/dt:.1f} img/s)", flush=True)
    return X, y


def main():
    if not os.path.exists(ONNX_PATH):
        raise FileNotFoundError(f"Missing backbone ONNX file: {ONNX_PATH}")

    if os.path.exists(FEATURE_CACHE):
        print(f"Loading cached features from {FEATURE_CACHE}...", flush=True)
        data = np.load(FEATURE_CACHE)
        X_train, y_train = data["X_train"], data["y_train"]
        X_test, y_test = data["X_test"], data["y_test"]
    else:
        train_paths, train_labels = collect_images(TRAIN_DIR)
        test_paths, test_labels = collect_images(TEST_DIR)
        X_train, y_train = extract_features(train_paths, train_labels, "train", n_workers=8)
        X_test, y_test = extract_features(test_paths, test_labels, "test", n_workers=8)
        np.savez(FEATURE_CACHE, X_train=X_train, y_train=y_train, X_test=X_test, y_test=y_test)
        print(f"Saved feature cache to {FEATURE_CACHE}", flush=True)

    print(f"\nTrain shape: {X_train.shape}, class counts: {np.bincount(y_train).tolist()}", flush=True)
    print(f"Test  shape: {X_test.shape}, class counts: {np.bincount(y_test).tolist()}", flush=True)

    # Tune regularization C using 5-fold stratified CV on training set only
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    best_c, best_cv = None, -1.0
    print("\nTuning LogisticRegression C (5-fold CV on train):", flush=True)
    for c in (0.001, 0.005, 0.01, 0.05, 0.1):
        pipe = Pipeline([
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=c, max_iter=1000, solver="lbfgs")),
        ])
        scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="accuracy", n_jobs=5)
        mean_score = float(scores.mean())
        print(f"  C={c:<6} -> CV accuracy={mean_score:.4%}", flush=True)
        if mean_score > best_cv:
            best_cv = mean_score
            best_c = c

    # Train final model on full training set
    print(f"\nTraining final model with C={best_c} on {len(y_train)} images...", flush=True)
    final_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(C=best_c, max_iter=1000, solver="lbfgs")),
    ])
    final_pipe.fit(X_train, y_train)

    # Strict held-out evaluation on test set
    y_prob = final_pipe.predict_proba(X_test)[:, 1]
    y_pred = (y_prob > 0.5).astype(np.int32)
    test_acc = float(accuracy_score(y_test, y_pred))
    test_auc = float(roc_auc_score(y_test, y_prob))

    print(f"\nHeld-out TEST accuracy: {test_acc:.4%} ({(y_pred == y_test).sum()}/{len(y_test)})", flush=True)
    print(f"Held-out TEST ROC AUC:  {test_auc:.5f}", flush=True)
    print("Confusion matrix (rows=true [Cat, Dog], cols=pred [Cat, Dog]):", flush=True)
    print(confusion_matrix(y_test, y_pred), flush=True)
    print(classification_report(y_test, y_pred, target_names=CLASSES, digits=4), flush=True)

    artifact = {
        "pipeline": final_pipe,
        "backbone": os.path.basename(ONNX_PATH),
        "feature_layer": FEATURE_LAYER,
        "input_size": INPUT_SIZE,
        "mean": MEAN.tolist(),
        "std": STD.tolist(),
        "classes": CLASSES,
        "best_c": best_c,
        "cv_accuracy": best_cv,
        "test_accuracy": test_acc,
        "test_roc_auc": test_auc,
        "train_samples": int(len(y_train)),
        "test_samples": int(len(y_test)),
    }
    joblib.dump(artifact, MODEL_OUT)
    print(f"\nSaved trained classifier to {MODEL_OUT}", flush=True)


if __name__ == "__main__":
    main()
