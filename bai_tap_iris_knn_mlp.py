"""
Bài tập thực hành Buổi 8 (Week 7) - Hoạt động phân loại hoa Iris bằng scikit-learn
So sánh mô hình k-NN và Mạng nơ-ron nhiều lớp (MLP) trên tập kiểm tra.

Chạy từ thư mục gốc:
    python3 bai_tap_iris_knn_mlp.py
"""

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier


def main():
    # 1. Đọc dữ liệu Iris từ thư mục data/
    df = pd.read_csv("data/iris.csv")
    feature_cols = ["dai_dai", "rong_dai", "dai_canh", "rong_canh"]
    X = df[feature_cols].to_numpy()
    y = df["nhan"].to_numpy()
    target_names = ["setosa", "versicolor", "virginica"]

    print(f"Tổng số mẫu: {len(X)} | Số đặc trưng: {X.shape[1]} | Số lớp: {len(target_names)}")

    # 2. Chia dữ liệu train/test theo tỷ lệ 70/30 (giữ nguyên phân bố lớp)
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.3, random_state=42, stratify=y
    )

    # 3. Chuẩn hóa đặc trưng (chỉ fit trên tập train để tránh rò rỉ dữ liệu)
    scaler = StandardScaler().fit(X_tr)
    X_tr_sc = scaler.transform(X_tr)
    X_te_sc = scaler.transform(X_te)

    # 4. Khởi tạo và huấn luyện k-NN (k=5) và MLP (2 lớp ẩn: 16, 8)
    knn = KNeighborsClassifier(n_neighbors=5)
    mlp = MLPClassifier(hidden_layer_sizes=(16, 8), max_iter=2000, random_state=0)

    knn.fit(X_tr_sc, y_tr)
    mlp.fit(X_tr_sc, y_tr)

    # 5. Đánh giá trên tập kiểm tra (chưa từng dùng để huấn luyện)
    models = {
        "k-NN (k=5)": knn,
        "MLP (16, 8)": mlp,
    }

    print("\n=== 1. SO SÁNH ĐỘ CHÍNH XÁC TRÊN TẬP TRAIN / TEST (70/30) ===")
    results = {}
    for name, model in models.items():
        train_acc = model.score(X_tr_sc, y_tr)
        y_pred = model.predict(X_te_sc)
        test_acc = accuracy_score(y_te, y_pred)
        cm = confusion_matrix(y_te, y_pred)
        results[name] = {
            "train_acc": train_acc,
            "test_acc": test_acc,
            "y_pred": y_pred,
            "cm": cm,
        }
        print(f"{name:12s} | Train acc: {train_acc:.3f} | Test acc: {test_acc:.3f} "
              f"({int((y_pred == y_te).sum())}/{len(y_te)} mẫu đúng)")

    # 6. Ma trận nhầm lẫn và báo cáo phân loại chi tiết
    for name in models:
        print(f"\n--- Chi tiết đánh giá: {name} ---")
        print("Ma trận nhầm lẫn (hàng: thực tế, cột: dự đoán):")
        print(results[name]["cm"])
        print("\nBáo cáo phân loại:")
        print(classification_report(y_te, results[name]["y_pred"], target_names=target_names, digits=3))

    # 7. Khảo sát ảnh hưởng của k trong k-NN trên tập kiểm tra
    print("=== 2. KHẢO SÁT SIÊU THAM SỐ k CỦA k-NN TRÊN TẬP TEST ===")
    for k in (1, 3, 5, 7, 9, 11):
        m_k = KNeighborsClassifier(n_neighbors=k).fit(X_tr_sc, y_tr)
        print(f"k = {k:2d} | Train acc: {m_k.score(X_tr_sc, y_tr):.3f} | Test acc: {m_k.score(X_te_sc, y_te):.3f}")

    # 8. Kiểm tra chéo 5 phần (5-fold Cross-Validation) với Pipeline (chuẩn hóa độc lập mỗi fold)
    print("\n=== 3. KIỂM TRA CHÉO 5 PHẦN (5-FOLD CV) ===")
    cv_models = {
        "k-NN (k=5)": make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=5)),
        "MLP (16, 8)": make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(16, 8), max_iter=2000, random_state=0)),
        "Cây quyết định (depth=3)": DecisionTreeClassifier(max_depth=3, random_state=0),
    }
    cv_summary = {}
    for name, pipe in cv_models.items():
        scores = cross_val_score(pipe, X, y, cv=5)
        cv_summary[name] = (scores.mean(), scores.std())
        print(f"{name:26s} | Mean CV acc: {scores.mean():.3f} ± {scores.std():.3f}")

    # 9. Vẽ biểu đồ trực quan so sánh k-NN và MLP (nếu có matplotlib)
    try:
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 3, figsize=(13, 4))

        # Biểu đồ 1: So sánh Accuracy (Test và 5-Fold CV)
        names = ["k-NN (k=5)", "MLP (16, 8)"]
        test_scores = [results[n]["test_acc"] for n in names]
        cv_means = [cv_summary[n][0] for n in names]
        x_pos = np.arange(len(names))
        width = 0.35

        b1 = axes[0].bar(x_pos - width / 2, test_scores, width, label="Test (30%)", color="#3b82f6")
        b2 = axes[0].bar(x_pos + width / 2, cv_means, width, label="5-Fold CV", color="#f59e0b")
        axes[0].set_ylim(0.85, 1.02)
        axes[0].set_xticks(x_pos)
        axes[0].set_xticklabels(names)
        axes[0].set_ylabel("Accuracy")
        axes[0].set_title("So sánh độ chính xác trên Iris")
        axes[0].legend()
        for bar in list(b1) + list(b2):
            h = bar.get_height()
            axes[0].text(bar.get_x() + bar.get_width() / 2, h + 0.005, f"{h:.3f}", ha="center", va="bottom", fontsize=9)

        # Biểu đồ 2 & 3: Ma trận nhầm lẫn của k-NN và MLP
        for ax, name in zip(axes[1:], names):
            cm = results[name]["cm"]
            im = ax.imshow(cm, cmap="Blues")
            ax.set_title(f"Ma trận nhầm lẫn: {name}")
            ax.set_xticks(range(3))
            ax.set_yticks(range(3))
            ax.set_xticklabels(target_names, rotation=20)
            ax.set_yticklabels(target_names)
            ax.set_xlabel("Dự đoán")
            ax.set_ylabel("Thực tế")
            for i in range(3):
                for j in range(3):
                    color = "white" if cm[i, j] > cm.max() / 2 else "black"
                    ax.text(j, i, str(cm[i, j]), ha="center", va="center", color=color, fontsize=11, fontweight="bold")

        plt.tight_layout()
        plt.savefig("ket_qua_so_sanh_iris.png", dpi=150)
        print("\nĐã lưu biểu đồ so sánh tại: ket_qua_so_sanh_iris.png")
    except ImportError:
        print("\n(Bỏ qua vẽ biểu đồ do chưa cài đặt matplotlib)")


if __name__ == "__main__":
    main()
