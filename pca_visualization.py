import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.cluster import KMeans


def load_data(path: str = "user_profiles.csv") -> pd.DataFrame:
    df = pd.read_csv(path)
    return df


def build_numeric_features(df: pd.DataFrame):
    num_cols = ["年龄", "最近活跃天数", "月消费金额"]
    scaler = StandardScaler()
    X_num = scaler.fit_transform(df[num_cols])
    return X_num, num_cols


def ensure_kmeans_labels(X: np.ndarray, k: int = 3, seed: int = 42):
    km = KMeans(n_clusters=k, random_state=seed, n_init=10)
    labels = km.fit_predict(X)
    return labels


def plot_pca_2d(X_num: np.ndarray, labels: np.ndarray, out_path: str = "pca_2d.png"):
    pca = PCA(n_components=2, random_state=42)
    comps = pca.fit_transform(X_num)
    colors = {0: "red", 1: "blue", 2: "green"}
    plt.figure(figsize=(8, 6))
    for cid in np.unique(labels):
        idx = np.where(labels == cid)[0]
        plt.scatter(comps[idx, 0], comps[idx, 1], s=18, c=colors.get(cid, "gray"), label=f"群体 {cid}")
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.legend()
    plt.title("PCA 2D 可视化（按KMeans群体着色）")
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()


def plot_pca_3d(X_num: np.ndarray, labels: np.ndarray, out_path: str = "pca_3d.png"):
    pca = PCA(n_components=3, random_state=42)
    comps = pca.fit_transform(X_num)
    colors = {0: "red", 1: "blue", 2: "green"}
    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(111, projection="3d")
    for cid in np.unique(labels):
        idx = np.where(labels == cid)[0]
        ax.scatter(comps[idx, 0], comps[idx, 1], comps[idx, 2], s=15, c=colors.get(cid, "gray"), label=f"群体 {cid}")
    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")
    ax.set_zlabel("PC3")
    ax.set_title("PCA 3D 可视化（按KMeans群体着色）")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close()


def main():
    print("[进度] 加载数据 user_profiles.csv")
    df = load_data()
    print(f"样本数:{len(df)}")

    print("[进度] 构建数值特征并标准化")
    X_num, num_cols = build_numeric_features(df)
    print(f"使用数值列:{num_cols} 维度:{X_num.shape}")

    print("[进度] 获取KMeans标签（基于数值特征重算）")
    labels = ensure_kmeans_labels(X_num, k=3)

    print("[进度] 绘制二维PCA散点图")
    plot_pca_2d(X_num, labels, out_path="pca_2d.png")
    print("✅ 输出 pca_2d.png")

    print("[进度] 绘制三维PCA散点图")
    plot_pca_3d(X_num, labels, out_path="pca_3d.png")
    print("✅ 输出 pca_3d.png")


if __name__ == "__main__":
    main()
