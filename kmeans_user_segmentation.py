import pandas as pd
import numpy as np
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.cluster import KMeans


def load_data(path: str = "user_profiles.csv") -> pd.DataFrame:
    df = pd.read_csv(path)
    return df


def build_features(df: pd.DataFrame):
    cat_cols = ["性别", "所在城市", "消费水平"]
    num_cols = ["年龄", "最近活跃天数", "月消费金额"]

    enc = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
    X_cat = enc.fit_transform(df[cat_cols])

    scaler = StandardScaler()
    X_num = scaler.fit_transform(df[num_cols])

    X = np.hstack([X_cat, X_num])
    return X, enc, scaler, cat_cols, num_cols


def kmeans_cluster(X: np.ndarray, k: int = 3, seed: int = 42):
    km = KMeans(n_clusters=k, random_state=seed, n_init=10)
    labels = km.fit_predict(X)
    centers = km.cluster_centers_
    return labels, centers, km


def closest_users_to_centers(X: np.ndarray, labels: np.ndarray, centers: np.ndarray):
    reps = []
    for cid in range(centers.shape[0]):
        idx = np.where(labels == cid)[0]
        cluster_X = X[idx]
        dists = np.linalg.norm(cluster_X - centers[cid], axis=1)
        closest_idx_in_cluster = idx[np.argmin(dists)]
        reps.append(closest_idx_in_cluster)
    return reps


def describe_cluster_user(user: pd.Series) -> str:
    return (
        f"性别:{user['性别']} 城市:{user['所在城市']} 消费水平:{user['消费水平']} "
        f"年龄:{user['年龄']} 最近活跃天数:{user['最近活跃天数']}"
    )


def main():
    print("[进度] 加载数据 user_profiles.csv")
    df = load_data()
    print(f"样本数:{len(df)} 列:{list(df.columns)}")

    print("[进度] 构建特征（OneHot + 标准化）")
    X, enc, scaler, cat_cols, num_cols = build_features(df)
    print(f"特征维度:{X.shape}")

    print("[进度] 运行 K-Means 聚类 (K=3)")
    labels, centers, km = kmeans_cluster(X, k=3)

    print("[进度] 寻找各群体代表用户（距离质心最近）")
    rep_indices = closest_users_to_centers(X, labels, centers)

    for i, ridx in enumerate(rep_indices):
        user = df.iloc[ridx]
        print(f"群体 {i} 代表用户索引:{ridx}")
        print(describe_cluster_user(user))
        print("---")

    print("[分析与解读]")
    # 简短示例解读：可根据实际代表用户的字段进行细化
    # 这里只给出模板式的解读提示
    print("群体0：可能是高活跃度、年龄较低、集中一线城市的用户")
    print("群体1：可能是中等活跃、年龄中位、覆盖更广城市的用户")
    print("群体2：可能是低活跃度、年龄较高、消费水平偏低的用户")


if __name__ == "__main__":
    main()
