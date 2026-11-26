import numpy as np
from collections import Counter


def cluster_and_average(data_list, method='kmeans', n_clusters=None):
    """
    将元素按数值进行聚类，选出数量最多的类并求其平均值

    参数:
        data_list: 输入的数据列表
        method: 聚类方法，可选 'kmeans', 'dbscan', 'simple'
        n_clusters: 聚类数量（对于K-means方法）

    返回:
        average_value: 数量最多的类的平均值
        cluster_info: 聚类详细信息
    """
    if not data_list:
        return None, "输入列表为空"

    data = np.array(data_list).reshape(-1, 1)  # 转换为二维数组

    if method == 'kmeans':
        return _kmeans_clustering(data, n_clusters)
    elif method == 'dbscan':
        return _dbscan_clustering(data)
    elif method == 'simple':
        return _simple_clustering(data_list)
    else:
        return _simple_clustering(data_list)  # 默认使用简单方法


def _simple_clustering(data_list):
    """简单聚类方法：基于数值范围和密度"""
    if len(data_list) == 1:
        return data_list[0], {"cluster_labels": [0], "largest_cluster_size": 1}

    # 对数据进行排序
    sorted_data = sorted(data_list)

    # 计算相邻点的差值
    diffs = [sorted_data[i + 1] - sorted_data[i] for i in range(len(sorted_data) - 1)]

    if not diffs:  # 只有两个点的情况
        avg_diff = abs(sorted_data[1] - sorted_data[0])
    else:
        avg_diff = np.mean(diffs)

    # 设置聚类阈值（基于平均差值的倍数）
    threshold = avg_diff * 1.5

    # 进行聚类
    clusters = []
    current_cluster = [sorted_data[0]]

    for i in range(1, len(sorted_data)):
        if sorted_data[i] - sorted_data[i - 1] <= threshold:
            current_cluster.append(sorted_data[i])
        else:
            clusters.append(current_cluster)
            current_cluster = [sorted_data[i]]

    clusters.append(current_cluster)  # 添加最后一个聚类

    # 找出数量最多的聚类
    largest_cluster = max(clusters, key=len)
    average_value = np.mean(largest_cluster)

    # 构建聚类标签（用于返回信息）
    cluster_labels = []
    for i, cluster in enumerate(clusters):
        for value in cluster:
            cluster_labels.append((value, i))

    cluster_info = {
        "clusters": clusters,
        "largest_cluster_size": len(largest_cluster),
        "largest_cluster_range": (min(largest_cluster), max(largest_cluster)),
        "total_clusters": len(clusters)
    }

    return average_value, cluster_info


def _kmeans_clustering(data, n_clusters=None):
    """使用K-means进行聚类[1,2](@ref)"""
    from sklearn.cluster import KMeans

    if n_clusters is None:
        # 自动确定聚类数量（使用肘部法则简化版）
        n_clusters = min(5, len(data) // 3)  # 简单的启发式方法
        if n_clusters < 1:
            n_clusters = 1

    if len(data) <= n_clusters:
        # 数据点太少，直接返回所有数据的平均值
        average_value = np.mean(data)
        return average_value, {"cluster_labels": [0] * len(data), "largest_cluster_size": len(data)}

    # 执行K-means聚类[3](@ref)
    kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
    labels = kmeans.fit_predict(data)

    # 统计每个聚类的数量
    unique_labels, counts = np.unique(labels, return_counts=True)
    largest_cluster_idx = unique_labels[np.argmax(counts)]

    # 获取数量最多的聚类中的数据
    largest_cluster_data = data[labels == largest_cluster_idx]
    average_value = np.mean(largest_cluster_data)

    cluster_info = {
        "cluster_labels": labels.tolist(),
        "largest_cluster_size": len(largest_cluster_data),
        "cluster_centers": kmeans.cluster_centers_.flatten().tolist(),
        "total_clusters": len(unique_labels)
    }

    return average_value, cluster_info


def _dbscan_clustering(data):
    """使用DBSCAN进行密度聚类[1,2](@ref)"""
    from sklearn.cluster import DBSCAN
    from sklearn.preprocessing import StandardScaler

    if len(data) < 2:
        return np.mean(data), {"cluster_labels": [0], "largest_cluster_size": 1}

    # 数据标准化
    scaler = StandardScaler()
    data_scaled = scaler.fit_transform(data)

    # 执行DBSCAN聚类
    dbscan = DBSCAN(eps=0.5, min_samples=2)
    labels = dbscan.fit_predict(data_scaled)

    # 统计聚类结果（忽略噪声点，标签为-1）
    unique_labels = set(labels)

    if len(unique_labels) == 1 and -1 in unique_labels:
        # 所有点都是噪声，返回整体平均值
        average_value = np.mean(data)
        return average_value, {"cluster_labels": labels.tolist(), "largest_cluster_size": len(data)}

    # 找出数量最多的聚类（排除噪声）
    cluster_sizes = {}
    for label in unique_labels:
        if label != -1:  # 忽略噪声点
            cluster_sizes[label] = np.sum(labels == label)

    if not cluster_sizes:  # 如果没有找到有效的聚类
        average_value = np.mean(data)
        return average_value, {"cluster_labels": labels.tolist(), "largest_cluster_size": len(data)}

    largest_cluster_label = max(cluster_sizes, key=cluster_sizes.get)
    largest_cluster_data = data[labels == largest_cluster_label]
    average_value = np.mean(largest_cluster_data)

    cluster_info = {
        "cluster_labels": labels.tolist(),
        "largest_cluster_size": len(largest_cluster_data),
        "noise_points": np.sum(labels == -1),
        "total_clusters": len([l for l in unique_labels if l != -1])
    }

    return average_value, cluster_info







# print(cluster_and_average([0,0,0,0,0,1,2,5,3,8,0.1,0.5,9.6,7])[0])