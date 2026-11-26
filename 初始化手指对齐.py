from 圆形圆心检测 import *
from 额外透明桌面 import *
from 骨架识别并转指令 import *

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


def linear_fit(xlist, ylist, remove_invalid=True):
    """
    线性拟合函数：y = kx + m（增强版，包含数据验证和清洗）

    参数:
        xlist: x数据列表/数组，可能包含None或NaN
        ylist: y数据列表/数组，可能包含None或NaN
        remove_invalid: 是否自动移除无效值（None/NaN）

    返回:
        tuple: (k, m) 拟合参数
    """
    # 将输入转换为numpy数组
    x = np.array(xlist)
    y = np.array(ylist)

    # 检查数据有效性
    if remove_invalid:
        # 创建有效数据的掩码（排除None和NaN）
        valid_mask = ~np.isnan(x) & ~np.isnan(y)

        # 额外处理None值（将None转换为NaN）
        if x.dtype == object or any(v is None for v in x):
            x = np.array([np.nan if v is None else v for v in x])
            valid_mask = valid_mask & ~np.isnan(x)

        if y.dtype == object or any(v is None for v in y):
            y = np.array([np.nan if v is None else v for v in y])
            valid_mask = valid_mask & ~np.isnan(y)

        # 应用掩码，只保留有效数据
        x_valid = x[valid_mask]
        y_valid = y[valid_mask]

        # 检查剩余数据量是否足够进行拟合
        if len(x_valid) < 2:
            raise ValueError(f"有效数据点不足，需要至少2个点，当前只有{len(x_valid)}个有效点")
    else:
        x_valid, y_valid = x, y
        # 直接检查是否存在None值
        if any(v is None for v in x_valid) or any(v is None for v in y_valid):
            raise ValueError("数据中包含None值，请设置remove_invalid=True或清理数据")

    # 使用polyfit进行一阶多项式拟合
    try:
        k, m = np.polyfit(x_valid, y_valid, 1)
        return k, m
    except Exception as e:
        raise RuntimeError(f"线性拟合失败: {str(e)}")


def cul_circle_xy_and_cam_xy(total_x=3, total_y=3):
    # 打开摄像头（0表示默认摄像头）
    tk_cursor.update_position(-side_table_w, 0)
    M_stretch = np.load('M_stretch.npy')
    cap = cv2.VideoCapture(1)
    sti = 0
    circle_pos = [[] for i in range(total_x * total_y)]
    total_x += 2
    total_y += 2
    for x in range(1, total_x - 1):
        for y in range(1, total_y - 1):
            st = (x / total_x + 0.1 / total_x, y / total_y + 0.1 / total_y)
            ox, oy = (st * side_table_size).astype(np.int16)
            tk_cursor.draw_circle(ox, oy, radius=90, color='seagreen', keep_old=False)
            time.sleep(0.2)
            for _ in range(20):
                # 读取帧
                ret, frame = cap.read()
                frame = cv2.flip(cv2.flip(frame, 0), 1)
                h, w = frame.shape[:2]
                frame = trans_img(frame, M_stretch, w=dpt_w, h=dpt_h)  # 拉伸

                cx, cy = (st * cam_size).astype(np.int16)
                cv2.circle(frame, (cx, cy), 5, (0, 0, 255), 3)  # 绘制圆心

                # 检测绿色圆形
                dxy, mask = detect_circle(frame, draw=True, single=True, blue=False)
                if dxy is not None:
                    dx, dy = dxy
                    circle_pos[sti].append([dx / cam_w, dy / cam_h, st[0], st[1]])
                    print(sti,
                          len(circle_pos[sti]))  # , [float(x / cam_w), float(y / cam_h), float(st[0]), float(st[1])])
                cv2.imshow('Circle Detection', frame)
                if mask is not None:
                    cv2.imshow('mask', mask)
                # 按'q'键退出
                if cv2.waitKey(50) & 0xFF == ord('q'):
                    break
            mean_data_list = []
            for _ in range(4):
                data_list = []
                for dl in range(len(circle_pos[sti])):
                    data_list.append(circle_pos[sti][dl][_])
                mean_data = cluster_and_average(data_list)[0]
                mean_data_list.append(mean_data)
            circle_pos[sti] = mean_data_list
            sti += 1
            if sti == len(circle_pos):
                break
    print(circle_pos)
    circle_pos = np.array(circle_pos)
    np.savez(f'circle_pos.npz', matrix=circle_pos)
    print(circle_pos.shape)
    # 释放资源
    cap.release()
    cv2.destroyAllWindows()
    return circle_pos


def remove_none_from_list(input_list):
    cleaned_list = [item.tolist() for item in input_list if item[0] is not None]
    cleaned_list = np.array(cleaned_list)
    return cleaned_list


def cul_kxmxkymy(circle_pos):
    circle_pos = remove_none_from_list(circle_pos)  # 去掉None，因为这些没识别出圆形
    print('circle_pos', circle_pos)
    kx, mx = linear_fit(circle_pos[:, 0], circle_pos[:, 2])
    ky, my = linear_fit(circle_pos[:, 1], circle_pos[:, 3])
    kxmxkymy = [kx, mx, ky, my]
    kxmxkymy = np.array(kxmxkymy)
    print('kxmxkymy', kxmxkymy)
    np.savez(f'kxmxkymy.npz', matrix=kxmxkymy)
    return kxmxkymy


def test_kxmxkymy(kxmxkymy):
    kx, mx, ky, my = kxmxkymy
    # 打开摄像头（0表示默认摄像头）
    tk_cursor.update_position(-side_table_w, 0)
    M_stretch = np.load('M_stretch.npy')
    recognizer.M_stretch = M_stretch
    cap = cv2.VideoCapture(1)

    while 1:
        # st = #(x / total_x + 0.1 / total_x, y / total_y + 0.1 / total_y)

        # 读取帧
        ret, frame = cap.read()

        frame = cv2.flip(cv2.flip(frame, 0), 1)
        # h, w = frame.shape[:2]
        recognizer.process_frame(frame)
        frame = recognizer.M_stretch_frame  # trans_img(frame, M_stretch, w=dpt_w, h=dpt_h)  # 拉伸
        if recognizer.hand_type in ["Left", "Right"]:
            landmarks = recognizer.old_landmarks_list[recognizer.hand_type]
            TIP_array = landmarks[range(4, 21, 4)]
            for st in TIP_array:
                cx, cy = (st * cam_size).astype(np.int16)
                cv2.circle(frame, (cx, cy), 5, (0, 0, 255), 3)  # 绘制圆心

            ox, oy = st
            st[0] = kx * ox + mx
            st[1] = ky * oy + my
            ox, oy = (st * side_table_size).astype(np.int16)
            tk_cursor.draw_circle(ox, oy, radius=90, color='seagreen', keep_old=False)

        cv2.imshow('Circle test', frame)
        # 按'q'键退出
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break


def fix_xy(xy, kxmxkymy):#xy可以是numpy矩阵[[x1,y1],[x2,y2]]
    kxy = kxmxkymy[[0, 2]]
    mxy = kxmxkymy[[1, 3]]
    xy = kxy * xy + mxy#
    return xy


if __name__ == "__main__":
    # print(cluster_and_average([0,0,0,0,0,1,2,5,3,8,0.1,0.5,9.6,7])[0])#聚类降噪
    if 0:  # 开始投影圆形，并矫正
        circle_pos = cul_circle_xy_and_cam_xy(3, 3)
    else:
        # 更推荐使用 with 语句，能自动处理资源释放
        with np.load(f'circle_pos.npz', allow_pickle=True) as data:
            circle_pos = data['matrix']

    if 0:  # 计算一次拟合函数的k和m
        kxmxkymy = cul_kxmxkymy(circle_pos)
    else:
        with np.load(f'kxmxkymy.npz', allow_pickle=True) as data:
            kxmxkymy = data['matrix']

    test_kxmxkymy(kxmxkymy)
    # test_kxmxkymy([1,0,1,0])#相当于不叫正
