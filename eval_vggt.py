import numpy as np
import argparse
import sys, os
from datetime import datetime
from scipy.spatial.transform import Rotation as R
from scipy.spatial.transform import Slerp
import open3d as o3d
import glob
import json
import math
import struct  # 添加struct模块用于读取二进制数据
# import CSF
import lzf
import cv2
# import xrange
# --- 新增: 自定义颜色条支持 ---
def load_colorbar_lut(colorbar_path: str, num_samples: int = 256):
    """
    从横向颜色条图片生成 LUT (num_samples,3)  RGB, 取纵向平均并线性重采样
    """
    img = cv2.imread(colorbar_path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"无法读取颜色条图片: {colorbar_path}")
    # 纵向平均得到 (W,3) BGR
    line = img.mean(axis=0)  # (W,3)
    # 重采样到 num_samples
    line_rs = cv2.resize(line[np.newaxis, :, :], (num_samples, 1), interpolation=cv2.INTER_LINEAR)[0]
    # BGR->RGB 并归一化
    lut = line_rs[:, ::-1].astype(np.float32) / 255.0
    return lut  # (num_samples,3)

def map_intensity_to_colors(v_norm: np.ndarray, lut: np.ndarray):
    """
    v_norm: (N,) 已归一化到[0,1]
    lut: (K,3)
    """
    K = lut.shape[0]
    idx_f = v_norm * (K - 1)
    idx0 = np.floor(idx_f).astype(np.int32)
    idx1 = np.clip(idx0 + 1, 0, K - 1)
    w = (idx_f - idx0).reshape(-1, 1)
    colors = (1 - w) * lut[idx0] + w * lut[idx1]
    return colors
T_car_cam30 = np.array([[0.010250449180603028, -0.002587662311270833,0.9999440312385559,1.8933300971984864],
                         [-0.9998489022254944,0.014012297615408898,0.01028573326766491, 0.07641089707612992],
                         [-0.014038133434951306,-0.999898374080658,-0.002443637466058135,1.2840501070022584]])

T_car_lidar = np.array([[0.9999892115592957,0.004593785852193832,-0.0007825733628123999,1.3139846324920655],
                        [-0.004600699059665203,0.9999481439590454,-0.009073350578546524,0.0018172748386859894],
                        [0.0007408538367599249,0.009076853282749653,0.9999586939811707,1.7520785331726075]])
# import ipdb;ipdb.set_trace()
K_cam30 = np.array([[7344.39013671875,0.0,1797.010009765625],
                     [0.0,7343.580078125,1017.5700073242188],
                     [0.0, 0.0, 1.0]])


img_pcd_file = os.path.join(os.path.dirname(os.path.abspath(__file__)),'img_pcd_files')
def matrix3x4_matmul(pose1:np.ndarray, pose2:np.ndarray):
    res = np.zeros((3, 4))
    res[:, : 3] = pose1[:, :3] @ pose2[:, :3]
    res[:, 3] = pose1[:, :3] @ pose2[:, 3] +  pose1[:, 3]
    return res

def matrix3x4_inv(pose1:np.ndarray):
    res = np.zeros((3, 4))
    res[:, : 3] = np.transpose(pose1[:, : 3])
    res[:, 3] = - res[:, : 3] @ pose1[:, 3]
    return res

def cout(arr):
    print(np.array2string(arr, formatter={'float_kind':lambda x: "{:.3f}".format(x)}))


def convert_camera_pose2_first(poses: np.ndarray):
    out_put_pose = np.zeros_like(poses)
    R0 = poses[0][:, : 3].copy()
    R0_inv = R0.T
    t0_inv = - (R0_inv @ (poses[0][:, 3])).copy()
    N = poses.shape[0]
    for i in range(N):
        R_w_cari =  (poses[i][:,:3]).copy()
        t_w_cari =  (poses[i][:,3]).copy()
        out_put_pose[i][:,:3] = R0_inv @ R_w_cari
        out_put_pose[i][:, 3] = (R0_inv @ t_w_cari) + t0_inv
        # print(poses[i][:, 3])
    return out_put_pose
def time_convert_unix(date_str):
    parts = date_str.split('-')
    date_time_str = '-'.join(parts[:-1])
    milliseconds = int(parts[-1])
    dt = datetime.strptime(date_time_str, "%Y-%m-%d-%H-%M-%S")
    timestamp_seconds = int(dt.timestamp())
    total_nanoseconds = int(timestamp_seconds * 1e9 + milliseconds*1e6)
    return total_nanoseconds


def get_lidar_time_stamp(lidar_folder):
    file_names = [f for f in os.listdir(lidar_folder) if os.path.isfile(os.path.join(lidar_folder, f))]
    pcd_file_t = [int(f.split('.')[0]) for f in file_names]
    pcd_file_t.sort()
    # print(pcd_file_t)
    return pcd_file_t


def get_data_gt_poses(gt_file):
    poses = []
    timestamps = []
    R_car_cam = T_car_cam30[:,:3]
    t_car_cam = T_car_cam30[:, 3]
    # pose_camera2world
    with open(gt_file, 'r') as file:
        for line in file:
            data = list(line.strip().split())
            timestamp = data[0]
            pose_matrix = np.array(list(map(float,data[1:]))).reshape(3, 4)
            timestamps.append(time_convert_unix(timestamp))
            R_w_car =  pose_matrix[:,:3].copy()
            t_w_car =  pose_matrix[:,3]
            pose_matrix[:,:3] = R_w_car @ R_car_cam
            pose_matrix[:,3]  = R_w_car @ t_car_cam + t_w_car
            poses.append(pose_matrix)
    # breakpoint()
    return np.array(timestamps), np.array(poses)

def binary_search_nearest(timestamps, target_timestamp):
    left, right = 0, len(timestamps) - 1
    while left < right - 1:
        mid = (left + right) // 2
        if timestamps[mid] < target_timestamp:
            left = mid
        else:
            right = mid

    if abs(timestamps[left] - target_timestamp) < abs(timestamps[right] - target_timestamp):
        return left
    else:
        return right
def interpolate_rotation_matrix(R0, R1, t):
    key_rots = R.from_matrix(np.stack([R0, R1]))
    slerp = Slerp([0, 1], key_rots)
    interp_rot = slerp(t)
    return interp_rot.as_matrix()
  
def interpolate_pose(timestamps, poses, target_timestamps):
    interpolated_poses=[]
    if isinstance(target_timestamps, list):
        if target_timestamps[0] > timestamps[-1]:
            print("target_timestamp is greater than timestamps ")
            return interpolated_poses
        if target_timestamps[-1] < timestamps[0]:
            print("target_timestamp is less than  timestamps ")
            return interpolated_poses
    else:
        target_timestamps = list([target_timestamps])

    for t in range(len(target_timestamps)):
        tt = target_timestamps[t]
        for i in range(len(timestamps)):
            if timestamps[i] <= tt <= timestamps[i + 1]:
                t1 = timestamps[i]
                t2 = timestamps[i + 1]
                pose1 = poses[i]
                pose2 = poses[i + 1]
                rot1 = pose1[:, :3]
                rot2 = pose2[:, :3]
                trans1 = pose1[:, 3]
                trans2 = pose2[:, 3]
                alpha = (tt - t1) / (t2 - t1)
                # print(alpha)
                interpolated_rot_matrix =interpolate_rotation_matrix(rot1, rot2, alpha)
                interpolated_trans = (1 - alpha) * trans1 + alpha * trans2
                interpolated_pose = np.hstack((interpolated_rot_matrix, interpolated_trans.reshape(3, 1)))
                # print(interpolated_pose)
                interpolated_poses.append(interpolated_pose)

    return np.array(interpolated_poses)

def umeyama_alignment(x: np.ndarray, y: np.ndarray,
                      with_scale: bool = False):
    """
    Computes the least squares solution parameters of an Sim(m) matrix
    that minimizes the distance between a set of registered points.
    Umeyama, Shinji: Least-squares estimation of transformation parameters
                     between two point patterns. IEEE PAMI, 1991
    :param x: mxn matrix of points, m = dimension, n = nr. of data points
    :param y: mxn matrix of points, m = dimension, n = nr. of data points
    :param with_scale: set to True to align also the scale (default: 1.0 scale)
    :return: r, t, c - rotation matrix, translation vector and scale factor
    """
    if x.shape != y.shape:
        raise print("data matrices must have the same shape")
    x = x.T
    y = y.T
    # m = dimension, n = nr. of data points
    m, n = x.shape

    # means, eq. 34 and 35
    # 计算x点集的均值
    mean_x = x.mean(axis=1)
    # 计算y点集的均值
    mean_y = y.mean(axis=1)

    # 计算x点集的方差
    # 使用列减法进行计算
    sigma_x = 1.0 / n * (np.linalg.norm(x - mean_x[:, np.newaxis])**2)

    # 计算协方差矩阵
    outer_sum = np.zeros((m, m))
    # 遍历所有点对
    for i in range(n):
        # 计算每对点的外积并累加
        outer_sum += np.outer((y[:, i] - mean_y), (x[:, i] - mean_x))
    # 计算最终的协方差矩阵
    cov_xy = np.multiply(1.0 / n, outer_sum)

    # 对协方差矩阵进行奇异值分解
    u, d, v = np.linalg.svd(cov_xy)
    # 检查是否存在退化情况
    if np.count_nonzero(d > np.finfo(d.dtype).eps) < m - 1:
        raise print("Degenerate covariance rank, "
                                "Umeyama alignment is not possible")

    # 构造S矩阵
    s = np.eye(m)
    # 确保右手坐标系
    if np.linalg.det(u) * np.linalg.det(v) < 0.0:
        # 如果determinant小于0,将最后一个对角元素设为-1
        s[m - 1, m - 1] = -1

    # 计算旋转矩阵
    r = u.dot(s).dot(v)

    # 计算缩放因子和平移向量
    c = 1 / sigma_x * np.trace(np.diag(d).dot(s)) if with_scale else 1.0
    t = mean_y - np.multiply(c, r.dot(mean_x))

    return r, t, c


def segment_ground(pcd,
                   distance_threshold=0.05,
                   ransac_n=3,
                   num_iterations=1000):
    plane_model, inliers = pcd.segment_plane(distance_threshold,ransac_n,num_iterations)
    [a, b, c, d] = plane_model
    abcd = [a, b, c, d]
    inlier_cloud = pcd.select_by_index(inliers)
    outlier_cloud = pcd.select_by_index(inliers, invert=True)
    return abcd,inlier_cloud,outlier_cloud


def project_lida2camera(lidar_pcd, img, K, T_cam_lidar):    
    pass
numpy_pcd_type_mappings = [(np.dtype('float32'), ('F', 4)),
                           (np.dtype('float64'), ('F', 8)),
                           (np.dtype('uint8'), ('U', 1)),
                           (np.dtype('uint16'), ('U', 2)),
                           (np.dtype('uint32'), ('U', 4)),
                           (np.dtype('uint64'), ('U', 8)),
                           (np.dtype('int16'), ('I', 2)),
                           (np.dtype('int32'), ('I', 4)),
                           (np.dtype('int64'), ('I', 8))]
numpy_type_to_pcd_type = dict(numpy_pcd_type_mappings)
pcd_type_to_numpy_type = dict((q, p) for (p, q) in numpy_pcd_type_mappings)

def build_dtype(metadata):
    """ Build numpy structured array dtype from pcl metadata.

    Note that fields with count > 1 are 'flattened' by creating multiple
    single-count fields.

    *TODO* allow 'proper' multi-count fields.
    """
    fieldnames = []
    typenames = []
    for f, c, t, s in zip(metadata['FIELDS'],
                          metadata['COUNT'],
                          metadata['TYPE'],
                          metadata['SIZE']):
        np_type = pcd_type_to_numpy_type[(t, s)]
        if c == 1:
            fieldnames.append(f)
            typenames.append(np_type)
        else:
            fieldnames.extend(['%s_%04d' % (f, i) for i in range(c)])
            typenames.extend([np_type]*c)
    dtype = np.dtype(list(zip(fieldnames, typenames)))
    return dtype
def parse_binary_compressed_pc_data(f, dtype, metadata):
    """ Parse lzf-compressed data.
    Format is undocumented but seems to be:
    - compressed size of data (uint32)
    - uncompressed size of data (uint32)
    - compressed data
    - junk
    """
    fmt = 'II'
    compressed_size, uncompressed_size =\
        struct.unpack(fmt, f.read(struct.calcsize(fmt)))
    compressed_data = f.read(compressed_size)
    # TODO what to use as second argument? if buf is None
    # (compressed > uncompressed)
    # should we read buf as raw binary?
    buf = lzf.decompress(compressed_data, uncompressed_size)
    if len(buf) != uncompressed_size:
        raise IOError('Error decompressing data')
    # the data is stored field-by-field
    pc_data = np.zeros(metadata['WIDTH'], dtype=dtype)
    ix = 0
    for dti in range(len(dtype)):
        dt = dtype[dti]
        bytes = dt.itemsize * metadata['WIDTH']
        column = np.frombuffer(buf[ix:(ix+bytes)], dt)
        pc_data[dtype.names[dti]] = column
        ix += bytes
    return pc_data

def read_pcd_binary(pcd_file):
    # pcd = pypcd.PointCloud.from_path(pcd_file)
    # print(pcd)
    with open(pcd_file, 'rb') as f:
        # 读取pcd文件头信息
        header_dict = {}
        while True:
            line = f.readline().decode('utf-8').strip()
            key, value = line.split(" ", 1)
            header_dict[key] = value
            if key in ('FIELDS', 'TYPE'):
                header_dict[key] = value.split()
            if key in ('SIZE', 'COUNT'):
                header_dict[key] = map(int, value.split())
                # header_dict[key] = [int(i) for i in value.split()]
            elif key in ('WIDTH', 'HEIGHT', 'POINTS'):
                header_dict[key] = int(value)
            elif key == 'VIEWPOINT':
                header_dict[key] = map(float, value.split())
                # header_dict[key] = [float(i) for i in value.split()]
            if line.startswith("DATA"):
                break

        if header_dict['DATA'] == 'binary_compressed':

            # 从文件内容中读取三维坐标点云数据
            # dtype = np.dtype([('x', np.float32), ('y', np.float32), ('z', np.float32), ('intensity', np.uint8),
            #                   ('ring', np.uint16), ('timestamp', np.float64)])
            dtype = build_dtype(header_dict)  # 根据头信息构建数据类型
            data = parse_binary_compressed_pc_data(f, dtype, header_dict)  # 解析压缩的点云数据
            points = []  # 初始化点列表
            for id, p in enumerate(data):  # 遍历每个点的数据
                x, y, z, i = p[0], p[1], p[2], p[3]  # 提取x, y, z, intensity
                r = math.sqrt(x ** 2 + y ** 2 + z ** 2) * i  # 计算距离并乘以强度
                points.append(np.array([x, y, z, i, r]))  # 添加到点列表
            points = np.array(points)  # 转换为numpy数组
            isnan = np.isnan(points[:, :3])  # 检查xyz是否有NaN
            points = np.delete(points, np.where(isnan)[0], axis=0)  # 删除包含NaN的点

    return points


def read_data(path):
    for i in os.listdir(path):
        if i.split('.')[-1] == "png":
            file = os.path.join(path, i)
            print(file)
            data = cv2.imread(file, cv2.IMREAD_GRAYSCALE)
            print(data)
            print(np.unique(data), data.shape)
        if i.split('.')[-1] == 'pcd':
            file = os.path.join(path, i)
            read_pcd_binary(file)

def load_pts(file_path):
    """读取包含intensity信息的PCD文件"""
    points = []
    intensities = []
    pcd = o3d.geometry.PointCloud()
    # VERSION 0.7
    # FIELDS x y z intensity ring timestamp
    # SIZE 4 4 4 4 2 8
    # TYPE F F F F U F
    # COUNT 1 1 1 1 1 1
    # WIDTH 98800
    # HEIGHT 1
    # VIEWPOINT 0 0 0 1 0 0 0
    # POINTS 98800
    # FORMAT = '<4fHd'
    FORMAT = '<4fHd'  # 小端格式：4个float(4字节) + 1个unsigned short(2字节) + 1个double(8字节)
    POINT_SIZE = struct.calcsize(FORMAT)  # 26字节
    
    with open(file_path, 'rb') as fin:
        idx = 0
        while True:
            data = fin.read(POINT_SIZE)
            if not data:
                break
            if len(data) != POINT_SIZE:
                print(f"警告: 文件末尾处数据不完整，跳过最后 {len(data)} 字节")
                break
            # 解包数据：x, y, z, intensity, ring, time
            x, y, z, intensity,_,_ = struct.unpack(FORMAT, data)
            points.append([x, y, z])
            intensities.append(intensity)
            idx += 1
    
    # 创建点云对象
    pcd.points = o3d.utility.Vector3dVector(np.array(points))
    
    # 根据intensity着色
    intensities = np.array(intensities)
    # 将intensity归一化到[0,1]范围
    if len(intensities) > 0:
        intensity_normalized = (intensities - intensities.min()) / (intensities.max() - intensities.min() + 1e-8)
        # 使用热力图着色：低intensity为蓝色，高intensity为红色
        colors = np.zeros((len(points), 3))
        colors[:, 0] = intensity_normalized  # 红色通道
        colors[:, 2] = 1 - intensity_normalized  # 蓝色通道
        pcd.colors = o3d.utility.Vector3dVector(colors)
    
    print(f"加载了 {len(points)} 个点")
    return pcd

def main():
    
    DISPLAY_GROUD = False;
    """
    python3 eval_vggt.py --gt_pose ./backend-pose-vehicle.txt --gt_lidar ./top_center_lidar --vggt_point ./images_1725782004699999905_30.npy --vggt_pose ./images_1725782004699999905_pose_30.npy --vggt_img ./images_1725782004699999905 --pcd_format pts
    """
    parser = argparse.ArgumentParser(description="evalue vggt with gt")
    parser.add_argument(
        "--gt_pose", type=str, default="", help="trajectory file,  \
        The center of the vehicle relative to the world coordinates")
    parser.add_argument(
        "--gt_lidar", type=str, default="", help="lidar pcd folder")
    parser.add_argument(
        "--vggt_point", type=str, default="", help="vggt point cloud file(.ply or .npy format)"
    )
    parser.add_argument(
        "--vggt_pose", type=str, default="", help="vggt pose(.npy format)"
    )
    parser.add_argument(
        "--vggt_img", type=str, default="", help="vggt img folder"
    )
    parser.add_argument(
        "--pcd_format", type=str, default="pcd", 
        choices=["pcd","pts"], 
    )
    parser.add_argument(
        "--save_combined_ply", type=str, default="combined_vis.ply",
        help="保存当前可视化(所展示的)点云合并结果PLY文件路径")
    parser.add_argument(
        "--colorbar_image", type=str, default="C:/Users/Administrator/Pictures/Screenshots/color.png",
        help="自定义颜色条图片路径(横向渐变)。为空则使用OpenCV JET")
    args = parser.parse_args()

    gt_pose_file = args.gt_pose
    gt_lidar_folder= args.gt_lidar
    vggt_points_file = args.vggt_point
    vggt_pose_file = args.vggt_pose
    vggt_img = args.vggt_img
    pcd_format = args.pcd_format

    if gt_pose_file =="" or gt_lidar_folder == "" or vggt_points_file=="":
        print ("usage: python3 eval_vggt.py --gt_pose /path --gt_lidar /path --vggt_result /path")
        exit(-1)
    
    if not os.path.exists(img_pcd_file):
        print(img_pcd_file)
        os.makedirs(img_pcd_file)
    # 修复Windows路径分隔符问题
    image_files = glob.glob(os.path.join(vggt_img, "*"))
    image_names = []
    for img in image_files:
        # 使用os.path.basename获取文件名，然后提取时间戳
        filename = os.path.basename(img)
        # 去除文件扩展名，获取时间戳部分
        timestamp_str = os.path.splitext(filename)[0]
        try:
            image_names.append(int(timestamp_str))
        except ValueError:
            print(f"警告: 无法解析文件名中的时间戳: {filename}")
            continue
    image_names.sort()
    print("Load gt pose....")
    vggt_time = image_names  
    # all T_world_cam
    gt_tt, gt_poses = get_data_gt_poses(gt_pose_file)

    # breakpoint()
    # vggt gt pose
    vggt_gt_pose_w = interpolate_pose(gt_tt, gt_poses, vggt_time)
    #  vggt gt pose ,T_cam0_cami
    vggt_gt_pose = convert_camera_pose2_first(vggt_gt_pose_w)

    # print("vggt_gt_pose:")
    # cout(vggt_gt_pose[:,:,-1])


    ## 对齐
    # 论文是T_world(cam0)_cam
    print("align gt pose....")
    num = vggt_gt_pose.shape[0]
    vggt_pose = np.load(vggt_pose_file)[:num, ..., :]
    vggt_pose_first = convert_camera_pose2_first(vggt_pose)
    vggt_pose = vggt_pose_first
    # breakpoint()
    # import ipdb;ipdb.set_trace()
    R, T, S =umeyama_alignment(vggt_pose[:,:,-1], vggt_gt_pose[:,:,-1], True)
    print("R: ",R,"\nT: ",T,"\nscale: ", S)
    T = T.reshape(3, -1)
    # print(T.shape)
    source_point = vggt_pose[:,:,-1]

    transform_point = S*np.matmul(R , source_point.T)+ T
    # print("align_pose: ")
    # cout(transform_point.T)

    custom_lut = None
    if args.colorbar_image:
        custom_lut = load_colorbar_lut(args.colorbar_image, num_samples=512)
        print(f"[info] 使用自定义颜色条: {args.colorbar_image}, LUT大小={len(custom_lut)}")

    #获得每一帧的图像所对应的gt点云  相对于第一帧
    print("get gt point cloud and extract ground points...")
    # 创建一个空的点云对象用于存储GT点云
    gt_pcd = o3d.geometry.PointCloud()
    # 获取雷达数据的时间戳列表
    lidar_gt_tt = get_lidar_time_stamp(gt_lidar_folder)
    # 计算相机到雷达的变换矩阵
    T_cam30_lidar =  matrix3x4_inv(T_car_cam30)
    # 遍历每一帧图像
    for i in range(len(vggt_time)):
        # 获取当前图像的时间戳
        img_t = vggt_time[i]
        # 在雷达时间戳列表中找到最接近的时间戳
        index = binary_search_nearest(lidar_gt_tt, img_t)
        # 获取对应的雷达时间戳
        pcd_t = lidar_gt_tt[index]
        # 构造对应的点云文件路径，根据格式选择扩展名
        file_extension = ".pcd" if pcd_format == "pcd" else ".pts"
        close_pcd_file = os.path.join(gt_lidar_folder, str(pcd_t) + file_extension)
        
        # 获取该时刻的相机位姿(世界坐标系到相机坐标系的变换)
        close_pcd_pose = interpolate_pose(gt_tt,gt_poses, pcd_t)[0]  # T_w_cam
        # 计算两个时刻相机之间的相对变换
        delta_T = matrix3x4_matmul(matrix3x4_inv(vggt_gt_pose_w[i]), close_pcd_pose)
        # 计算当前图像时刻相机到雷达的变换
        T_cami_lidar= matrix3x4_matmul(delta_T, T_cam30_lidar)  # T_cam(img_t)_lidar(t)
        # 计算第一帧相机到当前雷达的变换
        T_cam0_lidar = matrix3x4_matmul(vggt_gt_pose[i], T_cami_lidar)
        
        # tmp_pcd = load_pts(close_pcd_file)

        if 1:
            pcd_np = read_pcd_binary(close_pcd_file)   # (N,5): x y z intensity r
            # print(f"成功读取intensity信息: {close_pcd_file}")

        points = pcd_np[:, :3]          # (N,3)
        intens = pcd_np[:, 3].astype(np.float32)

        # 归一化
        i_min = intens.min()
        i_max = intens.max()
        rng = i_max - i_min
        if rng < 1e-6:
            v = np.zeros_like(intens)
        else:
            v = (intens - i_min) / rng   # 0~1

        if custom_lut is not None:
            colors = map_intensity_to_colors(v, custom_lut)  # (N,3) RGB 已归一化
        else:
            gray = (v * 255).astype(np.uint8).reshape(-1, 1)   # (N,1)
            color_bgr = cv2.applyColorMap(gray, cv2.COLORMAP_JET).reshape(-1, 3)  # BGR
            colors = color_bgr[:, ::-1].astype(np.float32) / 255.0  # 转RGB

        tmp_pcd = o3d.geometry.PointCloud()
        tmp_pcd.points = o3d.utility.Vector3dVector(points)
        tmp_pcd.colors = o3d.utility.Vector3dVector(colors)
        # # print(f"成功读取intensity信息: {close_pcd_file}")
        # o3d.io.write_point_cloud("test.ply", tmp_pcd)
        # import ipdb;ipdb.set_trace()
        # # 根据文件格式选择读取方法
        # if pcd_format == "pts":
        #     # 使用load_pts函数读取包含intensity的二进制文件
        #     try:
        #         tmp_pcd = load_pts(close_pcd_file)
        #         print(f"成功读取intensity信息: {close_pcd_file}")
        #     except Exception as e:
        #         print(f"警告：无法读取intensity信息 ({e})，使用默认方法读取 {close_pcd_file}")
        #         tmp_pcd = o3d.io.read_point_cloud(close_pcd_file)
        # else:
        #     # 使用标准方法读取PCD文件
        #     tmp_pcd = o3d.io.read_point_cloud(close_pcd_file)
        #     print(f"读取标准PCD文件: {close_pcd_file}")
        
        # 将点云数据转换为numpy数组
        points = np.array(tmp_pcd.points)   # nx3
        # 将点云转换到相机坐标系下
        points_cam = (T_cami_lidar[:, :3] @ points.T).T+  T_cami_lidar[:, 3]
        # 构造保存路径
        save_path = img_pcd_file + "/"+ str(img_t)
        # 保存转换后的点云
        np.save(save_path, points_cam)
        
        # 构造4x4的变换矩阵
        transform_matrxi = np.identity(4)
        # 设置旋转部分
        transform_matrxi[:3,:3] = T_cam0_lidar[:3, :3]
        # 设置平移部分
        transform_matrxi[:3, 3] = T_cam0_lidar[:3, 3]
        # 对点云进行变换
        tmp_pcd.transform(transform_matrxi)
        # 将变换后的点云添加到GT点云中
        gt_pcd = gt_pcd + tmp_pcd

    down_sample_gt_pcd = gt_pcd.voxel_down_sample(0.2)
    # 注释掉原来的uniform颜色设置，保持intensity着色
    # down_sample_gt_pcd.paint_uniform_color([1, 0, 0])
    
    gt_abcd, gt_groud_pcd, gt_no_ground_pcd = segment_ground(down_sample_gt_pcd,
                                                    distance_threshold=0.1,
                                                    ransac_n=3,num_iterations=5000)
    print(f"gt_Plane equation: {gt_abcd[0]:.2f}x + {gt_abcd[1]:.2f}y + {gt_abcd[2]:.2f}z + {gt_abcd[3]:.2f} = 0")
    normal_gt = np.array(gt_abcd[:3])
    
    # 为地面和非地面点云设置不同的颜色，但保持intensity信息
    if len(gt_groud_pcd.colors) == 0:
        gt_groud_pcd.paint_uniform_color([1.0, 0, 0])
    if len(gt_no_ground_pcd.colors) == 0:
        gt_no_ground_pcd.paint_uniform_color([0, 1, 0])

   

    # 获得每一帧图像vggt_点云 并对齐
    print("get VGGT point cloud and extract ground points...")
    vggt_pcd = o3d.geometry.PointCloud()
    # vggt_points = np.load(vggt_points_file)
    vggt_points_pcd = o3d.io.read_point_cloud(vggt_points_file)
    vggt_points = np.array(vggt_points_pcd.points)
    scale_vggt_points = np.transpose(S*np.matmul(R,vggt_points.T)+T)
    # print(scale_vggt_points.shape)
    vggt_pcd.points = o3d.utility.Vector3dVector(scale_vggt_points)
    vggt_pcd.colors = vggt_points_pcd.colors
    o3d.io.write_point_cloud("vggt_points.ply", vggt_pcd)
    o3d.io.write_point_cloud("gt_pcd_images_1725782004699999905.ply", gt_pcd)
    down_sample_vggt_pcd = vggt_pcd.voxel_down_sample(0.2)
    down_sample_vggt_pcd.paint_uniform_color([0, 0, 1])

    abcd, groud_pcd, no_ground_pcd = segment_ground(down_sample_vggt_pcd,
                                                    distance_threshold=0.1,
                                                    ransac_n=3,num_iterations=5000)
    print(f"vggt_Plane equation: {abcd[0]:.2f}x + {abcd[1]:.2f}y + {abcd[2]:.2f}z + {abcd[3]:.2f} = 0")
    vggt_normal = np.array(abcd[:3])
    print(vggt_normal)
    groud_pcd.paint_uniform_color([0, 0, 1])
   
    no_ground_pcd.paint_uniform_color([1, 0, 1])

    cos_theta = (vggt_normal.T @ normal_gt) / \
        (np.linalg.norm(vggt_normal) * np.linalg.norm(normal_gt))
    print("vggt_and_gt normal angle: ", 180/math.pi *math.acos(cos_theta))
    

    # 创建可视化窗口
    print("visualization...")
    vis = o3d.visualization.Visualizer()
    vis.create_window()

    # 添加点云到可视化窗口
    if DISPLAY_GROUD:
        vis.add_geometry(groud_pcd)
        vis.add_geometry(no_ground_pcd)
        vis.add_geometry(gt_groud_pcd)
        vis.add_geometry(gt_no_ground_pcd)

    vis.add_geometry(down_sample_gt_pcd)
    vis.add_geometry(down_sample_vggt_pcd)

    # 获取渲染选项并设置点大小
    render_option = vis.get_render_option()
    render_option.point_size = 2.0

    # 运行可视化
    vis.run()
    vis.destroy_window()
    
    # o3d.io.write_point_cloud("images_1725782004699999905.pcd", gt_pcd)

if __name__ == "__main__":
    main()
