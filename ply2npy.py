ply_file = "./sample/result_K.ply"
save_file = "./sample/result_K.npy"
import open3d as o3d
import numpy as np
# 读取PLY文件
ply_data = o3d.io.read_point_cloud(ply_file)

# 将点云数据转换为numpy数组
points = np.asarray(ply_data.points)

# 保存为npy文件
np.save(save_file, points)
