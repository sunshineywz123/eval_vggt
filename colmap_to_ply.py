import numpy as np
import open3d as o3d
import argparse
import os
import struct


def read_points3D_binary(path_to_model_file):
    """
    读取COLMAP points3D.bin文件
    
    Args:
        path_to_model_file: points3D.bin文件路径
        
    Returns:
        points3D: 字典，包含所有3D点的信息
    """
    points3D = {}
    with open(path_to_model_file, "rb") as fid:
        try:
            # 读取点的数量 (使用小端序)
            num_points_data = fid.read(8)
            if len(num_points_data) < 8:
                print("错误: 文件太小，无法读取点的数量")
                return points3D
            
            num_points = struct.unpack("<Q", num_points_data)[0]  # 小端序
            print(f"文件中包含 {num_points} 个3D点")
            
            for i in range(num_points):
                # 尝试读取点的基本属性 (使用小端序)
                try:
                    point_line_data = fid.read(43)  # POINT3D_ID, XYZ, RGB, ERROR
                    if len(point_line_data) < 43:
                        print(f"警告: 在读取第 {i+1} 个点时数据不足")
                        break
                    
                    binary_point_line_properties = struct.unpack("<QdddBBBd", point_line_data)
                    point3D_id = binary_point_line_properties[0]
                    xyz = np.array(binary_point_line_properties[1:4])
                    rgb = np.array(binary_point_line_properties[4:7])
                    error = binary_point_line_properties[7]
                    
                    # 读取track length (使用小端序)
                    track_length_data = fid.read(8)
                    if len(track_length_data) < 8:
                        print(f"警告: 无法读取第 {i+1} 个点的track length")
                        break
                    
                    track_length = struct.unpack("<Q", track_length_data)[0]
                    
                    # 读取track elements (使用小端序)
                    track_elem_bytes = 8 * track_length
                    track_data = fid.read(track_elem_bytes)
                    if len(track_data) < track_elem_bytes:
                        print(f"警告: 无法读取第 {i+1} 个点的完整track数据")
                        # 尝试读取部分数据
                        partial_length = len(track_data) // 8
                        if partial_length > 0:
                            track_elems = struct.unpack("<" + "ii" * partial_length, track_data[:partial_length*8])
                        else:
                            track_elems = ()
                    else:
                        track_elems = struct.unpack("<" + "ii" * track_length, track_data)
                    
                    points3D[point3D_id] = {
                        'xyz': xyz,
                        'rgb': rgb,
                        'error': error,
                        'track_length': track_length,
                        'track_elems': track_elems
                    }
                    
                    # 每1000个点输出一次进度
                    if (i + 1) % 1000 == 0:
                        print(f"已读取 {i + 1}/{num_points} 个点")
                    
                except struct.error as e:
                    print(f"读取第 {i+1} 个点时出现结构错误: {e}")
                    break
                except Exception as e:
                    print(f"读取第 {i+1} 个点时出现未知错误: {e}")
                    break
                    
        except struct.error as e:
            print(f"读取文件头时出现错误: {e}")
        except Exception as e:
            print(f"读取文件时出现未知错误: {e}")
    
    print(f"成功读取 {len(points3D)} 个3D点")
    return points3D


def colmap_to_ply(colmap_path, output_path):
    """
    将COLMAP格式的点云转换为PLY格式
    
    Args:
        colmap_path: COLMAP模型文件夹路径，包含cameras.bin, images.bin, points3D.bin
        output_path: 输出的PLY文件路径
    """
    try:
        # 构建points3D.bin文件路径
        points3D_file = os.path.join(colmap_path, "points3D.bin")
        
        if not os.path.exists(points3D_file):
            print(f"错误: 找不到文件 {points3D_file}")
            return False
        
        # 读取COLMAP 3D点
        print(f"正在读取COLMAP 3D点: {points3D_file}")
        points3D = read_points3D_binary(points3D_file)
        
        print(f"找到 {len(points3D)} 个3D点")
        
        if len(points3D) == 0:
            print("错误: 没有找到3D点")
            return False
        
        # 提取点的坐标和颜色
        points = []
        colors = []
        
        for point_id, point_data in points3D.items():
            # 获取3D坐标
            xyz = point_data['xyz']
            points.append(xyz)
            
            # 获取颜色 (RGB值需要归一化到0-1)
            rgb = point_data['rgb'] / 255.0
            colors.append(rgb)
        
        # 转换为numpy数组
        points = np.array(points)
        colors = np.array(colors)
        
        # 创建Open3D点云对象
        pcd = o3d.geometry.PointCloud()
        pcd.points = o3d.utility.Vector3dVector(points)
        pcd.colors = o3d.utility.Vector3dVector(colors)
        
        # 保存为PLY格式
        print(f"正在保存PLY文件: {output_path}")
        success = o3d.io.write_point_cloud(output_path, pcd)
        
        if success:
            print(f"成功转换! 点云包含 {len(points)} 个点")
            print(f"输出文件: {output_path}")
            return True
        else:
            print("保存PLY文件失败")
            return False
            
    except Exception as e:
        print(f"转换过程中出现错误: {e}")
        return False


def main():
    parser = argparse.ArgumentParser(description="将COLMAP格式的点云转换为PLY格式")
    parser.add_argument(
        "--colmap_path", 
        type=str, 
        default="./colmap", 
        help="COLMAP模型文件夹路径 (包含cameras.bin, images.bin, points3D.bin)"
    )
    parser.add_argument(
        "--output", 
        type=str, 
        default="colmap_points.ply", 
        help="输出的PLY文件路径"
    )
    
    args = parser.parse_args()
    
    # 检查输入路径
    if not os.path.exists(args.colmap_path):
        print(f"错误: COLMAP路径不存在: {args.colmap_path}")
        return
    
    # 检查必要的文件
    required_files = ["cameras.bin", "images.bin", "points3D.bin"]
    for file in required_files:
        file_path = os.path.join(args.colmap_path, file)
        if not os.path.exists(file_path):
            print(f"错误: 找不到必要的文件: {file_path}")
            return
    
    # 执行转换
    success = colmap_to_ply(args.colmap_path, args.output)
    
    if success:
        print("转换完成!")
    else:
        print("转换失败!")


if __name__ == "__main__":
    main()
