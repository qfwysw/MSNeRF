import argparse
import ast
import json
import os

import cv2
import numpy as np
import open3d as o3d


def main():
    parser = argparse.ArgumentParser(description="Project point cloud to eval images and remove points hitting black pixels.")
    parser.add_argument("--render_dir", type=str, required=True, help="Path to the directory containing images/eval.txt/ply")
    parser.add_argument("--data_dir", type=str, required=True, help="Path containing transforms.json")
    parser.add_argument("--shrink", type=int, default=20,
                        help="Shrink black region by eroding the black mask. Unit: pixels. 0 means no shrink.")
    parser.add_argument("--save_mask", action="store_true", help="Save black-mask visualization images.")
    args = parser.parse_args()

    # Paths
    base_dir = args.render_dir
    eval_txt_path = os.path.join(base_dir, "eval.txt")
    ply_path = os.path.join(base_dir, "point_cloud_max.ply")
    json_path = os.path.join(args.data_dir, "transforms.json")

    img_dir = base_dir
    output_dir = os.path.join(base_dir, "projection")
    os.makedirs(output_dir, exist_ok=True)

    # Read eval.txt (a Python list in text)
    with open(eval_txt_path, "r") as f:
        image_list = ast.literal_eval(f.read())

    # Load point cloud
    cloud_o3d = o3d.io.read_point_cloud(ply_path)
    cloud = np.asarray(cloud_o3d.points)  # (N,3)
    colors = np.asarray(cloud_o3d.colors)  # (N,3) float in [0,1]
    colors_u8 = (colors * 255).astype(np.uint8)

    # Read camera params
    with open(json_path, "r") as f:
        data = json.load(f)

    fl_x = data["fl_x"]
    fl_y = data["fl_y"]
    cx = data["cx"]
    cy = data["cy"]
    w = int(data["w"])
    h = int(data["h"])
    dist = [data["k1"], data["k2"], data["p1"], data["p2"], data.get("k3", 0.0)]

    camera_matrix = np.array([[fl_x, 0, cx],
                              [0, fl_y, cy],
                              [0, 0, 1]], dtype=np.float64)
    dist_coeffs = np.array(dist, dtype=np.float64)

    # Valid mask for all points (keep=True)
    valid_mask = np.ones(len(cloud), dtype=bool)

    for idx, image_path in enumerate(image_list):
        image_name = f"eval_img_{idx:04d}.png"
        demoid = img_dir.split("/")[-1]

        # Your custom path (kept as-is)
        full_image_path = os.path.join(
            "/home/qf/program/biye/nerf_construction/MSNeRF_final/outputs/"
            f"rice_1_30000_ablation_deblur/{demoid}nerfacto_30000_fraction",
            image_name
        )

        oimage = cv2.imread(full_image_path)
        if oimage is None:
            print(f"图像未找到: {full_image_path}")
            continue

        height, width = oimage.shape[:2]

        # If width=2560, split and take right 1280; if width=1280, keep
        if width == 2560:
            image = oimage[:, 1280:]
        elif width == 1280:
            image = oimage
        else:
            # Fallback: keep original but warn
            image = oimage
            print(f"警告: 图像宽度为 {width}，未按 2560/1280 规则处理: {full_image_path}")

        file_name = os.path.basename(image_path)

        # Find corresponding frame in transforms.json
        frame_data = None
        for frame in data["frames"]:
            if file_name in frame["file_path"]:
                frame_data = frame
                break

        if frame_data is None:
            print(f"未在 transforms.json 中找到对应的 transform_matrix: {file_name}")
            continue

        ex_matrix = np.array(frame_data["transform_matrix"], dtype=np.float64)
        ex_matrix[:3, 1:3] *= -1  # flip Y,Z
        ex_matrix = np.linalg.inv(ex_matrix)

        rotation_matrix = ex_matrix[:3, :3]
        translation_vector = ex_matrix[:3, 3]
        rvec, _ = cv2.Rodrigues(rotation_matrix)
        tvec = translation_vector

        # Project points
        projected_points, _ = cv2.projectPoints(cloud, rvec, tvec, camera_matrix, dist_coeffs)
        x = projected_points[:, 0, 0]
        y = projected_points[:, 0, 1]

        in_image_mask = (x >= 0) & (x < w) & (y >= 0) & (y < h)
        indices = np.where(in_image_mask)[0]
        x_int = x[in_image_mask].astype(np.int32)
        y_int = y[in_image_mask].astype(np.int32)


        # === Build black mask and SHRINK it (erode) ===
        # Note: OpenCV image is BGR, but equality to [0,0,0] is still correct for "pure black".
        black_mask = np.all(image == [0, 0, 0], axis=2).astype(np.uint8)  # 0/1

        if args.shrink > 0:
            k = 2 * args.shrink + 1
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
            black_mask = cv2.erode(black_mask, kernel, iterations=1)

        if True:
            mask_vis_path = os.path.join(output_dir, f"blackmask_shrink_{idx:04d}.png")
            cv2.imwrite(mask_vis_path, (black_mask * 255).astype(np.uint8))

        # Draw projected points for visualization
        # 创建彩色图像：蓝色背景(0位置)，白色区域(1位置)
        vis_image = np.zeros((h, w, 3), dtype=np.uint8)
        # 设置蓝色背景 (BGR格式，蓝色是[255,0,0])
        vis_image[black_mask == 0] = [255, 0, 0]  # 蓝色背景
        # 设置白色区域
        vis_image[black_mask == 1] = [255, 255, 255]  # 白色区域
        
        # 画红色点 (BGR格式，红色是[0,0,255])
        for xi, yi in zip(x_int, y_int):
            cv2.circle(vis_image, (xi, yi), radius=1, color=(0, 0, 255), thickness=-1)

        projection_output_path = os.path.join(output_dir, f"projected_{idx:04d}.png")
        cv2.imwrite(projection_output_path, vis_image)
        print(f"已保存投影图像: {projection_output_path}")

        # Lookup mask at projected pixels
        is_black = black_mask[y_int, x_int].astype(bool)

        black_indices = indices[is_black]
        valid_mask[black_indices] = False

        print(f"图像 {image_name} 中命中黑色区域(收缩后): {len(black_indices)} 个点")

    # Filter and save point cloud
    filtered_cloud = cloud[valid_mask]
    filtered_colors = colors_u8[valid_mask]

    filtered_pcd = o3d.geometry.PointCloud()
    filtered_pcd.points = o3d.utility.Vector3dVector(filtered_cloud)
    filtered_pcd.colors = o3d.utility.Vector3dVector(filtered_colors.astype(np.float32) / 255.0)

    filtered_ply_path = os.path.join(base_dir, "filtered_point_cloud.ply")
    o3d.io.write_point_cloud(filtered_ply_path, filtered_pcd)
    print(f"已保存去除黑色像素点后的点云: {filtered_ply_path}")


if __name__ == "__main__":
    main()