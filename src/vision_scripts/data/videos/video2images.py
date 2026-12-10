import cv2
import os

def mp4_to_images_opencv(
    video_path: str, 
    output_dir: str, 
    target_fps: int
) -> None:
    """
    使用 OpenCV 将视频转换为图片
    
    :param video_path: 视频文件路径 (str)
    :param output_dir: 图片保存目录 (str)
    :param target_fps: 期望的抽帧率，即每秒提取几张图片 (float)
    """
    # 1. 确保输出目录存在
    os.makedirs(output_dir, exist_ok=True)
    
    # 2. 打开视频
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"无法打开视频文件: {video_path}")
    
    # 3. 获取视频原始帧率
    video_fps = cap.get(cv2.CAP_PROP_FPS)
    if video_fps <= 0:
        raise ValueError("无法获取视频帧率，可能视频格式不支持或文件损坏")
        
    # 4. 计算抽帧间隔
    # 例如：视频30fps，期望1fps，则每30帧提取1帧
    frame_interval = max(1, int(round(video_fps / target_fps)))
    
    frame_count = 0
    saved_count = 0
    
    print(f"开始转换... 视频原始帧率: {video_fps}, 抽帧间隔: 每 {frame_interval} 帧提取一次")
    
    # 5. 循环读取并保存
    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        # 判断是否达到抽帧间隔
        if frame_count % frame_interval == 0:
            # 生成图片文件名 (使用 05d 补零，保证文件名按顺序排列)
            img_name = os.path.join(output_dir, f"frame_{saved_count:05d}.jpg")
            cv2.imwrite(img_name, frame)
            saved_count += 1
            
        frame_count += 1
        
    cap.release()
    print(f"✅ 转换完成！共提取 {saved_count} 张图片，保存至: {output_dir}")

# ================= 使用示例 =================
# if __name__ == "__main__":
#     video_file = "input.mp4"       # 替换为你的视频路径
#     output_folder = "./output_images" # 替换为你的输出文件夹
    
#     # 每秒提取 1 张图片
#     mp4_to_images_opencv(video_file, output_folder, target_fps=1.0)