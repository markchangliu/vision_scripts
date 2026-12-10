import cv2
import os
import glob
import re

def natural_sort_key(s):
    """
    自然排序辅助函数：解决 frame_2.jpg 排在 frame_10.jpg 前面的问题。
    将字符串中的数字部分提取出来转换为整数进行比较。
    """
    return [int(text) if text.isdigit() else text.lower()
            for text in re.split(r'(\d+)', str(s))]

def images_to_video(
    image_dir: str, 
    output_path: str, 
    fps: int, 
    img_ext: str
) -> None:
    """
    将文件夹中的图片序列合成为视频
    
    :param image_dir: 图片所在文件夹路径 (str)
    :param output_path: 输出视频文件路径 (str), 例如 'output.mp4'
    :param fps: 视频帧率 (int/float)
    :param img_ext: 需要合成的图片后缀名 (str)
    """
    # 1. 获取所有图片路径
    search_pattern = os.path.join(image_dir, f'*{img_ext}')
    image_paths = glob.glob(search_pattern)
    
    if not image_paths:
        raise ValueError(f"在目录 {image_dir} 中未找到后缀为 {img_ext} 的图片")
        
    # 2. 对图片路径进行自然排序
    image_paths.sort(key=natural_sort_key)
    print(f"找到 {len(image_paths)} 张图片，开始合成视频...")
    
    # 3. 读取第一张图片获取基准尺寸 (宽, 高)
    first_img = cv2.imread(image_paths[0])
    if first_img is None:
        raise ValueError(f"无法读取图片，请检查路径: {image_paths[0]}")
    height, width = first_img.shape[:2]
    
    # 4. 根据输出后缀选择合适的视频编码 (FourCC)
    ext = os.path.splitext(output_path)[1].lower()
    if ext == '.mp4':
        # mp4v 兼容性最好；如果在 Mac 上无法播放，可尝试改为 'avc1' 或 'H264'
        fourcc = cv2.VideoWriter_fourcc(*'mp4v') 
    elif ext == '.avi':
        fourcc = cv2.VideoWriter_fourcc(*'XVID')
    else:
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        if not output_path.lower().endswith(('.mp4', '.avi')):
            output_path += '.mp4' # 默认补全后缀
            
    # 5. 初始化 VideoWriter
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    
    if not out.isOpened():
        raise RuntimeError("VideoWriter 初始化失败，请检查输出路径权限或编码格式是否被支持。")
        
    # 6. 逐帧读取并写入
    for img_path in image_paths:
        frame = cv2.imread(img_path)
        if frame is None:
            print(f"⚠️ 警告：跳过无法读取的损坏图片 {img_path}")
            continue
            
        # 鲁棒性处理：如果图片尺寸与第一张不一致，自动缩放
        if frame.shape[1] != width or frame.shape[0] != height:
            frame = cv2.resize(frame, (width, height))
            
        out.write(frame)
        
    # 7. 释放资源
    out.release()
    cv2.destroyAllWindows() # 清理可能残留的窗口
    print(f"✅ 视频合成完成！保存至: {output_path}")


# ================= 使用示例 =================
# if __name__ == "__main__":
#     # 替换为你的图片文件夹路径
#     input_folder = "./output_images" 
    
#     # 替换为你想要的输出视频路径
#     output_video = "final_video.mp4" 
    
#     # 假设图片是 1fps 提取的，这里设置 fps=1 可以让视频保持原速；
#     # 如果想让视频快进（比如变成 30fps 的正常播放速度），就设置 fps=30
#     images_to_video(input_folder, output_video, fps=30, img_ext='.jpg')