from pathlib import Path
import os
from PIL import Image
from tqdm import tqdm


def tinyperson2yolo(dir):
    """Convert Tinyperson annotations to YOLO format."""
    # 创建labels目录
    labels_dir = dir.parent / "labels"
    labels_dir.mkdir(parents=True, exist_ok=True)

    # 获取对应的annotations目录
    annotations_dir = dir.parent / "annotations"

    pbar = tqdm(list(annotations_dir.glob("*.txt")), desc=f"Converting {dir}")
    for f in pbar:
        # 获取对应图片路径
        img_path = dir / f.with_suffix(".jpg").name
        try:
            img_size = Image.open(img_path).size
        except Exception as e:
            print(f"Error opening image {img_path}: {e}")
            continue

        # 读取标注文件
        lines = []
        with open(f, encoding="utf-8") as file:
            for row in [x.split(",") for x in file.read().strip().splitlines()]:
                # 假设Tinyperson只有一个类别"person"，ID为0
                cls = 0  # 直接设为0，不做减1操作

                # 转换边界框格式
                box = convert_box(img_size, tuple(map(int, row[:4])))
                lines.append(f"{cls} {' '.join(f'{x:.6f}' for x in box)}\n")

        # 写入YOLO格式标签文件
        label_file = labels_dir / f.name
        with open(label_file, "w", encoding="utf-8") as fl:
            fl.writelines(lines)


def convert_box(size, box):
    """Convert bounding box to YOLO xywh format."""
    dw = 1.0 / size[0]
    dh = 1.0 / size[1]
    return (box[0] + box[2] / 2) * dw, (box[1] + box[3] / 2) * dh, box[2] * dw, box[3] * dh


# 主程序
if __name__ == "__main__":
    dir = Path('D:/myLab/datasets/Tinyperson')

    # 转换训练集、验证集和测试集
    for d in ['train', 'val', 'test']:
        images_dir = dir / f'Tinyperson-{d}' / 'images'
        tinyperson2yolo(images_dir)
