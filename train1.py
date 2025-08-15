import argparse
from ultralytics import YOLO


def main(opt):
    # 从命令行参数中获取配置文件的路径
    yaml = opt.cfg

    # 🔥 修复：显式指定任务类型为 'detect'
    model = YOLO(model=yaml, task="detect")  # 直接加载 yaml 文件进行训练

    # 打印模型的信息
    model.info()

    # 开始训练模型，传入训练数据和参数
    results = model.train(
        data='dataTiny.yaml',  # 训练使用的数据配置文件
        epochs=300,  # 训练的轮数
        imgsz=640,  # 输入图像的大小
        workers=8,  # 数据加载的工作进程数
        batch=8,  # 训练的批次大小
        amp=True,  # 是否启用自动混合精度训练
        device='0',  # 0：单卡 1：多卡
    )


def parse_opt(known=False):
    parser = argparse.ArgumentParser()
    parser.add_argument('--cfg', type=str, default='improve_model/5.yaml', help='initial weights path')
    parser.add_argument('--weights', type=str, default='', help='')
    opt = parser.parse_known_args()[0] if known else parser.parse_args()
    return opt


if __name__ == "__main__":
    opt = parse_opt()
    main(opt)