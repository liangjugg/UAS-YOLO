import pandas as pd
import matplotlib.pyplot as plt

# 读取 CSV 文件
data = pd.read_csv('runs/detect/train4/results.csv')  #替换成训练结果的csv路径

# 获取'metrics/mAP_0.5'列的数据
#-----暂时注释----mAP_05_data = data['metrics/mAP50(B)']
train_box_loss = data['train/box_loss']
train_cls_loss = data['train/cls_loss']
train_dfl_loss = data['train/dfl_loss']

 # mAP_05_data = data['     metrics/mAP_0.5']

# 绘制曲线
#-----暂时注释-----plt.plot(mAP_05_data, label='Model-1', color='red', linewidth=1)
plt.plot(train_box_loss, label='train_box_loss', color='red', linewidth=1)
plt.plot(train_cls_loss, label='train_cls_loss', color='yellow', linewidth=1)
plt.plot(train_dfl_loss, label='train_dfl_loss', color='green', linewidth=1)
# 添加图例
plt.legend(loc='lower right')

# 添加标题和坐标轴标签
plt.xlabel('Epoch')
#-----暂时注释-----plt.ylabel('mAP_0.5(%)')
plt.ylabel('loss')
#-----暂时注释-----plt.title('mAP_0.5 Curve')
plt.title('train_box/cls/dfl_loss')

# 网格线
plt.grid(True)

# 保存图像到同目录下
#-----暂时注释---- plt.savefig('mAP_05_curve.png')
plt.savefig('loss_curve.png')
# plt.show()
