import warnings
warnings.filterwarnings('ignore')
from ultralytics import YOLO
 
if __name__ == '__main__':
    model = YOLO('runs/detect/train105/weights/best.pt')
    model.val(data='data.yaml',
                imgsz=640,
                batch=32,
                split='test',
                workers=8,
                device='0',
                )
 
