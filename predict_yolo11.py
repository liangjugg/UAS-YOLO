import sys
import argparse
import os

# https://www.codewithgpu.com/u/iscyy

sys.path.append('/root/ultralytics/') # Path 以Autodl为例

from ultralytics import YOLO

def main(opt):
    yaml = opt.cfg
    model = YOLO(yaml) 

    model.info()


  #VisDrone  # 26 YOLOv11   #29 UB-YOLO    #87 UD-YOLO    #90 UD+SHSA    #120 UAS-YOLO
  #SARD      #127 UAS-YOLO  #128 YOLOv10   #60 YOLOv11   #172 UAS   #177  tiny-yolov11n     #176 tiny-UAS

    model = YOLO('./runs/detect/train175/weights/best.pt')
    model.predict('ultralytics/assets/T5.jpg', save=True, imgsz=640, conf=0.5)


def parse_opt(known=False):
    parser = argparse.ArgumentParser()
    parser.add_argument('--cfg', type=str, default= r'yolov8n.pt', help='initial weights path')
    parser.add_argument('--artifact_alias', type=str, default='latest', help='W&B: Version of dataset artifact to use')

    opt = parser.parse_known_args()[0] if known else parser.parse_args()
    return opt

if __name__ == "__main__":
    opt = parse_opt()
    main(opt)