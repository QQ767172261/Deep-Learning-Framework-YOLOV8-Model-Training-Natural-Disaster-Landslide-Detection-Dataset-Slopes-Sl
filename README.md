
深度学习框架YOLOV8模型训练 自然灾害滑坡检测数据集 山坡、边坡和护坡滑坡缺陷检测数据集 检测识别公路及其他场景下的山坡、边坡和护坡滑坡缺陷
@[toc]
以下文字及代码仅供参考学习使用。
山坡、边坡和护坡滑坡缺陷检测数据集

![---](https://i-blog.csdnimg.cn/direct/ca3e49039e794dd091bf2fa2d39f0523.jpeg)


### **滑坡缺陷检测数据集信息表**

| 项目 | 内容 |
|------|------|
| **数据集名称** | 山坡/边坡/护坡滑坡缺陷检测数据集 |
| **图像总数** | 5,000+ 张 |
| **场景类型** | 山坡、边坡、护坡等地形 |
| **环境条件** | 覆盖多种天气（晴天、雨天、雾天等）和光照条件（白天、黄昏、阴影等） |
| **图像内容** | 包含滑坡、裂缝、土体位移、塌方、松动岩土等典型滑坡特征 |
| **标注情况** | 所有图像均已进行高效、精确标注 |
| **标注格式** | 支持 YOLO 系列模型（通常为 YOLO 格式的 `.txt` 文件） |
| **适用任务** | 目标检测、滑坡识别、地质灾害监测 |
| **推荐模型** | YOLOv8、YOLOv5、YOLOv11 等目标检测模型 |
| **适用领域** | 地质灾害预警、智能巡检、智慧交通、基础设施安全监测 |

---
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/0036d002c87244a38beacb83eda72833.jpeg)

### **数据集特点**

| 特点 | 说明 |
|------|------|
| ✅ **多场景覆盖** | 涵盖山坡、人工边坡、护坡等多种地形类型 |
| ✅ **多环境适应性** | 包含不同天气与光照条件，提升模型鲁棒性 |
| ✅ **高质量标注** | 边界框标注精准，适合深度学习模型训练与测试 |
| ✅ **即拿即用** | 标注格式标准，可直接用于 YOLO 等主流框架训练 |
| ✅ **现实应用导向** | 面向实际地质灾害监测需求，具有较强落地价值 |

---

该数据集适用于滑坡智能识别系统的开发与研究，可广泛应用于自然资源、交通、水利、应急管理等领域。![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/070cf490cd7e4b3ea667b9158e8e8ec2.jpeg)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/fd2932f70f6d48db994a380e236bd227.jpeg)
 **山坡、边坡和护坡滑坡缺陷检测数据集** 非常具有实际应用价值，适用于地质灾害预警、智慧交通、基础设施安全监测等领域。

从 **环境搭建 → 数据准备 → 模型训练 → 推理评估** 全流程指导你使用 **YOLOv8** 实现：

以下文字及代码仅供参考学习使用。
✅ 滑坡区域检测（裂缝、塌陷、位移、泥石流前兆等）  
✅ 支持多地形（山坡、边坡、护坡）和复杂环境（光照、天气变化）  
✅ 提供完整代码：训练、推理、评估、主函数调用

---

## 🌄 一、数据集关键信息

| 项目 | 内容 |
|------|------|
| 图像数量 | 5000+ 张 |
| 场景类型 | 山坡、边坡、护坡 |
| 环境条件 | 不同天气（晴、雨、雾）、不同光照（白天、傍晚） |
| 标注方式 | 高效标注（推测为 `.txt` YOLO 或 `.xml` VOC 格式） |
| 缺陷类别 | 滑坡、裂缝、塌陷、松动岩体、积水区等（需确认具体类别） |
| 适用模型 | YOLOv8（推荐）、Faster R-CNN、DETR |

> ✅ 假设你的标注包含以下常见类别（可根据实际调整）：
```python
classes = ['landslide', 'crack', 'slope_failure', 'loose_rock', 'water_accumulation']
```

---

## 🧰 二、环境搭建（CUDA + Anaconda + Python + 依赖）

### 1. 检查 CUDA 驱动

```bash
nvidia-smi
```

- 确保显示 GPU 和驱动版本（如 535+）
- 推荐 CUDA 11.8 或 12.1

---

### 2. 安装 Anaconda

下载地址：[https://www.anaconda.com/products/distribution](https://www.anaconda.com/products/distribution)

---

### 3. 创建 Python 虚拟环境

```bash
# 创建环境
conda create -n landslide_detection python=3.9

# 激活环境
conda activate landslide_detection
```

---

### 4. 安装必要依赖

```bash
# 安装 PyTorch（CUDA 11.8 示例）
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# 安装 Ultralytics YOLOv8
pip install ultralytics

# 安装其他工具
pip install opencv-python numpy matplotlib lxml scikit-learn tqdm pillow
```

✅ 验证安装：

```python
import torch
print(torch.__version__)
print(torch.cuda.is_available())  # 应输出 True
```

---

## 📂 三、数据结构与格式统一

假设你的数据结构如下：

```
landslide_dataset/
├── images/
│   ├── img001.jpg
│   ├── img002.jpg
│   └── ...
├── labels_xml/      # Pascal VOC 格式 .xml
│   ├── img001.xml
│   └── ...
├── labels_yolo/     # YOLO 格式 .txt
│   ├── img001.txt
│   └── ...
```

### ✅ 目标：统一为 YOLO 格式 `.txt`

#### 转换脚本：`convert_xml_to_yolo.py`

```python
# convert_xml_to_yolo.py
import os
import xml.etree.ElementTree as ET
from pathlib import Path

# 类别定义（请根据你的实际标注修改）
classes = ['landslide', 'crack', 'slope_failure', 'loose_rock', 'water_accumulation']
class_to_id = {cls: idx for idx, cls in enumerate(classes)}

def convert_box(size, box):
    dw = 1. / size[0]
    dh = 1. / size[1]
    x = (box[0] + box[1]) / 2.0
    y = (box[2] + box[3]) / 2.0
    w = box[1] - box[0]
    h = box[3] - box[2]
    return x * dw, y * dh, w * dw, h * dh

def convert_annotation(xml_file, output_dir):
    try:
        tree = ET.parse(xml_file)
        root = tree.getroot()
        size = root.find('size')
        if size is None:
            return
        w = int(size.find('width').text)
        h = int(size.find('height').text)

        lines = []
        for obj in root.findall('object'):
            cls_name = obj.find('name').text.strip().lower()
            # 统一类别命名
            cls_name = cls_name.replace(' ', '_').replace('-', '_')
            if cls_name not in class_to_id:
                print(f"⚠️ 忽略类别: {cls_name}")
                continue

            bbox = obj.find('bndbox')
            xmin = float(bbox.find('xmin').text)
            ymin = float(bbox.find('ymin').text)
            xmax = float(bbox.find('xmax').text)
            ymax = float(bbox.find('ymax').text)
            bb = convert_box((w, h), (xmin, xmax, ymin, ymax))

            lines.append(f"{class_to_id[cls_name]} {' '.join(f'{x:.6f}' for x in bb)}")

        # 保存为 .txt
        txt_file = Path(output_dir) / (Path(xml_file).stem + '.txt')
        with open(txt_file, 'w') as f:
            f.write('\n'.join(lines))
    except Exception as e:
        print(f"❌ 处理 {xml_file} 失败: {e}")

# 路径配置（请根据实际路径修改）
xml_dir = "landslide_dataset/labels_xml"
output_dir = "landslide_dataset/labels"

os.makedirs(output_dir, exist_ok=True)

for xml_file in Path(xml_dir).glob("*.xml"):
    convert_annotation(xml_file, output_dir)

print("✅ 所有 XML 已转换为 YOLO 格式！")
```

---

## 🔁 四、划分训练/验证/测试集

```python
# split_dataset.py
import os
from sklearn.model_selection import train_test_split
from glob import glob

all_images = glob("landslide_dataset/images/*.jpg")
image_names = [os.path.basename(img) for img in all_images]

train_names, test_names = train_test_split(image_names, test_size=0.2, random_state=42)
val_names, test_names = train_test_split(test_names, test_size=0.5, random_state=42)

def write_list(names, path):
    with open(path, 'w') as f:
        f.write('\n'.join(names))

write_list(train_names, "landslide_dataset/train.txt")
write_list(val_names, "landslide_dataset/val.txt")
write_list(test_names, "landslide_dataset/test.txt")

print("✅ 数据集划分完成：train/val/test")
```

---

## 📄 五、创建 `data.yaml`

```yaml
# landslide.yaml
train: landslide_dataset/train.txt
val: landslide_dataset/val.txt
test: landslide_dataset/test.txt

nc: 5
names: ['landslide', 'crack', 'slope_failure', 'loose_rock', 'water_accumulation']
```

---

## 🚀 六、训练代码（`train.py`）

```python
# train.py
from ultralytics import YOLO

def train_model():
    # 加载预训练模型（推荐使用 yolov8m 或 yolov8l）
    model = YOLO('yolov8m.pt')

    # 开始训练
    results = model.train(
        data='landslide.yaml',
        epochs=150,
        imgsz=640,           # 可尝试 1280 提升小目标检测
        batch=16,            # 根据 GPU 显存调整
        name='landslide_detect',
        project='runs/landslide',
        device=0,            # 使用 GPU
        workers=4,
        optimizer='AdamW',
        lr0=0.001,
        patience=20,         # 早停
        augment=True,        # 启用 Mosaic、HSV、MixUp 增强
        close_mosaic=15,     # 最后15轮关闭 Mosaic
        cache='disk',        # 缓存图像加速训练
        single_cls=False     # 多类别
    )
    print("✅ 训练完成！")
    return results

if __name__ == "__main__":
    train_model()
```

> 📌 模型保存路径：`runs/landslide/landslide_detect/weights/best.pt`

---

## 🔍 七、推理与预测代码（`infer.py`）

```python
# infer.py
from ultralytics import YOLO
import cv2

def predict_image(model_path, image_path, conf=0.4):
    model = YOLO(model_path)
    results = model(image_path, conf=conf)

    for r in results:
        im_array = r.plot()
        im = cv2.cvtColor(im_array, cv2.COLOR_RGB2BGR)
        cv2.imshow('Landslide Detection', im)
        cv2.waitKey(0)
        cv2.imwrite('result.jpg', im)
    return results

if __name__ == "__main__":
    predict_image(
        model_path='runs/landslide/landslide_detect/weights/best.pt',
        image_path='test.jpg'
    )
```

---

## 📊 八、评估代码（`evaluate.py`）

```python
# evaluate.py
from ultralytics import YOLO

def evaluate_model():
    model = YOLO('runs/landslide/landslide_detect/weights/best.pt')

    metrics = model.val(
        data='landslide.yaml',
        split='val',
        batch=16,
        imgsz=640,
        device=0,
        save_json=True,
        conf=0.001
    )

    print(f"mAP@50: {metrics.box.map50:.4f}")
    print(f"mAP@50-95: {metrics.box.map:.4f}")
    print(f"Precision: {metrics.box.p:.4f}")
    print(f"Recall: {metrics.box.r:.4f}")

    return metrics

if __name__ == "__main__":
    evaluate_model()
```

---![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/ce454e7c7aca47ffbaba193ab29798dc.jpeg)


## 🏁 九、主函数整合（`main.py`）

```python
# main.py
def main():
    print("🚀 山坡滑坡缺陷检测系统启动...")

    # 可选：转换数据
    # os.system("python convert_xml_to_yolo.py")

    # 划分数据集
    os.system("python split_dataset.py")

    # 训练
    os.system("python train.py")

    # 评估
    os.system("python evaluate.py")

    # 推理示例
    os.system("python infer.py")

    print("✅ 全流程完成！")

if __name__ == "__main__":
    main()
```

---

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/28643b15eb7e4ead953492ac90e3591e.jpeg)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/cc464dc23daa482c8b2cc107b3f6c27a.png)
111
