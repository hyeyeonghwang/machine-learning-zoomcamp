import os
import urllib.request
import numpy as np
from PIL import Image
import onnxruntime as ort

# 1. 필요한 파일 다운로드
FILES = {
    "hair_classifier_v1.onnx": "https://github.com/alexeygrigorev/large-datasets/releases/download/hairstyle/hair_classifier_v1.onnx",
    "hair_classifier_v1.onnx.data": "https://github.com/alexeygrigorev/large-datasets/releases/download/hairstyle/hair_classifier_v1.onnx.data",
    "sample.jpeg": "https://habrastorage.org/webt/yf/_d/ok/yf_dokzqy3vcritme8ggnzqlvwa.jpeg",
}

for filename, url in FILES.items():
    if not os.path.exists(filename):
        print(f"Downloading {filename}...")
        urllib.request.urlretrieve(url, filename)
    else:
        print(f"{filename} already exists.")


# 2. 이미지 전처리 함수 (Homework 스펙 동일 적용)
def prepare_image(image_path: str, target_size=(200, 200)) -> np.ndarray:
    with Image.open(image_path) as img:
        if img.mode != "RGB":
            img = img.convert("RGB")
        img = img.resize(target_size, Image.Resampling.BILINEAR)

    # [0, 1] 스케일링 및 ImageNet 정규화
    arr = np.array(img, dtype=np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    arr = (arr - mean) / std

    # HWC -> CHW 변환 및 배치 차원 추가 -> (1, 3, 200, 200)
    arr = np.transpose(arr, (2, 0, 1))
    tensor = np.expand_dims(arr, axis=0)
    return tensor


# 3. Question 3 계산
tensor = prepare_image("sample.jpeg", target_size=(200, 200))
q3_value = float(tensor[0, 0, 0, 0])

# 4. Question 4 계산 (ONNX 추론)
session = ort.InferenceSession("hair_classifier_v1.onnx", providers=["CPUExecutionProvider"])
input_name = session.get_inputs()[0].name
output_name = session.get_outputs()[0].name

outputs = session.run([output_name], {input_name: tensor})
q4_value = float(outputs[0][0][0])

# 5. 결과 출력
print("\n" + "=" * 40)
print(f"Question 3 (tensor[0, 0, 0, 0]): {q3_value:.6f}  -> Round: {round(q3_value, 3)}")
print(f"Question 4 (Model output)      : {q4_value:.6f}  -> Round: {round(q4_value, 3)}")
print("=" * 40)