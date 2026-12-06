import os
import urllib.request
import numpy as np
from PIL import Image
import onnxruntime as ort

# 1. Download required files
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


# 2. Image preprocessing function (matching the homework specifications)
def prepare_image(image_path: str, target_size=(200, 200)) -> np.ndarray:
    with Image.open(image_path) as img:
        if img.mode != "RGB":
            img = img.convert("RGB")
        img = img.resize(target_size, Image.Resampling.BILINEAR)

    # Scale to [0, 1] and apply ImageNet normalization
    arr = np.array(img, dtype=np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    arr = (arr - mean) / std

    # Convert HWC -> CHW and add batch dimension -> (1, 3, 200, 200)
    arr = np.transpose(arr, (2, 0, 1))
    tensor = np.expand_dims(arr, axis=0)
    return tensor


# 3. Compute Question 3
tensor = prepare_image("sample.jpeg", target_size=(200, 200))
q3_value = float(tensor[0, 0, 0, 0])

# 4. Compute Question 4 (ONNX inference)
session = ort.InferenceSession("hair_classifier_v1.onnx", providers=["CPUExecutionProvider"])
input_name = session.get_inputs()[0].name
output_name = session.get_outputs()[0].name

outputs = session.run([output_name], {input_name: tensor})
q4_value = float(outputs[0][0][0])

# 5. Print results
print("\n" + "=" * 45)
print(f"Question 3 (tensor[0, 0, 0, 0]): {q3_value:.6f}  -> Rounded: {round(q3_value, 3)}")
print(f"Question 4 (Model output)      : {q4_value:.6f}  -> Rounded: {round(q4_value, 3)}")
print("=" * 45)