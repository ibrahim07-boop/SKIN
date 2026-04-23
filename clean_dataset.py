from PIL import Image
import os

dataset_path = "data/train"

for root, dirs, files in os.walk(dataset_path):
    for file in files:
        path = os.path.join(root, file)

        try:
            img = Image.open(path)
            img.verify()

        except Exception:
            print("❌ deleting broken file:", path)
            os.remove(path)

print("✅ Dataset cleaned successfully")