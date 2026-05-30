import os
dataset_path = "dataset/train"
classes = os.listdir(dataset_path)
print("Các lớp:", classes)
for cls in classes:
    path = os.path.join(dataset_path, cls)
    videos = os.listdir(path)
    print(cls, ":", len(videos), "videos")
