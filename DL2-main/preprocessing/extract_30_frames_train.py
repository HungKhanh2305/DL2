import cv2
import os
import numpy as np

dataset_path = "dataset/train"
output_path = "frames/train"

os.makedirs(output_path, exist_ok=True)

classes = os.listdir(dataset_path)

for cls in classes:

    class_path = os.path.join(dataset_path, cls)
    videos = os.listdir(class_path)

    for video in videos:

        video_path = os.path.join(class_path, video)

        cap = cv2.VideoCapture(video_path)

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        # chọn 30 frame cách đều
        frame_indices = np.linspace(0, total_frames-1, 30, dtype=int)

        video_name = video.split(".")[0]

        save_folder = os.path.join(output_path, cls, video_name)
        os.makedirs(save_folder, exist_ok=True)

        frame_id = 0
        current_frame = 0

        while True:

            ret, frame = cap.read()

            if not ret:
                break

            if current_frame in frame_indices:

                frame = cv2.resize(frame, (224,224))

                frame_name = f"{save_folder}/frame_{frame_id}.jpg"

                cv2.imwrite(frame_name, frame)

                frame_id += 1

            current_frame += 1

        cap.release()

        print(f"Done: {video}")

