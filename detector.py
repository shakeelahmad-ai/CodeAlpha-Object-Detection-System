from ultralytics import YOLO
import cv2
from PIL import Image
import numpy as np


class ObjectDetector:

    def __init__(self, model_name):
        self.model = YOLO(model_name)

  
    # Image Detection

    def detect_image(self, image, confidence):

        results = self.model(
            image,
            conf=confidence
        )

        annotated = results[0].plot()

        boxes = results[0].boxes

        total_objects = len(boxes)

        detected_classes = []

        avg_confidence = 0

        if total_objects > 0:

            confidences = boxes.conf.cpu().numpy()

            avg_confidence = confidences.mean() * 100

            detected_classes = [
                self.model.names[int(cls)]
                for cls in boxes.cls.cpu().numpy()
            ]

        return {
            "image": annotated,
            "results": results,
            "total": total_objects,
            "classes": detected_classes,
            "average": avg_confidence
        }


 # Video Detection
    
    def detect_video(self, video_path, confidence):

        cap = cv2.VideoCapture(video_path)

        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)

        output_path = "outputs/videos/detected_video.mp4"

        writer = cv2.VideoWriter(
            output_path,
            cv2.VideoWriter_fourcc(*"mp4v"),
            fps,
            (width, height)
        )

        while True:

            success, frame = cap.read()

            if not success:
                break

            results = self.model(
                frame,
                conf=confidence
            )

            annotated = results[0].plot()

            writer.write(annotated)

        cap.release()
        writer.release()

        return output_path