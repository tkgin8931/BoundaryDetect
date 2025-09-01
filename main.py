import cv2
import tensorflow as tf

class ProcessFrame:
    def __init__(self, videoPath):
        self.videoPath = videoPath
        self.cap = cv2.VideoCapture(videoPath)
        if not self.cap.isOpened():
            raise FileNotFoundError(f"ビデオが見つかりません: {videoPath}")

    def getEdges(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blur, 50, 150)
        return edges

    def getContours(self, edges):
        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        return contours

    def draw(self, frame, contours):
        cv2.drawContours(frame, contours, -1, (0, 255, 0), 2)

    def release(self):
        self.cap.release()

import tensorflow_hub as hub

class BoundaryDetector:
    def __init__(self):
        self.detector = hub.load("https://tfhub.dev/tensorflow/ssd_mobilenet_v2/2")

    def Detect(self, frame):
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        img_resized = tf.image.resize(frame_rgb, (320, 320))
        img_resized = tf.cast(img_resized, tf.uint8)
        img_tensor = tf.convert_to_tensor(img_resized, dtype=tf.uint8)[tf.newaxis, ...]
        result = self.detector(img_tensor)
        return result

    def DrawResult(self, result, frame):
        boxes = result['detection_boxes'][0].numpy()
        scores = result['detection_scores'][0].numpy()
        height, width, _ = frame.shape
        for box, score in zip(boxes, scores):
            if score < 0.5:
                continue
            y1, x1, y2, x2 = box
            x1, y1, x2, y2 = int(x1 * width), int(y1 * height), int(x2 * width), int(y2 * height)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 0, 0), 2)

        cv2.imshow('Detected', frame)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

if __name__ == "__main__":
    video_path = "IMG_0893.MOV"
    pf = ProcessFrame(video_path)
    bd = BoundaryDetector()
    while True:
        ret, frame = pf.cap.read()
        if not ret:
            break
        edges = pf.getEdges(frame)
        contours = pf.getContours(edges)
        pf.draw(frame, contours)
        result = bd.Detect(frame)
        bd.DrawResult(result, frame)
    pf.release()

