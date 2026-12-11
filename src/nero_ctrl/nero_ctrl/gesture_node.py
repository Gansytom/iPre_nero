#!/usr/bin/env python3
"""Recognises hand gestures from a webcam and publishes them on `gesture` (String).

After publishing, the hand has to leave the image (and the arm has to finish) before
another gesture is accepted.

Needs mediapipe and onnxruntime, which ROS does not ship: run it with the interpreter
of a virtual environment (see requirements-gestures.txt and gesture.launch.py).
"""
import time

import cv2
import mediapipe as mp
import numpy as np
import rclpy
from mediapipe.tasks.python import BaseOptions, vision
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSProfile, DurabilityPolicy
from std_msgs.msg import Bool, String

from nero_ctrl.gesture_classifier import GestureClassifier

BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10),
         (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (17, 18),
         (18, 19), (19, 20), (0, 17)]


HAND_COLORS = ((255, 160, 60), (80, 220, 80))   # left, right


def assign_slots(hands, labels):
    """Slot of each detected hand: 0 for the person's left hand, 1 for the right one.
    MediaPipe's handedness is right for a mirrored image, which is what we feed it. If
    both hands get the same label, the one further left in the image is the left hand."""
    slots = [0 if label == 'Left' else 1 for label in labels]
    if len(hands) == 2 and slots[0] == slots[1]:
        slots = [0, 1] if hands[0][0, 0] <= hands[1][0, 0] else [1, 0]
    return slots


class GestureNode(Node):
    def __init__(self):
        super().__init__('gesture_node')
        self.declare_parameter('model_path', '')
        self.declare_parameter('hand_model_path', '')
        self.declare_parameter('camera', 0)
        self.declare_parameter('show_window', True)
        self.declare_parameter('threshold', 0.9)
        self.declare_parameter('stable_frames', 8)
        self.declare_parameter('rearm_seconds', 1.0)   # without a hand
        p = lambda name: self.get_parameter(name).value
        self.show = bool(p('show_window'))
        self.rearm_seconds = float(p('rearm_seconds'))

        self.classifier = GestureClassifier(p('model_path'), float(p('threshold')),
                                            int(p('stable_frames')))
        if 'none' not in self.classifier.classes:
            self.get_logger().warn(
                'The model has no "none" class: any hand in view can be taken for a '
                'gesture. Keep your hands out of the image unless you mean it, and '
                'retrain with a "none" class.')
        self.landmarker = vision.HandLandmarker.create_from_options(
            vision.HandLandmarkerOptions(
                base_options=BaseOptions(model_asset_path=p('hand_model_path')),
                running_mode=vision.RunningMode.VIDEO, num_hands=2))
        self.cap = cv2.VideoCapture(int(p('camera')))
        if not self.cap.isOpened():
            raise RuntimeError(f'Could not open camera {p("camera")}')

        self.busy = True          # until the motion node says the arm is ready
        self.armed = False
        self.last_hand = time.monotonic()
        self.last_ms = -1
        latched = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.publisher = self.create_publisher(String, 'gesture', 10)
        self.create_subscription(Bool, 'gesture_busy', self.on_busy, latched)
        self.get_logger().info(f'Gestures: {self.classifier.classes}')

    def on_busy(self, msg):
        self.busy = msg.data
        if msg.data:
            self.armed = False

    def detect(self, frame, now):
        """Landmarks (2, 21, 3) in units of image height and found (2,): slot 0 is the
        person's left hand, slot 1 the right one."""
        self.last_ms = max(self.last_ms + 1, int(now * 1000))
        image = mp.Image(image_format=mp.ImageFormat.SRGB,
                         data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        result = self.landmarker.detect_for_video(image, self.last_ms)
        points = np.zeros((2, 21, 3), np.float32)
        found = np.zeros(2, bool)
        if not result.hand_landmarks:
            return points, found
        h, w = frame.shape[:2]
        scale = np.array([w / h, 1.0, w / h], np.float32)
        hands = [np.array([[q.x, q.y, q.z] for q in hand], np.float32) * scale
                 for hand in result.hand_landmarks]
        labels = [c[0].category_name for c in result.handedness]
        for hand, slot in zip(hands, assign_slots(hands, labels)):
            points[slot], found[slot] = hand, True
        return points, found

    def process_frame(self):
        ok, frame = self.cap.read()
        if not ok:
            raise RuntimeError('Could not read from the camera')
        frame = cv2.flip(frame, 1)   # the model was trained on mirrored images
        now = time.monotonic()
        points, found = self.detect(frame, now)

        if found.any():
            self.last_hand = now
        if not self.armed:
            self.classifier.reset()
            if not self.busy and now - self.last_hand >= self.rearm_seconds:
                self.armed = True
            label, prob = ('arm busy' if self.busy else 'remove hand'), 0.0
        else:
            label, prob, confirmed = self.classifier.update(points, found, now)
            if confirmed:
                self.publisher.publish(String(data=label))
                self.get_logger().info(f'Detected "{label}" ({prob:.2f})')
                self.armed = False

        if self.show:
            self.draw(frame, points, found, label, prob)

    def draw(self, frame, points, found, label, prob):
        for hand in np.flatnonzero(found):
            pixels = (points[hand, :, :2] * frame.shape[0]).astype(int)
            for a, b in BONES:
                cv2.line(frame, tuple(pixels[a].tolist()), tuple(pixels[b].tolist()),
                         HAND_COLORS[hand], 2)
        text = f'{label} ({prob:.2f})' if prob else label
        cv2.putText(frame, text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9,
                    (0, 255, 0) if self.armed else (0, 165, 255), 2)
        cv2.imshow('gestures', frame)
        cv2.waitKey(1)


def main(args=None):
    rclpy.init(args=args)
    node = GestureNode()
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.0)
            node.process_frame()   # paced by the camera
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.cap.release()
        cv2.destroyAllWindows()


if __name__ == '__main__':
    main()
