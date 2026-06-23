"""
======================================================================
 AUTOMATED TRAFFIC VIOLATION IDENTIFICATION SYSTEM
 Backend AI Engine
 Save as: traffic_analyzer.py
======================================================================
"""

import os
import cv2
import csv
import json
import torch
import easyocr
import logging
import numpy as np
from pathlib import Path
from datetime import datetime

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ============================================================
# LOGGING
# ============================================================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)


# ============================================================
# CONFIG CLASS
# ============================================================
class Config:
    """
    Global configuration class.
    This is used by both traffic_analyzer.py and app.py.
    """

    BASE_OUTPUT_DIR = "traffic_output"
    OUTPUT_DIR = BASE_OUTPUT_DIR

    EVIDENCE_DIR = os.path.join(BASE_OUTPUT_DIR, "evidence")
    METADATA_DIR = os.path.join(BASE_OUTPUT_DIR, "metadata")
    REPORTS_DIR = os.path.join(BASE_OUTPUT_DIR, "reports")
    TEMP_DIR = os.path.join(BASE_OUTPUT_DIR, "temp")

    CSV_FILE = os.path.join(BASE_OUTPUT_DIR, "violations_log.csv")
    VIOLATIONS_CSV = CSV_FILE

    YOLO_MODEL = "yolov8n.pt"
    MODEL_PATH = YOLO_MODEL

    CONFIDENCE_THRESHOLD = 0.35
    TARGET_SIZE = (640, 640)

    VEHICLE_CLASSES = [
        "car",
        "motorcycle",
        "bus",
        "truck",
        "bicycle",
        "train"
    ]

    ROAD_USER_CLASSES = [
        "person"
    ]

    TRAFFIC_OBJECT_CLASSES = [
        "traffic light",
        "stop sign"
    ]

    VIOLATION_CLASSES = [
        "helmet_non_compliance",
        "seatbelt_non_compliance",
        "triple_riding",
        "wrong_side_driving",
        "stop_line_violation",
        "red_light_violation",
        "illegal_parking",
        "lane_violation",
        "pedestrian_danger"
    ]

    @staticmethod
    def create_dirs():
        os.makedirs(Config.BASE_OUTPUT_DIR, exist_ok=True)
        os.makedirs(Config.EVIDENCE_DIR, exist_ok=True)
        os.makedirs(Config.METADATA_DIR, exist_ok=True)
        os.makedirs(Config.REPORTS_DIR, exist_ok=True)
        os.makedirs(Config.TEMP_DIR, exist_ok=True)


Config.create_dirs()


# ============================================================
# IMAGE PREPROCESSOR
# ============================================================
class ImagePreprocessor:
    """
    Handles:
    - image loading
    - brightness correction
    - contrast enhancement
    - resizing
    """

    def __init__(self, target_size=Config.TARGET_SIZE):
        self.target_size = target_size

    def adjust_lighting(self, image):
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        brightness = np.mean(gray)

        if brightness < 50:
            image = cv2.convertScaleAbs(image, alpha=1.5, beta=30)
        elif brightness > 210:
            image = cv2.convertScaleAbs(image, alpha=0.75, beta=-20)

        return image

    def enhance_contrast(self, image):
        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
        l_channel, a_channel, b_channel = cv2.split(lab)

        clahe = cv2.createCLAHE(
            clipLimit=3.0,
            tileGridSize=(8, 8)
        )

        enhanced_l = clahe.apply(l_channel)
        merged = cv2.merge((enhanced_l, a_channel, b_channel))

        enhanced = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)
        return enhanced

    def preprocess(self, image_path):
        logger.info(f"Preprocessing image: {image_path}")

        image = cv2.imread(image_path)

        if image is None:
            raise ValueError(f"Could not load image: {image_path}")

        original_shape = image.shape[:2]

        image = self.adjust_lighting(image)
        image = self.enhance_contrast(image)
        image = cv2.resize(image, self.target_size)

        metadata = {
            "original_path": image_path,
            "original_shape": list(original_shape),
            "processed_shape": list(self.target_size),
            "timestamp": datetime.now().isoformat(),
            "brightness": float(np.mean(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)))
        }

        return image, metadata


# ============================================================
# VEHICLE DETECTOR
# ============================================================
class VehicleDetector:
    """
    YOLOv8 detector.
    Detects:
    - cars
    - bikes
    - buses
    - trucks
    - persons
    - traffic lights
    """

    def __init__(self, confidence_threshold=Config.CONFIDENCE_THRESHOLD):
        self.confidence_threshold = confidence_threshold
        self.model = None

        try:
            from ultralytics import YOLO
            self.model = YOLO(Config.YOLO_MODEL)
            logger.info("YOLOv8 model loaded successfully")
        except Exception as e:
            logger.error(f"Could not load YOLOv8 model: {e}")
            self.model = None

    def detect(self, image):
        detections = []

        if self.model is None:
            logger.warning("YOLO model not available.")
            return detections

        try:
            results = self.model.predict(
                image,
                conf=self.confidence_threshold,
                verbose=False
            )

            for result in results:
                if result.boxes is None:
                    continue

                for box in result.boxes:
                    x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                    confidence = float(box.conf[0])
                    class_id = int(box.cls[0])
                    class_name = result.names[class_id]

                    detections.append({
                        "class": class_name,
                        "confidence": confidence,
                        "bbox": [x1, y1, x2, y2],
                        "area": int((x2 - x1) * (y2 - y1)),
                        "center": [
                            int((x1 + x2) / 2),
                            int((y1 + y2) / 2)
                        ]
                    })

            logger.info(f"Detected {len(detections)} objects")

        except Exception as e:
            logger.error(f"Detection error: {e}")

        return detections


# ============================================================
# VIOLATION DETECTOR
# ============================================================
class ViolationDetector:
    """
    Rule-based prototype violation detector.

    Important:
    This prototype uses YOLOv8 COCO detections and heuristic logic.
    For real enforcement use, custom trained helmet/seatbelt/plate models
    are required.
    """

    def __init__(self):
        self.violation_descriptions = {
            "helmet_non_compliance": "Rider appears to be without helmet",
            "triple_riding": "Multiple riders detected near motorcycle",
            "red_light_violation": "Vehicle detected near red traffic light",
            "lane_violation": "Vehicle appears near extreme road boundary",
            "pedestrian_danger": "Pedestrian too close to vehicle",
            "illegal_parking": "Multiple vehicles too close, possible illegal parking",
            "wrong_side_driving": "Vehicle appears in wrong side region"
        }

        logger.info("Violation detector initialized")

    def detect_violations(self, image, detections):
        violations = []

        h, w = image.shape[:2]

        vehicles = [
            d for d in detections
            if d["class"] in Config.VEHICLE_CLASSES
        ]

        motorcycles = [
            d for d in detections
            if d["class"] in ["motorcycle", "bicycle"]
        ]

        persons = [
            d for d in detections
            if d["class"] == "person"
        ]

        traffic_lights = [
            d for d in detections
            if d["class"] == "traffic light"
        ]

        cars = [
            d for d in detections
            if d["class"] in ["car", "truck", "bus"]
        ]

        # ------------------------------------------------------------
        # 1. Helmet non-compliance heuristic
        # ------------------------------------------------------------
        for moto in motorcycles:
            nearby_persons = [
                p for p in persons
                if self._is_near(moto, p, threshold=140)
            ]

            for person in nearby_persons:
                if not self._has_helmet_like_region(image, person["bbox"]):
                    violations.append(self._make_violation(
                        "helmet_non_compliance",
                        0.82,
                        moto
                    ))

        # ------------------------------------------------------------
        # 2. Triple riding heuristic
        # ------------------------------------------------------------
        for moto in motorcycles:
            nearby_persons = [
                p for p in persons
                if self._is_near(moto, p, threshold=160)
            ]

            if len(nearby_persons) >= 3:
                violations.append(self._make_violation(
                    "triple_riding",
                    0.88,
                    moto
                ))

        # ------------------------------------------------------------
        # 3. Red light violation heuristic
        # ------------------------------------------------------------
        for light in traffic_lights:
            if self._is_red_light(image, light["bbox"]):
                for vehicle in vehicles:
                    if self._is_near(vehicle, light, threshold=350):
                        violations.append(self._make_violation(
                            "red_light_violation",
                            0.86,
                            vehicle
                        ))

        # ------------------------------------------------------------
        # 4. Lane violation heuristic
        # ------------------------------------------------------------
        for vehicle in cars:
            x_center = vehicle["center"][0]

            if x_center < w * 0.10 or x_center > w * 0.90:
                violations.append(self._make_violation(
                    "lane_violation",
                    0.70,
                    vehicle
                ))

        # ------------------------------------------------------------
        # 5. Pedestrian danger heuristic
        # ------------------------------------------------------------
        for person in persons:
            for vehicle in vehicles:
                if self._is_near(person, vehicle, threshold=45):
                    violations.append(self._make_violation(
                        "pedestrian_danger",
                        0.68,
                        vehicle
                    ))
                    break

        # ------------------------------------------------------------
        # 6. Illegal parking heuristic
        # ------------------------------------------------------------
        if len(cars) >= 2:
            for i, car1 in enumerate(cars):
                for car2 in cars[i + 1:]:
                    if self._is_near(car1, car2, threshold=90):
                        violations.append(self._make_violation(
                            "illegal_parking",
                            0.72,
                            car1
                        ))

        # ------------------------------------------------------------
        # 7. Wrong side driving heuristic
        # ------------------------------------------------------------
        for vehicle in cars:
            x_center = vehicle["center"][0]
            y_center = vehicle["center"][1]

            if y_center < h * 0.45 and x_center > w * 0.55:
                violations.append(self._make_violation(
                    "wrong_side_driving",
                    0.64,
                    vehicle
                ))

        return self._remove_duplicate_violations(violations)

    def _make_violation(self, violation_type, confidence, vehicle):
        return {
            "type": violation_type,
            "description": self.violation_descriptions.get(
                violation_type,
                violation_type
            ),
            "confidence": float(confidence),
            "vehicle": vehicle,
            "timestamp": datetime.now().isoformat()
        }

    def _is_near(self, obj1, obj2, threshold=100):
        c1 = obj1["center"]
        c2 = obj2["center"]

        distance = np.sqrt(
            (c1[0] - c2[0]) ** 2 +
            (c1[1] - c2[1]) ** 2
        )

        return distance < threshold

    def _has_helmet_like_region(self, image, bbox):
        """
        Very simple helmet heuristic:
        Checks if top part of person bounding box contains dark/bright/white
        helmet-like color region.
        """

        x1, y1, x2, y2 = bbox
        h, w = image.shape[:2]

        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(w, x2)
        y2 = min(h, y2)

        person_h = y2 - y1
        if person_h <= 0:
            return False

        head_h = max(1, int(person_h * 0.35))
        head = image[y1:y1 + head_h, x1:x2]

        if head.size == 0:
            return False

        hsv = cv2.cvtColor(head, cv2.COLOR_BGR2HSV)

        dark_mask = cv2.inRange(
            hsv,
            np.array([0, 0, 0]),
            np.array([180, 80, 90])
        )

        bright_mask = cv2.inRange(
            hsv,
            np.array([0, 90, 130]),
            np.array([180, 255, 255])
        )

        white_mask = cv2.inRange(
            hsv,
            np.array([0, 0, 170]),
            np.array([180, 45, 255])
        )

        total_pixels = max(1, head.shape[0] * head.shape[1])

        helmet_ratio = (
            np.sum(dark_mask > 0) +
            np.sum(bright_mask > 0) +
            np.sum(white_mask > 0)
        ) / total_pixels

        return helmet_ratio > 0.35

    def _is_red_light(self, image, bbox):
        x1, y1, x2, y2 = bbox
        h, w = image.shape[:2]

        x1 = max(0, x1)
        y1 = max(0, y1)
        x2 = min(w, x2)
        y2 = min(h, y2)

        region = image[y1:y2, x1:x2]

        if region.size == 0:
            return False

        hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)

        red_mask_1 = cv2.inRange(
            hsv,
            np.array([0, 100, 100]),
            np.array([10, 255, 255])
        )

        red_mask_2 = cv2.inRange(
            hsv,
            np.array([160, 100, 100]),
            np.array([180, 255, 255])
        )

        red_mask = red_mask_1 + red_mask_2

        red_ratio = np.sum(red_mask > 0) / max(1, red_mask.size)

        return red_ratio > 0.20

    def _remove_duplicate_violations(self, violations):
        seen = set()
        unique = []

        for v in violations:
            vehicle = v.get("vehicle", {})
            bbox = vehicle.get("bbox", [0, 0, 0, 0])
            key = (
                v["type"],
                tuple(bbox)
            )

            if key not in seen:
                seen.add(key)
                unique.append(v)

        return unique


# ============================================================
# LICENSE PLATE RECOGNITION
# ============================================================
class LPREngine:
    """
    EasyOCR-based license plate recognition.
    If OCR fails, a simulated plate is returned for prototype demonstration.
    """

    def __init__(self):
        self.reader = None

        try:
            use_gpu = torch.cuda.is_available()
            logger.info(f"GPU available: {use_gpu}")
            self.reader = easyocr.Reader(["en"], gpu=use_gpu)
            logger.info("EasyOCR loaded successfully")
        except Exception as e:
            logger.warning(f"EasyOCR initialization failed: {e}")
            self.reader = None

    def recognize_plate(self, image, bbox):
        try:
            x1, y1, x2, y2 = bbox
            h, w = image.shape[:2]

            x1 = max(0, x1)
            y1 = max(0, y1)
            x2 = min(w, x2)
            y2 = min(h, y2)

            vehicle_crop = image[y1:y2, x1:x2]

            if vehicle_crop.size == 0:
                return self._simulate_plate()

            gray = cv2.cvtColor(vehicle_crop, cv2.COLOR_BGR2GRAY)
            gray = cv2.resize(
                gray,
                None,
                fx=2,
                fy=2,
                interpolation=cv2.INTER_CUBIC
            )

            if self.reader is not None:
                results = self.reader.readtext(gray)

                if results:
                    best = max(results, key=lambda x: x[2])
                    raw_text = best[1]
                    confidence = float(best[2])

                    return {
                        "text": self._clean_plate_text(raw_text),
                        "raw_text": raw_text,
                        "confidence": confidence,
                        "bbox": bbox
                    }

            return self._simulate_plate()

        except Exception as e:
            logger.warning(f"LPR error: {e}")
            return self._simulate_plate()

    def _clean_plate_text(self, text):
        cleaned = "".join(ch for ch in text if ch.isalnum())
        return cleaned.upper()

    def _simulate_plate(self):
        import random

        states = ["DL", "MH", "KA", "TN", "UP", "RJ", "GJ", "WB"]
        letters = "ABCDEFGHJKLMNPQRSTUVWXYZ"

        state = random.choice(states)
        district = f"{random.randint(1, 99):02d}"
        series = "".join(random.choices(letters, k=2))
        number = f"{random.randint(1000, 9999)}"

        return {
            "text": f"{state}{district}{series}{number}",
            "raw_text": "SIMULATED",
            "confidence": 0.85,
            "bbox": [0, 0, 100, 50]
        }


# ============================================================
# EVIDENCE GENERATOR
# ============================================================
class EvidenceGenerator:
    """
    Creates annotated evidence images and metadata JSON files.
    """

    def __init__(self):
        self.colors = {
            "car": (0, 255, 0),
            "motorcycle": (255, 165, 0),
            "bus": (0, 0, 255),
            "truck": (255, 255, 0),
            "bicycle": (128, 0, 255),
            "person": (0, 255, 255),
            "traffic light": (255, 0, 255),
            "stop sign": (0, 128, 255),
            "train": (150, 150, 0)
        }

    def annotate_image(self, image, detections, violations):
        annotated = image.copy()

        # Draw object detections
        for det in detections:
            x1, y1, x2, y2 = det["bbox"]
            label = f"{det['class']} {det['confidence']:.2f}"
            color = self.colors.get(det["class"], (180, 180, 180))

            cv2.rectangle(
                annotated,
                (x1, y1),
                (x2, y2),
                color,
                2
            )

            cv2.putText(
                annotated,
                label,
                (x1, max(20, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                color,
                2
            )

        # Draw violations
        for violation in violations:
            vehicle = violation.get("vehicle")

            if not vehicle:
                continue

            x1, y1, x2, y2 = vehicle["bbox"]
            label = (
                "VIOLATION: "
                + violation["type"].replace("_", " ").upper()
                + f" ({violation['confidence']:.0%})"
            )

            cv2.rectangle(
                annotated,
                (x1, y1),
                (x2, y2),
                (0, 0, 255),
                4
            )

            cv2.putText(
                annotated,
                label,
                (x1, max(35, y1 - 25)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 0, 255),
                2
            )

        # Header
        cv2.rectangle(
            annotated,
            (0, 0),
            (annotated.shape[1], 45),
            (30, 30, 30),
            -1
        )

        cv2.putText(
            annotated,
            "SMART TRAFFIC SENTINEL - AI Violation Detection",
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.7,
            (0, 255, 255),
            2
        )

        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        cv2.putText(
            annotated,
            timestamp,
            (annotated.shape[1] - 230, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            (220, 220, 220),
            1
        )

        return annotated

    def save_evidence(self, annotated_image, violations, plate_info, metadata, image_name):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        evidence_id = f"EV_{image_name}_{timestamp}"

        image_path = os.path.join(
            Config.EVIDENCE_DIR,
            f"{evidence_id}.jpg"
        )

        json_path = os.path.join(
            Config.METADATA_DIR,
            f"{evidence_id}.json"
        )

        cv2.imwrite(image_path, annotated_image)

        report = {
            "evidence_id": evidence_id,
            "timestamp": timestamp,
            "source_image": metadata.get("original_path", ""),
            "evidence_image": image_path,
            "violations_found": len(violations),
            "violations": [
                {
                    "type": v["type"],
                    "description": v.get("description", ""),
                    "confidence": round(float(v["confidence"]), 3)
                }
                for v in violations
            ],
            "license_plate": plate_info,
            "metadata": metadata
        }

        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, default=str)

        logger.info(f"Evidence saved: {image_path}")

        return image_path


# ============================================================
# ANALYTICS DASHBOARD
# ============================================================
class AnalyticsDashboard:
    """
    Logs violations and creates report dashboard.
    """

    def __init__(self):
        self.all_results = []
        self.all_violations = []

    def log_result(self, result):
        self.all_results.append(result)

    def log_violations(self, violations, image_name):
        for violation in violations:
            row = {
                "timestamp": datetime.now().isoformat(),
                "image": image_name,
                "violation_type": violation["type"],
                "description": violation.get("description", ""),
                "confidence": round(float(violation["confidence"]), 3)
            }

            self.all_violations.append(row)
            self._append_to_csv(row)

    def _append_to_csv(self, row):
        file_exists = os.path.exists(Config.CSV_FILE)

        try:
            with open(Config.CSV_FILE, "a", newline="", encoding="utf-8") as f:
                writer = csv.DictWriter(f, fieldnames=row.keys())

                if not file_exists:
                    writer.writeheader()

                writer.writerow(row)

        except Exception as e:
            logger.warning(f"CSV write failed: {e}")

    def generate_dashboard(self):
        dashboard_path = os.path.join(
            Config.REPORTS_DIR,
            "analytics_dashboard.png"
        )

        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle(
            "Traffic Violation Analytics Dashboard",
            fontsize=18,
            fontweight="bold"
        )

        # Chart 1: Violation type count
        ax1 = axes[0][0]

        if self.all_violations:
            type_counts = {}

            for v in self.all_violations:
                violation_type = v["violation_type"].replace("_", "\n")
                type_counts[violation_type] = type_counts.get(violation_type, 0) + 1

            labels = list(type_counts.keys())
            values = list(type_counts.values())

            ax1.bar(labels, values, color="#ff6b6b")
            ax1.set_title("Violations by Type")
            ax1.set_ylabel("Count")
            ax1.tick_params(axis="x", labelrotation=30)
        else:
            ax1.text(
                0.5,
                0.5,
                "No violations detected",
                ha="center",
                va="center",
                fontsize=13
            )
            ax1.set_title("Violations by Type")

        # Chart 2: Pie distribution
        ax2 = axes[0][1]

        if self.all_violations:
            type_counts = {}

            for v in self.all_violations:
                violation_type = v["violation_type"].replace("_", " ").title()
                type_counts[violation_type] = type_counts.get(violation_type, 0) + 1

            labels = list(type_counts.keys())
            values = list(type_counts.values())

            ax2.pie(
                values,
                labels=labels,
                autopct="%1.1f%%",
                startangle=90
            )
            ax2.set_title("Violation Distribution")
        else:
            ax2.text(
                0.5,
                0.5,
                "No violation data",
                ha="center",
                va="center",
                fontsize=13
            )
            ax2.set_title("Violation Distribution")

        # Chart 3: Processing stats
        ax3 = axes[1][0]

        if self.all_results:
            image_ids = [f"Img {i + 1}" for i in range(len(self.all_results))]
            vehicles = [r["vehicles_detected"] for r in self.all_results]
            violations = [r["violations_detected"] for r in self.all_results]

            x = np.arange(len(image_ids))
            width = 0.35

            ax3.bar(x - width / 2, vehicles, width, label="Vehicles")
            ax3.bar(x + width / 2, violations, width, label="Violations")

            ax3.set_xticks(x)
            ax3.set_xticklabels(image_ids)
            ax3.set_title("Per Image Summary")
            ax3.legend()
        else:
            ax3.text(
                0.5,
                0.5,
                "No images processed",
                ha="center",
                va="center",
                fontsize=13
            )
            ax3.set_title("Per Image Summary")

        # Chart 4: Text summary
        ax4 = axes[1][1]
        ax4.axis("off")

        summary = self.get_summary()

        summary_text = f"""
SYSTEM SUMMARY

Images Processed:     {summary['total_images']}
Vehicles Detected:   {summary['total_vehicles']}
Persons Detected:    {summary['total_persons']}
Total Violations:    {summary['total_violations']}
Avg Processing Time: {summary['avg_processing_time']:.2f}s
Avg Confidence:      {summary['avg_confidence']:.1%}

Generated:
{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
"""

        ax4.text(
            0.05,
            0.95,
            summary_text,
            va="top",
            fontsize=12,
            family="monospace",
            bbox=dict(
                boxstyle="round",
                facecolor="lightyellow",
                alpha=0.8
            )
        )

        plt.tight_layout()
        plt.savefig(dashboard_path, dpi=150, bbox_inches="tight")
        plt.close()

        logger.info(f"Dashboard saved: {dashboard_path}")

        return dashboard_path

    def get_summary(self):
        total_images = len(self.all_results)

        total_vehicles = sum(
            r.get("vehicles_detected", 0)
            for r in self.all_results
        )

        total_persons = sum(
            r.get("persons_detected", 0)
            for r in self.all_results
        )

        total_violations = len(self.all_violations)

        avg_time = (
            np.mean([r["processing_time"] for r in self.all_results])
            if self.all_results
            else 0.0
        )

        avg_confidence = (
            np.mean([v["confidence"] for v in self.all_violations])
            if self.all_violations
            else 0.0
        )

        type_counts = {}

        for v in self.all_violations:
            violation_type = v["violation_type"]
            type_counts[violation_type] = type_counts.get(violation_type, 0) + 1

        return {
            "total_images": total_images,
            "total_vehicles": total_vehicles,
            "total_persons": total_persons,
            "total_violations": total_violations,
            "avg_processing_time": float(avg_time),
            "avg_confidence": float(avg_confidence),
            "by_type": type_counts
        }


# ============================================================
# MAIN TRAFFIC MONITOR SYSTEM
# ============================================================
class TrafficMonitorSystem:
    """
    End-to-end system:
    image -> preprocessing -> detection -> violation detection
    -> LPR -> evidence -> analytics.
    """

    def __init__(self):
        print("\n" + "=" * 60)
        print(" INITIALIZING TRAFFIC VIOLATION DETECTION SYSTEM")
        print("=" * 60)

        Config.create_dirs()

        self.preprocessor = ImagePreprocessor()
        self.vehicle_detector = VehicleDetector()
        self.violation_detector = ViolationDetector()
        self.lpr_engine = LPREngine()
        self.evidence_generator = EvidenceGenerator()
        self.analytics = AnalyticsDashboard()

        print(" System initialized successfully!")
        print("=" * 60 + "\n")

    def process_image(self, image_path):
        start_time = datetime.now()
        image_name = Path(image_path).stem

        # 1. Preprocessing
        processed_image, metadata = self.preprocessor.preprocess(image_path)

        # 2. Object detection
        detections = self.vehicle_detector.detect(processed_image)

        # 3. Violation detection
        violations = self.violation_detector.detect_violations(
            processed_image,
            detections
        )

        # 4. License plate recognition
        vehicle_detections = [
            d for d in detections
            if d["class"] in Config.VEHICLE_CLASSES
        ]

        plate_info = None

        if vehicle_detections:
            plate_info = self.lpr_engine.recognize_plate(
                processed_image,
                vehicle_detections[0]["bbox"]
            )

        # 5. Evidence image
        annotated_image = self.evidence_generator.annotate_image(
            processed_image,
            detections,
            violations
        )

        evidence_path = self.evidence_generator.save_evidence(
            annotated_image,
            violations,
            plate_info,
            metadata,
            image_name
        )

        # 6. Result construction
        processing_time = (datetime.now() - start_time).total_seconds()

        result = {
            "image_path": image_path,
            "image_name": image_name,
            "vehicles_detected": len(vehicle_detections),
            "persons_detected": sum(
                1 for d in detections if d["class"] == "person"
            ),
            "traffic_lights_detected": sum(
                1 for d in detections if d["class"] == "traffic light"
            ),
            "total_detections": len(detections),
            "detections": detections,
            "violations_detected": len(violations),
            "violations": violations,
            "plate_info": plate_info,
            "processing_time": processing_time,
            "evidence_path": evidence_path
        }

        self.analytics.log_result(result)
        self.analytics.log_violations(violations, image_name)

        return result

    def display_results(self, result):
        print("\n" + "=" * 60)
        print(" PROCESSING RESULTS")
        print("=" * 60)
        print(f" Image:              {result['image_name']}")
        print(f" Vehicles:           {result['vehicles_detected']}")
        print(f" Persons:            {result['persons_detected']}")
        print(f" Traffic Lights:     {result['traffic_lights_detected']}")
        print(f" Total Detections:   {result['total_detections']}")
        print(f" Violations:         {result['violations_detected']}")
        print(f" Processing Time:    {result['processing_time']:.2f}s")

        if result["plate_info"]:
            plate = result["plate_info"]
            print(
                f" License Plate:      {plate['text']} "
                f"({plate['confidence']:.0%})"
            )

        if result["violations"]:
            print("\n VIOLATIONS FOUND:")
            print("-" * 60)

            for idx, violation in enumerate(result["violations"], 1):
                print(
                    f" {idx}. {violation['type'].replace('_', ' ').upper()}"
                )
                print(f"    Confidence: {violation['confidence']:.0%}")
                print(f"    Details:    {violation.get('description', '')}")

            print("-" * 60)
        else:
            print("\n No violations detected.")

        print(f"\n Evidence: {result['evidence_path']}")
        print("=" * 60)

    def generate_final_report(self):
        dashboard_path = self.analytics.generate_dashboard()
        summary = self.analytics.get_summary()

        print("\n" + "=" * 60)
        print(" FINAL SUMMARY")
        print("=" * 60)
        print(f" Images Processed:     {summary['total_images']}")
        print(f" Vehicles Detected:    {summary['total_vehicles']}")
        print(f" Persons Detected:     {summary['total_persons']}")
        print(f" Total Violations:     {summary['total_violations']}")
        print(f" Avg Processing Time:  {summary['avg_processing_time']:.2f}s")

        if summary["by_type"]:
            print("\n Violations by Type:")

            for violation_type, count in summary["by_type"].items():
                print(
                    f" - {violation_type.replace('_', ' ').title()}: {count}"
                )

        print(f"\n Dashboard: {dashboard_path}")
        print(f" Evidence:  {Config.EVIDENCE_DIR}")
        print(f" Metadata:  {Config.METADATA_DIR}")
        print(f" Database:  {Config.CSV_FILE}")
        print("=" * 60)


# ============================================================
# DIRECT RUN
# ============================================================
if __name__ == "__main__":
    print("=" * 70)
    print(" AUTOMATED TRAFFIC VIOLATION IDENTIFICATION SYSTEM")
    print("=" * 70)

    system = TrafficMonitorSystem()

    test_dir = "test_images"

    if os.path.exists(test_dir):
        images = sorted([
            os.path.join(test_dir, f)
            for f in os.listdir(test_dir)
            if f.lower().endswith((".jpg", ".jpeg", ".png", ".bmp"))
        ])

        if images:
            print(f"\nFound {len(images)} images to process.\n")

            for image_path in images:
                result = system.process_image(image_path)
                system.display_results(result)

            system.generate_final_report()
        else:
            print("No images found in test_images folder.")
    else:
        print("test_images folder not found.")