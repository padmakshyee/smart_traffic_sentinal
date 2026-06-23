"""
======================================================================
 METRICS EVALUATOR
 Save this file exactly as: metrics_evaluator.py
======================================================================

This file is used by app.py:

from metrics_evaluator import MetricsEvaluator

It provides prototype evaluation metrics:
- Accuracy
- Precision
- Recall
- F1-score
- mAP placeholder

Note:
Real mAP requires manually annotated ground-truth bounding boxes.
"""

import numpy as np


class MetricsEvaluator:
    """
    Basic metrics evaluator for the Traffic Violation Detection prototype.

    This is a prototype-compatible evaluator.
    It works with simple classification-style records:
        y_true = actual label
        y_pred = predicted label
        confidence = prediction confidence

    Example:
        evaluator = MetricsEvaluator()
        evaluator.add_record(y_true=1, y_pred=1, confidence=0.85)
        metrics = evaluator.get_metrics()
    """

    def __init__(self):
        self.records = []

    def add_record(self, y_true=None, y_pred=None, confidence=None):
        """
        Add one prediction record.

        Parameters:
            y_true: Ground truth label, usually 0 or 1
            y_pred: Predicted label, usually 0 or 1
            confidence: Prediction confidence score
        """

        self.records.append({
            "y_true": y_true,
            "y_pred": y_pred,
            "confidence": confidence
        })

    def accuracy(self):
        """
        Accuracy = correct predictions / total predictions
        """

        valid_records = [
            r for r in self.records
            if r["y_true"] is not None and r["y_pred"] is not None
        ]

        if not valid_records:
            return 0.0

        correct = sum(
            1 for r in valid_records
            if r["y_true"] == r["y_pred"]
        )

        return correct / len(valid_records)

    def precision(self):
        """
        Precision = TP / (TP + FP)
        """

        valid_records = [
            r for r in self.records
            if r["y_true"] is not None and r["y_pred"] is not None
        ]

        if not valid_records:
            return 0.0

        true_positive = sum(
            1 for r in valid_records
            if r["y_true"] == 1 and r["y_pred"] == 1
        )

        false_positive = sum(
            1 for r in valid_records
            if r["y_true"] == 0 and r["y_pred"] == 1
        )

        if true_positive + false_positive == 0:
            return 0.0

        return true_positive / (true_positive + false_positive)

    def recall(self):
        """
        Recall = TP / (TP + FN)
        """

        valid_records = [
            r for r in self.records
            if r["y_true"] is not None and r["y_pred"] is not None
        ]

        if not valid_records:
            return 0.0

        true_positive = sum(
            1 for r in valid_records
            if r["y_true"] == 1 and r["y_pred"] == 1
        )

        false_negative = sum(
            1 for r in valid_records
            if r["y_true"] == 1 and r["y_pred"] == 0
        )

        if true_positive + false_negative == 0:
            return 0.0

        return true_positive / (true_positive + false_negative)

    def f1_score(self):
        """
        F1-score = 2 * precision * recall / (precision + recall)
        """

        precision_value = self.precision()
        recall_value = self.recall()

        if precision_value + recall_value == 0:
            return 0.0

        return 2 * precision_value * recall_value / (
            precision_value + recall_value
        )

    def map_score(self):
        """
        Prototype mAP placeholder.

        Real mAP needs:
        - ground-truth bounding boxes
        - predicted bounding boxes
        - IoU thresholding
        - per-class AP calculation

        For this prototype, we return the mean confidence score.
        """

        confidences = [
            r["confidence"]
            for r in self.records
            if r["confidence"] is not None
        ]

        if not confidences:
            return 0.0

        return float(np.mean(confidences))

    def get_metrics(self):
        """
        Return all metrics as dictionary.
        """

        return {
            "Accuracy": self.accuracy(),
            "Precision": self.precision(),
            "Recall": self.recall(),
            "F1-score": self.f1_score(),
            "mAP": self.map_score()
        }

    def reset(self):
        """
        Clear all stored records.
        """

        self.records = []