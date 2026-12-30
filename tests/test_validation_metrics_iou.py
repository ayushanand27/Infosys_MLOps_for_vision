'''
Copyright 2025-2026 Infosys Ltd.

Tests for IoU checks in calculate_validation_metrics (issue #6).
'''
import os
import sys
import types
from unittest.mock import MagicMock

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

# validation_pipeline imports torch and the YOLO patch inference module; they are not needed here
for name in ("torch", "torchvision", "torchvision.ops", "torchvision.ops.boxes", "module.patch_inference"):
    sys.modules.setdefault(name, MagicMock())

from module.validation_pipeline import IVAValidationPipeline


def _metrics(rows, **attrs):
    pipeline = types.SimpleNamespace(**attrs)
    return IVAValidationPipeline.calculate_validation_metrics(pipeline, rows)


def _row(iou, pred_class="car", image="img1.jpg"):
    return {"image_name": image, "bench_class": "car", "pred_class": pred_class, "iou_threshold": iou,
            "Pred-X": "10", "Pred-Y": "10"}


def test_same_class_with_low_iou_is_missed():
    # 3 ground truth cars, each paired with a badly placed car prediction
    metrics = _metrics([_row("10%"), _row("5%"), _row("0%")])
    assert metrics["true_positive"] == 0
    assert metrics["false_negative"] == 3


def test_same_class_with_enough_iou_is_correct():
    metrics = _metrics([_row("80%"), _row("50%"), _row("49%")])
    assert metrics["true_positive"] == 2
    assert metrics["false_negative"] == 1


def test_threshold_comes_from_the_pipeline():
    metrics = _metrics([_row("30%")], match_iou_threshold=0.25)
    assert metrics["true_positive"] == 1


def test_numeric_iou_values_are_read():
    metrics = _metrics([_row(0.7), _row(70), _row(float("nan"))])
    assert metrics["true_positive"] == 2
    assert metrics["false_negative"] == 1
