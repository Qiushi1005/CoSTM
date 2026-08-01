"""Canonical CoSTM N=3/N=5/N=7 model-set definitions."""

from __future__ import annotations

from dataclasses import dataclass

from .catalog import ModelCatalog


@dataclass(frozen=True)
class ModelSetEntry:
    display_name: str
    model_id: str
    role: str


_DISPLAY_MODEL_IDS = {
    3: (
        ("R50", "resnet50_bs4"),
        ("R101", "resnet101_bs4"),
        ("MV2", "mobilenet_v2_bs4"),
    ),
    5: (
        ("R50", "resnet50_bs4"),
        ("R101", "resnet101_bs4"),
        ("MV2", "mobilenet_v2_bs4"),
        ("BERT", "bert_base_qa_bs4_seq384"),
        ("D121", "densenet121_bs4"),
    ),
    7: (
        ("R50", "resnet50_bs4"),
        ("R101", "resnet101_bs4"),
        ("MV2", "mobilenet_v2_bs4"),
        ("BERT", "bert_base_qa_bs4_seq384"),
        ("D121", "densenet121_bs4"),
        ("VGG16", "vgg16_bs4"),
        ("YOLOv5s", "yolov5s_bs4_640"),
    ),
}


def model_set(size: int) -> tuple[ModelSetEntry, ...]:
    """Return the native runtime order, with ResNet-50 last as HP."""

    try:
        display = _DISPLAY_MODEL_IDS[size]
    except KeyError as error:
        raise ValueError("canonical model-set size must be one of 3, 5, or 7") from error
    by_id = {model_id: name for name, model_id in display}
    runtime_ids = (
        "mobilenet_v2_bs4",
        "resnet101_bs4",
        "bert_base_qa_bs4_seq384",
        "densenet121_bs4",
        "vgg16_bs4",
        "yolov5s_bs4_640",
        "resnet50_bs4",
    )
    selected = tuple(model_id for model_id in runtime_ids if model_id in by_id)
    return tuple(
        ModelSetEntry(
            by_id[model_id],
            model_id,
            "HP" if model_id == "resnet50_bs4" else "BE",
        )
        for model_id in selected
    )


def display_model_set(size: int) -> tuple[ModelSetEntry, ...]:
    try:
        display = _DISPLAY_MODEL_IDS[size]
    except KeyError as error:
        raise ValueError("canonical model-set size must be one of 3, 5, or 7") from error
    return tuple(
        ModelSetEntry(name, model_id, "HP" if model_id == "resnet50_bs4" else "BE")
        for name, model_id in display
    )


def validate_model_set(
    size: int,
    model_ids: tuple[str, ...],
    roles: tuple[str, ...],
    catalog: ModelCatalog,
) -> None:
    expected = model_set(size)
    if model_ids != tuple(row.model_id for row in expected):
        raise ValueError(f"N={size} bindings differ from the canonical model set")
    if roles != tuple(row.role for row in expected):
        raise ValueError(f"N={size} bindings differ from the canonical role order")
    for row in expected:
        catalog.model(row.model_id)


__all__ = ["ModelSetEntry", "display_model_set", "model_set", "validate_model_set"]
