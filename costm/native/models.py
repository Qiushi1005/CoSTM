"""Model-specific adapters behind the B-static named-tensor contract."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
import importlib.metadata
from pathlib import Path
import struct
from typing import Any

from .catalog import CatalogError, ModelSpec, TensorSpec


VISION_ARCHITECTURES = frozenset(
    {
        "densenet121",
        "convnext_tiny",
        "efficientnet_b0",
        "mobilenet_v2",
        "resnet18",
        "resnet34",
        "resnet101",
        "resnet50",
        "shufflenet_v2_x1_0",
        "squeezenet1_1",
        "vit_b_16",
        "vgg16",
    }
)
LEGACY_CLASSIFIER_ARCHITECTURES = VISION_ARCHITECTURES - {"vgg16"}
BERT_ARCHITECTURE = "bert_base_qa"
DISTILBERT_ARCHITECTURE = "distilbert_qa"
ROBERTA_ARCHITECTURE = "roberta_base_qa"
QA_ARCHITECTURES = frozenset(
    (BERT_ARCHITECTURE, DISTILBERT_ARCHITECTURE, ROBERTA_ARCHITECTURE)
)
YOLO_ARCHITECTURE = "yolov5s"
YOLOV5_PACKAGE_VERSION = "7.0.14"
YOLOV5_MODEL_SOURCE_SHA256 = (
    "027d0a52ae667c54fa5fedb3a36e4eea73bbfca4ad99c2ccd6431be4ac1cfc55"
)
YOLOV5_COMMON_SOURCE_SHA256 = (
    "7159974e974ab1b9715db10f7fadfa6898019340a079aa9bee8227a7db59037b"
)
YOLOV5_TORCH_UTILS_SOURCE_SHA256 = (
    "9e39c463562128a84b54e0871c3f6a855bf279da9be0a4529f912db5a052bfb1"
)
YOLOV5S_YAML_SHA256 = (
    "a851198fd8844f504637587c861c2fe29db479dd24349449ec4cad38e05b9721"
)
YOLOV5S_CLASS_COUNT = 80
YOLOV5S_ANCHORS = (
    ((10, 13), (16, 30), (33, 23)),
    ((30, 61), (62, 45), (59, 119)),
    ((116, 90), (156, 198), (373, 326)),
)
_VGG16_FIXED_INPUT_SHAPE = (4, 3, 224, 224)
_VGG16_FIXED_FEATURE_SHAPE = (4, 512, 7, 7)
_VGG16_CLASSIFIER_LINEAR_INDICES = (0, 3, 6)
_VGG16_CLASSIFIER_EXPORT_WEIGHT_SHAPES = (
    (25088, 4096),
    (4096, 4096),
    (4096, 1000),
)


@dataclass(frozen=True)
class ModelWorkload:
    spec: ModelSpec
    model: Any
    inputs: tuple[tuple[str, Any], ...]

    def input_values(self) -> tuple[Any, ...]:
        return tuple(tensor for _, tensor in self.inputs)

    def input_mapping(self) -> dict[str, Any]:
        return dict(self.inputs)


def _torch_dtype(torch: Any, dtype: str) -> Any:
    mapping = {"float32": torch.float32, "int64": torch.int64}
    try:
        return mapping[dtype]
    except KeyError as error:
        raise CatalogError(f"unsupported tensor dtype {dtype!r}") from error


def _bert_model() -> Any:
    try:
        from transformers import BertConfig, BertForQuestionAnswering
    except ImportError as error:
        raise CatalogError(f"Transformers is required for BERT-base QA: {error}") from error
    config = BertConfig(
        vocab_size=30528,
        hidden_size=768,
        num_hidden_layers=12,
        num_attention_heads=12,
        intermediate_size=3072,
        max_position_embeddings=512,
        use_cache=False,
        return_dict=False,
        attn_implementation="eager",
    )
    return BertForQuestionAnswering(config)


def _distilbert_model() -> Any:
    try:
        from transformers import DistilBertConfig, DistilBertForQuestionAnswering
    except ImportError as error:
        raise CatalogError(f"Transformers is required for DistilBERT QA: {error}") from error
    config = DistilBertConfig(
        vocab_size=30522,
        max_position_embeddings=512,
        n_layers=6,
        n_heads=12,
        dim=768,
        hidden_dim=3072,
        dropout=0.1,
        attention_dropout=0.1,
        return_dict=False,
    )
    return DistilBertForQuestionAnswering(config)


def _roberta_model() -> Any:
    try:
        from transformers import RobertaConfig, RobertaForQuestionAnswering
    except ImportError as error:
        raise CatalogError(f"Transformers is required for RoBERTa-base QA: {error}") from error
    config = RobertaConfig(
        vocab_size=50265,
        hidden_size=768,
        num_hidden_layers=12,
        num_attention_heads=12,
        intermediate_size=3072,
        max_position_embeddings=514,
        type_vocab_size=1,
        use_cache=False,
        return_dict=False,
        attn_implementation="eager",
    )
    return RobertaForQuestionAnswering(config)


def _sha256_file(path: Path, label: str) -> str:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError as error:
        raise CatalogError(f"could not hash {label} {path}: {error}") from error


def _torch_runtime_contract() -> dict[str, object]:
    try:
        import torch
    except ImportError as error:
        raise CatalogError(
            f"PyTorch is required to identify the model runtime: {error}"
        ) from error
    cuda_version = torch.version.cuda
    cudnn_version = torch.backends.cudnn.version()
    return {
        "torch_version": str(torch.__version__),
        "cuda_version": None if cuda_version is None else str(cuda_version),
        "cudnn_version": None if cudnn_version is None else int(cudnn_version),
    }


def _vgg16_execution_adapter_contract(spec: ModelSpec) -> dict[str, object]:
    expected_input = (TensorSpec("input", _VGG16_FIXED_INPUT_SHAPE, "float32"),)
    if (
        spec.batch != 4
        or spec.input_shape != _VGG16_FIXED_INPUT_SHAPE
        or spec.dtype != "float32"
        or spec.inputs != expected_input
    ):
        raise CatalogError(
            "VGG16 Identity adapter requires the exact input contract "
            "input:float32[4,3,224,224]"
        )
    return {
        "id": "costm.vgg16.fixed224_avgpool_identity.v1",
        "scope": "eager_and_onnx",
        "module": "avgpool",
        "original": "torch.nn.AdaptiveAvgPool2d((7,7))",
        "replacement": "torch.nn.Identity",
        "fixed_input_shape": list(_VGG16_FIXED_INPUT_SHAPE),
        "feature_shape": list(_VGG16_FIXED_FEATURE_SHAPE),
    }


def _vgg16_native_export_contract() -> dict[str, object]:
    return {
        "id": "costm.vgg16.pretransposed_classifier.v1",
        "scope": "onnx_export_only",
        "classifier_linear_indices": list(_VGG16_CLASSIFIER_LINEAR_INDICES),
        "export_weight_shapes": [
            list(shape) for shape in _VGG16_CLASSIFIER_EXPORT_WEIGHT_SHAPES
        ],
        "source_weight_layout": "out_features_by_in_features",
        "export_weight_layout": "in_features_by_out_features",
        "operator": "torch.addmm",
        "runtime_weight_transpose": False,
        "eval_dropout": "elided",
    }


def _adapt_vgg16_fixed_input(model: Any) -> Any:
    try:
        import torch
    except ImportError as error:
        raise CatalogError(f"PyTorch is required to adapt VGG16: {error}") from error
    avgpool = getattr(model, "avgpool", None)
    if (
        type(avgpool) is not torch.nn.AdaptiveAvgPool2d
        or avgpool.output_size != (7, 7)
    ):
        raise CatalogError(
            "VGG16 Identity adapter requires avgpool to be exactly "
            "torch.nn.AdaptiveAvgPool2d((7,7))"
        )
    model.avgpool = torch.nn.Identity()
    return model


def _export_vgg16_with_pretransposed_classifier(model: Any, spec: ModelSpec) -> Any:
    """Create an export-only VGG16 graph with native-layout FC weights."""

    _vgg16_execution_adapter_contract(spec)
    try:
        import torch
    except ImportError as error:
        raise CatalogError(f"PyTorch is required to export {spec.id}: {error}") from error

    if getattr(model, "training", None) is not False:
        raise CatalogError("VGG16 native export requires an eval-mode model")
    features = getattr(model, "features", None)
    avgpool = getattr(model, "avgpool", None)
    classifier = getattr(model, "classifier", None)
    if type(features) is not torch.nn.Sequential:
        raise CatalogError("VGG16 native export requires a Sequential features module")
    if type(avgpool) is not torch.nn.Identity:
        raise CatalogError("VGG16 native export requires the fixed-input avgpool adapter")
    if type(classifier) is not torch.nn.Sequential or len(classifier) != 7:
        raise CatalogError("VGG16 native export requires the stock seven-layer classifier")
    expected_types = (
        torch.nn.Linear,
        torch.nn.ReLU,
        torch.nn.Dropout,
        torch.nn.Linear,
        torch.nn.ReLU,
        torch.nn.Dropout,
        torch.nn.Linear,
    )
    if tuple(type(layer) for layer in classifier) != expected_types:
        raise CatalogError("VGG16 native export classifier types differ from torchvision")
    linear_layers = tuple(classifier[index] for index in _VGG16_CLASSIFIER_LINEAR_INDICES)
    if any(layer.bias is None for layer in linear_layers):
        raise CatalogError("VGG16 native export requires bias on every classifier Linear")
    actual_shapes = tuple(
        (layer.in_features, layer.out_features) for layer in linear_layers
    )
    if actual_shapes != _VGG16_CLASSIFIER_EXPORT_WEIGHT_SHAPES:
        raise CatalogError(
            "VGG16 native export classifier dimensions differ from torchvision: "
            f"expected {_VGG16_CLASSIFIER_EXPORT_WEIGHT_SHAPES}, found {actual_shapes}"
        )
    if any(layer.training for layer in classifier):
        raise CatalogError("VGG16 native export requires an eval-mode classifier")
    classifier_constants = tuple(
        (
            index,
            layer.weight.detach().transpose(0, 1).contiguous(),
            layer.bias.detach().clone().contiguous(),
        )
        for index, layer in zip(
            _VGG16_CLASSIFIER_LINEAR_INDICES, linear_layers, strict=True
        )
    )

    class Vgg16NativeExport(torch.nn.Module):
        def __init__(
            self,
            feature_module: Any,
            avgpool_module: Any,
            constants: tuple[tuple[int, Any, Any], ...],
        ) -> None:
            super().__init__()
            # Share only the feature path. Keeping ``model`` itself would register the
            # original classifier in addition to the export-layout copies below.
            self.features = feature_module
            self.avgpool = avgpool_module
            for index, weight, bias in constants:
                self.register_buffer(
                    f"classifier_{index}_weight",
                    weight,
                )
                self.register_buffer(
                    f"classifier_{index}_bias",
                    bias,
                )

        def forward(self, input_tensor: Any) -> Any:
            value = self.features(input_tensor)
            value = self.avgpool(value)
            value = torch.flatten(value, 1)
            value = torch.relu(
                torch.addmm(
                    self.classifier_0_bias,
                    value,
                    self.classifier_0_weight,
                )
            )
            value = torch.relu(
                torch.addmm(
                    self.classifier_3_bias,
                    value,
                    self.classifier_3_weight,
                )
            )
            return torch.addmm(
                self.classifier_6_bias,
                value,
                self.classifier_6_weight,
            )

    return Vgg16NativeExport(features, avgpool, classifier_constants).eval()


def _yolov5s_definition() -> tuple[Any, Path, dict[str, object]]:
    try:
        import yolov5
        import yaml
        from yolov5.models import common as common_module
        from yolov5.models import yolo as yolo_module
        from yolov5.utils import torch_utils as torch_utils_module
    except ImportError as error:
        raise CatalogError(f"YOLOv5 is required for YOLOv5s: {error}") from error
    try:
        package_version = importlib.metadata.version("yolov5")
    except importlib.metadata.PackageNotFoundError as error:
        raise CatalogError("YOLOv5 package metadata is missing") from error
    if package_version != YOLOV5_PACKAGE_VERSION:
        raise CatalogError(
            f"YOLOv5 version {package_version!r} is unsupported; "
            f"expected {YOLOV5_PACKAGE_VERSION!r}"
        )
    package_root = Path(yolov5.__file__).resolve().parent
    source_path = Path(yolo_module.__file__).resolve()
    common_source_path = Path(common_module.__file__).resolve()
    torch_utils_source_path = Path(torch_utils_module.__file__).resolve()
    yaml_path = package_root / "models" / "yolov5s.yaml"
    if (
        not source_path.is_file()
        or source_path.parent != package_root / "models"
        or source_path.name != "yolo.py"
    ):
        raise CatalogError(f"YOLOv5 model source is missing or misplaced: {source_path}")
    if (
        not common_source_path.is_file()
        or common_source_path != package_root / "models" / "common.py"
    ):
        raise CatalogError(
            f"YOLOv5 common source is missing or misplaced: {common_source_path}"
        )
    if (
        not torch_utils_source_path.is_file()
        or torch_utils_source_path != package_root / "utils" / "torch_utils.py"
    ):
        raise CatalogError(
            "YOLOv5 torch utilities source is missing or misplaced: "
            f"{torch_utils_source_path}"
        )
    if not yaml_path.is_file() or yaml_path.is_symlink():
        raise CatalogError(f"YOLOv5s model definition is missing: {yaml_path}")
    source_sha256 = _sha256_file(source_path, "YOLOv5 model source")
    common_source_sha256 = _sha256_file(
        common_source_path, "YOLOv5 common source"
    )
    torch_utils_source_sha256 = _sha256_file(
        torch_utils_source_path, "YOLOv5 torch utilities source"
    )
    yaml_sha256 = _sha256_file(yaml_path, "YOLOv5s YAML")
    if source_sha256 != YOLOV5_MODEL_SOURCE_SHA256:
        raise CatalogError("installed YOLOv5 model source differs from the pinned source")
    if common_source_sha256 != YOLOV5_COMMON_SOURCE_SHA256:
        raise CatalogError("installed YOLOv5 common source differs from the pinned source")
    if torch_utils_source_sha256 != YOLOV5_TORCH_UTILS_SOURCE_SHA256:
        raise CatalogError(
            "installed YOLOv5 torch utilities source differs from the pinned source"
        )
    if yaml_sha256 != YOLOV5S_YAML_SHA256:
        raise CatalogError("installed YOLOv5s YAML differs from the pinned definition")
    try:
        yaml_document = yaml.safe_load(yaml_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, yaml.YAMLError) as error:
        raise CatalogError(f"could not parse the pinned YOLOv5s YAML: {error}") from error
    expected_yaml_anchors = [
        [coordinate for pair in layer for coordinate in pair]
        for layer in YOLOV5S_ANCHORS
    ]
    if (
        not isinstance(yaml_document, dict)
        or yaml_document.get("nc") != YOLOV5S_CLASS_COUNT
        or yaml_document.get("anchors") != expected_yaml_anchors
    ):
        raise CatalogError("YOLOv5s YAML class or anchor contract differs")
    implementation = {
        "anchors": [[list(pair) for pair in layer] for layer in YOLOV5S_ANCHORS],
        "class_count": YOLOV5S_CLASS_COUNT,
        "common_source": {
            "path": "models/common.py",
            "sha256": common_source_sha256,
        },
        "constructor": "yolov5.models.yolo.Model",
        "detection_head": "yolov5.models.yolo.Detect",
        "model_source": {
            "path": "models/yolo.py",
            "sha256": source_sha256,
        },
        "nms": False,
        "package": "yolov5",
        "package_version": package_version,
        "torch_utils_source": {
            "path": "utils/torch_utils.py",
            "sha256": torch_utils_source_sha256,
        },
        "yaml": {
            "path": "models/yolov5s.yaml",
            "sha256": yaml_sha256,
        },
    }
    return yolo_module.Model, yaml_path, implementation


def _validate_yolov5s_head(model: Any) -> None:
    detect = model.model[-1]
    if (
        detect.__class__.__module__ != "yolov5.models.yolo"
        or detect.__class__.__name__ != "Detect"
        or detect.nc != YOLOV5S_CLASS_COUNT
        or detect.nl != len(YOLOV5S_ANCHORS)
        or detect.na != len(YOLOV5S_ANCHORS[0])
    ):
        raise CatalogError("YOLOv5s does not end in its original Detect head")
    actual_anchors = (
        detect.anchors.detach().cpu()
        * detect.stride.detach().cpu().reshape(-1, 1, 1)
    ).tolist()
    expected_anchors = [[list(pair) for pair in layer] for layer in YOLOV5S_ANCHORS]
    if actual_anchors != expected_anchors:
        raise CatalogError("YOLOv5s Detect anchors differ from the pinned contract")
    detect.export = False


def _yolov5s_model() -> Any:
    constructor, yaml_path, _ = _yolov5s_definition()
    model = constructor(str(yaml_path), ch=3, nc=YOLOV5S_CLASS_COUNT)
    _validate_yolov5s_head(model)
    return model


def model_implementation_contract(
    spec: ModelSpec, *, model: Any | None = None
) -> dict[str, object]:
    """Return the exact framework/dependency identity for one catalog model."""

    runtime = _torch_runtime_contract()
    if spec.architecture in VISION_ARCHITECTURES:
        try:
            import torchvision
        except ImportError as error:
            raise CatalogError(
                f"TorchVision is required to identify {spec.id}: {error}"
            ) from error
        implementation: dict[str, object] = {
            "constructor": f"torchvision.models.{spec.architecture}",
            "package": "torchvision",
            "package_version": str(torchvision.__version__),
            "runtime": runtime,
            "weights": None,
        }
        if spec.architecture == "vgg16":
            implementation["execution_adapter"] = (
                _vgg16_execution_adapter_contract(spec)
            )
            implementation["native_export_adapter"] = (
                _vgg16_native_export_contract()
            )
            if model is not None:
                try:
                    import torch
                except ImportError as error:
                    raise CatalogError(
                        f"PyTorch is required to validate {spec.id}: {error}"
                    ) from error
                if type(getattr(model, "avgpool", None)) is not torch.nn.Identity:
                    raise CatalogError(
                        "VGG16 implementation requires the fixed-input "
                        "avgpool Identity adapter"
                    )
        return implementation
    if spec.architecture == BERT_ARCHITECTURE:
        try:
            import transformers
        except ImportError as error:
            raise CatalogError(
                f"Transformers is required to identify {spec.id}: {error}"
            ) from error
        return {
            "class": "transformers.BertForQuestionAnswering",
            "config": {
                "attention_implementation": "eager",
                "hidden_size": 768,
                "intermediate_size": 3072,
                "max_position_embeddings": 512,
                "num_attention_heads": 12,
                "num_hidden_layers": 12,
                "return_dict": False,
                "use_cache": False,
                "vocab_size": 30528,
            },
            "package": "transformers",
            "package_version": str(transformers.__version__),
            "runtime": runtime,
        }
    if spec.architecture == DISTILBERT_ARCHITECTURE:
        try:
            import transformers
        except ImportError as error:
            raise CatalogError(
                f"Transformers is required to identify {spec.id}: {error}"
            ) from error
        return {
            "class": "transformers.DistilBertForQuestionAnswering",
            "config": {
                "attention_dropout": 0.1,
                "dim": 768,
                "dropout": 0.1,
                "hidden_dim": 3072,
                "max_position_embeddings": 512,
                "n_heads": 12,
                "n_layers": 6,
                "return_dict": False,
                "vocab_size": 30522,
            },
            "package": "transformers",
            "package_version": str(transformers.__version__),
            "runtime": runtime,
        }
    if spec.architecture == ROBERTA_ARCHITECTURE:
        try:
            import transformers
        except ImportError as error:
            raise CatalogError(
                f"Transformers is required to identify {spec.id}: {error}"
            ) from error
        return {
            "class": "transformers.RobertaForQuestionAnswering",
            "config": {
                "attention_implementation": "eager",
                "hidden_size": 768,
                "intermediate_size": 3072,
                "max_position_embeddings": 514,
                "num_attention_heads": 12,
                "num_hidden_layers": 12,
                "return_dict": False,
                "type_vocab_size": 1,
                "use_cache": False,
                "vocab_size": 50265,
            },
            "package": "transformers",
            "package_version": str(transformers.__version__),
            "runtime": runtime,
        }
    if spec.architecture == YOLO_ARCHITECTURE:
        _, _, implementation = _yolov5s_definition()
        if model is not None:
            _validate_yolov5s_head(model)
        implementation["runtime"] = runtime
        return implementation
    raise CatalogError(f"unsupported catalog architecture {spec.architecture!r}")


def instantiate_model(spec: ModelSpec) -> Any:
    """Instantiate and deterministically initialize one exact catalog model."""

    if not isinstance(spec, ModelSpec):
        raise CatalogError("model adapter requires a ModelSpec")
    if spec.architecture == "vgg16":
        _vgg16_execution_adapter_contract(spec)
    if spec.architecture in VISION_ARCHITECTURES:
        try:
            from torchvision import models
        except ImportError as error:
            raise CatalogError(f"TorchVision is required to build {spec.id}: {error}") from error
        try:
            constructor = getattr(models, spec.architecture)
        except AttributeError as error:
            raise CatalogError(
                f"unsupported catalog architecture {spec.architecture!r}"
            ) from error
        model = constructor(weights=None)
        if spec.architecture == "vgg16":
            model = _adapt_vgg16_fixed_input(model)
    elif spec.architecture == BERT_ARCHITECTURE:
        model = _bert_model()
    elif spec.architecture == DISTILBERT_ARCHITECTURE:
        model = _distilbert_model()
    elif spec.architecture == ROBERTA_ARCHITECTURE:
        model = _roberta_model()
    elif spec.architecture == YOLO_ARCHITECTURE:
        model = _yolov5s_model()
    else:
        raise CatalogError(f"unsupported catalog architecture {spec.architecture!r}")
    from .catalog import initialize_model_state

    return initialize_model_state(model, spec)


def materialize_inputs(spec: ModelSpec) -> tuple[tuple[str, Any], ...]:
    """Create deterministic CPU inputs in catalog order."""

    try:
        import torch
    except ImportError as error:
        raise CatalogError(f"PyTorch is required to build inputs for {spec.id}: {error}") from error
    generator = torch.Generator(device="cpu")
    generator.manual_seed(
        spec.seed + 1
        if spec.architecture in LEGACY_CLASSIFIER_ARCHITECTURES
        else spec.seed ^ 0x5354454C
    )
    values: list[tuple[str, Any]] = []
    for tensor in spec.inputs:
        dtype = _torch_dtype(torch, tensor.dtype)
        if spec.architecture in QA_ARCHITECTURES and tensor.name == "input_ids":
            vocab_size = {
                BERT_ARCHITECTURE: 30528,
                DISTILBERT_ARCHITECTURE: 30522,
                ROBERTA_ARCHITECTURE: 50265,
            }[spec.architecture]
            value = torch.randint(
                0, vocab_size, tensor.shape, dtype=dtype, device="cpu", generator=generator
            )
        elif spec.architecture in QA_ARCHITECTURES and tensor.name == "attention_mask":
            value = torch.ones(tensor.shape, dtype=dtype, device="cpu")
        elif tensor.dtype == "int64":
            value = torch.zeros(tensor.shape, dtype=dtype, device="cpu")
        else:
            value = torch.randn(
                tensor.shape, dtype=dtype, device="cpu", generator=generator
            )
        values.append((tensor.name, value.contiguous()))
    return tuple(values)


def materialize_workload(spec: ModelSpec) -> ModelWorkload:
    return ModelWorkload(spec, instantiate_model(spec), materialize_inputs(spec))


def invoke_model(model: Any, spec: ModelSpec, inputs: Mapping[str, Any]) -> Any:
    """Invoke a model without postprocessing and with fixed argument order."""

    if tuple(inputs) != tuple(tensor.name for tensor in spec.inputs):
        raise CatalogError(f"model {spec.id} input order differs from the catalog")
    if spec.architecture == BERT_ARCHITECTURE:
        return model(
            input_ids=inputs["input_ids"],
            token_type_ids=inputs["token_type_ids"],
            attention_mask=inputs["attention_mask"],
            return_dict=False,
        )
    if spec.architecture in {DISTILBERT_ARCHITECTURE, ROBERTA_ARCHITECTURE}:
        return model(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            return_dict=False,
        )
    return model(*inputs.values())


def _flatten_outputs(spec: ModelSpec, output: Any) -> tuple[Any, ...]:
    if spec.architecture in VISION_ARCHITECTURES:
        return (output,)
    if spec.architecture in QA_ARCHITECTURES:
        if hasattr(output, "start_logits") and hasattr(output, "end_logits"):
            to_tuple = getattr(output, "to_tuple", None)
            if callable(to_tuple) and len(to_tuple()) != 2:
                raise CatalogError(
                    f"model {spec.id} returned unexpected auxiliary outputs"
                )
            return (output.start_logits, output.end_logits)
        if (
            isinstance(output, Sequence)
            and not isinstance(output, (str, bytes))
            and len(output) == 2
        ):
            return tuple(output)
    if spec.architecture == YOLO_ARCHITECTURE:
        if (
            isinstance(output, Sequence)
            and not isinstance(output, (str, bytes))
            and len(output) == 2
            and isinstance(output[1], Sequence)
        ):
            return (output[0], *tuple(output[1]))
        if isinstance(output, Sequence) and len(output) == 4:
            return tuple(output)
    raise CatalogError(f"model {spec.id} returned an unsupported output structure")


def normalize_outputs(spec: ModelSpec, output: Any) -> tuple[tuple[str, Any], ...]:
    """Normalize and validate eager outputs in catalog order."""

    values = _flatten_outputs(spec, output)
    if len(values) != len(spec.outputs):
        raise CatalogError(
            f"model {spec.id} returned {len(values)} outputs, expected {len(spec.outputs)}"
        )
    normalized: list[tuple[str, Any]] = []
    for tensor_spec, tensor in zip(spec.outputs, values, strict=True):
        shape = tuple(int(dimension) for dimension in getattr(tensor, "shape", ()))
        dtype = str(getattr(tensor, "dtype", "")).removeprefix("torch.")
        if shape != tensor_spec.shape or dtype != tensor_spec.dtype:
            raise CatalogError(
                f"model {spec.id} output {tensor_spec.name} has shape={shape}, "
                f"dtype={dtype}; expected shape={tensor_spec.shape}, "
                f"dtype={tensor_spec.dtype}"
            )
        normalized.append((tensor_spec.name, tensor))
    return tuple(normalized)


def invoke_and_normalize(workload: ModelWorkload) -> tuple[tuple[str, Any], ...]:
    output = invoke_model(workload.model, workload.spec, workload.input_mapping())
    return normalize_outputs(workload.spec, output)


def export_model(model: Any, spec: ModelSpec) -> Any:
    """Return a module whose positional outputs exactly match the catalog."""

    if spec.architecture == "vgg16":
        return _export_vgg16_with_pretransposed_classifier(model, spec)
    if spec.architecture in VISION_ARCHITECTURES:
        return model
    try:
        import torch
    except ImportError as error:
        raise CatalogError(f"PyTorch is required to export {spec.id}: {error}") from error

    if spec.architecture == BERT_ARCHITECTURE:
        class BertQaExport(torch.nn.Module):
            def __init__(self, inner: Any):
                super().__init__()
                self.inner = inner

            def forward(self, input_ids: Any, token_type_ids: Any, attention_mask: Any):
                encoded = self.inner.bert(
                    input_ids=input_ids,
                    token_type_ids=token_type_ids,
                    attention_mask=attention_mask,
                    return_dict=False,
                )
                logits = self.inner.qa_outputs(encoded[0])
                return logits[..., 0], logits[..., 1]

        return BertQaExport(model).eval()

    if spec.architecture == DISTILBERT_ARCHITECTURE:
        class DistilBertQaExport(torch.nn.Module):
            def __init__(self, inner: Any):
                super().__init__()
                self.inner = inner

            def forward(self, input_ids: Any, attention_mask: Any):
                encoded = self.inner.distilbert(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    return_dict=False,
                )
                logits = self.inner.qa_outputs(self.inner.dropout(encoded[0]))
                return logits[..., 0], logits[..., 1]

        return DistilBertQaExport(model).eval()

    if spec.architecture == ROBERTA_ARCHITECTURE:
        class RobertaQaExport(torch.nn.Module):
            def __init__(self, inner: Any):
                super().__init__()
                self.inner = inner
                sequence_length = next(
                    tensor.shape[1]
                    for tensor in spec.inputs
                    if tensor.name == "input_ids"
                )
                padding_idx = int(inner.config.pad_token_id)
                self.register_buffer(
                    "position_ids",
                    torch.arange(
                        padding_idx + 1,
                        padding_idx + 1 + sequence_length,
                        dtype=torch.int64,
                    ).unsqueeze(0),
                    persistent=False,
                )

            def forward(self, input_ids: Any, attention_mask: Any):
                encoded = self.inner.roberta(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    position_ids=self.position_ids,
                    return_dict=False,
                )
                logits = self.inner.qa_outputs(encoded[0])
                return logits[..., 0], logits[..., 1]

        return RobertaQaExport(model).eval()

    if spec.architecture == YOLO_ARCHITECTURE:
        detect = model.model[-1]
        detect.grid = [torch.empty(0) for _ in range(detect.nl)]
        detect.anchor_grid = [torch.empty(0) for _ in range(detect.nl)]

        class YoloRawHeadExport(torch.nn.Module):
            def __init__(self, inner: Any):
                super().__init__()
                self.inner = inner

            def forward(self, images: Any):
                predictions, raw = self.inner(images)
                return predictions, raw[0], raw[1], raw[2]

        return YoloRawHeadExport(model).eval()
    raise CatalogError(f"unsupported export architecture {spec.architecture!r}")


def tensor_sequence_sha256(values: Sequence[tuple[str, Any]]) -> str:
    """Hash ordered named tensors independently of framework container types."""

    digest = hashlib.sha256()
    for name, tensor in values:
        array = tensor.detach().cpu().contiguous().numpy()
        name_bytes = name.encode("utf-8")
        dtype_bytes = str(array.dtype).encode("ascii")
        payload = array.tobytes(order="C")
        digest.update(struct.pack("<I", len(name_bytes)))
        digest.update(name_bytes)
        digest.update(struct.pack("<I", len(dtype_bytes)))
        digest.update(dtype_bytes)
        digest.update(struct.pack("<I", array.ndim))
        for dimension in array.shape:
            digest.update(struct.pack("<Q", int(dimension)))
        digest.update(struct.pack("<Q", len(payload)))
        digest.update(payload)
    return digest.hexdigest()


def tensor_contract(tensors: Sequence[TensorSpec]) -> tuple[dict[str, object], ...]:
    return tuple(
        {"name": tensor.name, "shape": list(tensor.shape), "dtype": tensor.dtype}
        for tensor in tensors
    )


__all__ = [
    "BERT_ARCHITECTURE",
    "DISTILBERT_ARCHITECTURE",
    "LEGACY_CLASSIFIER_ARCHITECTURES",
    "QA_ARCHITECTURES",
    "ROBERTA_ARCHITECTURE",
    "VISION_ARCHITECTURES",
    "YOLO_ARCHITECTURE",
    "ModelWorkload",
    "export_model",
    "instantiate_model",
    "invoke_and_normalize",
    "invoke_model",
    "materialize_inputs",
    "materialize_workload",
    "model_implementation_contract",
    "normalize_outputs",
    "tensor_contract",
    "tensor_sequence_sha256",
]
