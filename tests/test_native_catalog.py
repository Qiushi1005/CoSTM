from __future__ import annotations

from dataclasses import replace
import hashlib
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch


COSTM_ROOT = Path(__file__).resolve().parents[1]
if str(COSTM_ROOT) not in sys.path:
    sys.path.insert(0, str(COSTM_ROOT))

from costm.native.catalog import (  # noqa: E402
    CatalogError,
    ModelSpec,
    TensorSpec,
    initialize_model_state,
    instantiate_model,
    load_catalog,
    state_dict_sha256,
)
from costm.native.models import (  # noqa: E402
    BERT_ARCHITECTURE,
    DISTILBERT_ARCHITECTURE,
    ROBERTA_ARCHITECTURE,
    VISION_ARCHITECTURES,
    YOLO_ARCHITECTURE,
    YOLOV5_COMMON_SOURCE_SHA256,
    YOLOV5_PACKAGE_VERSION,
    YOLOV5_TORCH_UTILS_SOURCE_SHA256,
    export_model,
    materialize_inputs,
    model_implementation_contract,
    normalize_outputs,
    tensor_sequence_sha256,
)
from costm.native.model_sets import display_model_set, model_set  # noqa: E402


class CatalogInitializationTests(unittest.TestCase):
    def test_initializes_existing_models_in_place_with_identical_state(self) -> None:
        import torch

        spec = ModelSpec(
            id="tiny_bs2",
            architecture="tiny",
            batch=2,
            input_shape=(2, 3),
            dtype="float32",
            seed=1701,
        )
        first = torch.nn.Sequential(
            torch.nn.Linear(3, 2),
            torch.nn.BatchNorm1d(2),
        ).train()
        second = torch.nn.Sequential(
            torch.nn.Linear(3, 2),
            torch.nn.BatchNorm1d(2),
        ).train()

        self.assertIs(initialize_model_state(first, spec), first)
        self.assertIs(initialize_model_state(second, spec), second)
        self.assertEqual(state_dict_sha256(first), state_dict_sha256(second))
        self.assertFalse(first.training)
        self.assertTrue(torch.equal(first[1].running_mean, torch.zeros(2)))
        self.assertTrue(torch.equal(first[1].running_var, torch.ones(2)))
        self.assertEqual(first[1].num_batches_tracked.item(), 0)

    def test_catalog_uses_matching_torchvision_constructors(self) -> None:
        import torch

        catalog = load_catalog()
        for spec in (
            model for model in catalog.models if model.architecture in VISION_ARCHITECTURES
        ):
            sentinel = Mock()
            original_avgpool = object()
            sentinel.avgpool = (
                torch.nn.AdaptiveAvgPool2d((7, 7))
                if spec.architecture == "vgg16"
                else original_avgpool
            )
            with (
                patch(
                    f"torchvision.models.{spec.architecture}",
                    return_value=sentinel,
                ) as constructor,
                patch(
                    "costm.native.catalog.initialize_model_state",
                    return_value=sentinel,
                ) as initialize,
            ):
                self.assertIs(instantiate_model(spec), sentinel)
            constructor.assert_called_once_with(weights=None)
            initialize.assert_called_once_with(sentinel, spec)
            if spec.architecture == "vgg16":
                self.assertIs(type(sentinel.avgpool), torch.nn.Identity)
            else:
                self.assertIs(sentinel.avgpool, original_avgpool)

    def test_vgg16_fixed_224_avgpool_adapter_is_bitwise_identity(self) -> None:
        import torch
        from torchvision import models

        spec = load_catalog().model("vgg16_bs4")
        with torch.device("meta"):
            stock = models.vgg16(weights=None).eval()
            features = stock.features(
                torch.empty(spec.input_shape, dtype=torch.float32)
            )
        self.assertEqual(tuple(features.shape), (4, 512, 7, 7))

        values = torch.randn(
            tuple(features.shape),
            generator=torch.Generator(device="cpu").manual_seed(spec.seed),
        )
        pooled = torch.nn.AdaptiveAvgPool2d((7, 7))(values)
        self.assertTrue(torch.equal(values, pooled))
        self.assertEqual(values.numpy().tobytes(), pooled.numpy().tobytes())

    def test_vgg16_implementation_contract_binds_and_validates_adapter(self) -> None:
        import torch

        spec = load_catalog().model("vgg16_bs4")
        adapted = Mock(avgpool=torch.nn.Identity())
        implementation = model_implementation_contract(spec, model=adapted)
        self.assertEqual(
            implementation["execution_adapter"],
            {
                "id": "costm.vgg16.fixed224_avgpool_identity.v1",
                "scope": "eager_and_onnx",
                "module": "avgpool",
                "original": "torch.nn.AdaptiveAvgPool2d((7,7))",
                "replacement": "torch.nn.Identity",
                "fixed_input_shape": [4, 3, 224, 224],
                "feature_shape": [4, 512, 7, 7],
            },
        )
        self.assertEqual(
            implementation["native_export_adapter"],
            {
                "id": "costm.vgg16.pretransposed_classifier.v1",
                "scope": "onnx_export_only",
                "classifier_linear_indices": [0, 3, 6],
                "export_weight_shapes": [
                    [25088, 4096],
                    [4096, 4096],
                    [4096, 1000],
                ],
                "source_weight_layout": "out_features_by_in_features",
                "export_weight_layout": "in_features_by_out_features",
                "operator": "torch.addmm",
                "runtime_weight_transpose": False,
                "eval_dropout": "elided",
            },
        )
        with self.assertRaisesRegex(CatalogError, "requires.*Identity adapter"):
            model_implementation_contract(
                spec,
                model=Mock(avgpool=torch.nn.AdaptiveAvgPool2d((7, 7))),
            )

    def test_vgg16_adapter_rejects_wrong_input_and_original_avgpool(self) -> None:
        import torch

        spec = load_catalog().model("vgg16_bs4")
        wrong_shape = (4, 3, 256, 256)
        wrong_spec = replace(
            spec,
            input_shape=wrong_shape,
            inputs=(TensorSpec("input", wrong_shape, "float32"),),
        )
        with self.assertRaisesRegex(CatalogError, "exact input contract"):
            model_implementation_contract(wrong_spec)
        with patch("torchvision.models.vgg16") as constructor:
            with self.assertRaisesRegex(CatalogError, "exact input contract"):
                instantiate_model(wrong_spec)
        constructor.assert_not_called()

        for avgpool in (torch.nn.Identity(), torch.nn.AdaptiveAvgPool2d((1, 1))):
            with self.subTest(avgpool=type(avgpool).__name__):
                sentinel = Mock(avgpool=avgpool)
                with (
                    patch("torchvision.models.vgg16", return_value=sentinel),
                    patch(
                        "costm.native.catalog.initialize_model_state"
                    ) as initialize,
                    self.assertRaisesRegex(
                        CatalogError, "requires avgpool to be exactly"
                    ),
                ):
                    instantiate_model(spec)
                initialize.assert_not_called()

    @staticmethod
    def _tiny_vgg16(torch):
        class TinyVgg16(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.features = torch.nn.Sequential(
                    torch.nn.Conv2d(1, 2, kernel_size=1),
                    torch.nn.ReLU(inplace=True),
                )
                self.avgpool = torch.nn.Identity()
                self.classifier = torch.nn.Sequential(
                    torch.nn.Linear(12, 7),
                    torch.nn.ReLU(inplace=True),
                    torch.nn.Dropout(),
                    torch.nn.Linear(7, 5),
                    torch.nn.ReLU(inplace=True),
                    torch.nn.Dropout(),
                    torch.nn.Linear(5, 3),
                )

            def forward(self, input_tensor):
                value = self.features(input_tensor)
                value = self.avgpool(value)
                value = torch.flatten(value, 1)
                return self.classifier(value)

        return TinyVgg16()

    def test_vgg16_native_export_preserves_eager_state_and_output(self) -> None:
        import torch

        spec = load_catalog().model("vgg16_bs4")
        model = initialize_model_state(self._tiny_vgg16(torch), spec)
        inputs = torch.randn(
            (4, 1, 2, 3),
            generator=torch.Generator(device="cpu").manual_seed(spec.seed + 1),
        )
        before_hash = state_dict_sha256(model)
        with (
            patch(
                "costm.native.models._VGG16_CLASSIFIER_EXPORT_WEIGHT_SHAPES",
                ((12, 7), (7, 5), (5, 3)),
            ),
            torch.inference_mode(),
        ):
            expected = model(inputs)
            exported = export_model(model, spec)
            actual = exported(inputs)

        self.assertEqual(state_dict_sha256(model), before_hash)
        self.assertFalse(hasattr(exported, "inner"))
        self.assertFalse(hasattr(exported, "classifier"))
        classifier_parameters = {id(value) for value in model.classifier.parameters()}
        self.assertTrue(
            classifier_parameters.isdisjoint(id(value) for value in exported.parameters())
        )
        for index in (0, 3, 6):
            source = model.classifier[index]
            weight = getattr(exported, f"classifier_{index}_weight")
            bias = getattr(exported, f"classifier_{index}_bias")
            self.assertTrue(weight.is_contiguous())
            self.assertTrue(torch.equal(weight, source.weight.transpose(0, 1)))
            self.assertTrue(torch.equal(bias, source.bias))
            self.assertNotEqual(weight.data_ptr(), source.weight.data_ptr())
            self.assertNotEqual(bias.data_ptr(), source.bias.data_ptr())
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)

        with self.assertRaisesRegex(CatalogError, "eval-mode"):
            export_model(model.train(), spec)

    def test_vgg16_native_export_onnx_has_no_weight_transpose(self) -> None:
        import onnx
        from onnx import helper
        import torch

        spec = load_catalog().model("vgg16_bs4")
        model = initialize_model_state(self._tiny_vgg16(torch), spec)
        with patch(
            "costm.native.models._VGG16_CLASSIFIER_EXPORT_WEIGHT_SHAPES",
            ((12, 7), (7, 5), (5, 3)),
        ):
            exported = export_model(model, spec)
        inputs = torch.randn(
            (4, 1, 2, 3),
            generator=torch.Generator(device="cpu").manual_seed(spec.seed + 1),
        )
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "vgg16-export.onnx"
            torch.onnx.export(
                exported,
                (inputs,),
                path,
                export_params=True,
                input_names=["input"],
                output_names=["logits"],
                opset_version=17,
                do_constant_folding=True,
            )
            graph = onnx.load(path).graph

        self.assertNotIn("Transpose", [node.op_type for node in graph.node])
        gemm_nodes = [node for node in graph.node if node.op_type == "Gemm"]
        self.assertEqual(len(gemm_nodes), 3)
        initializers = {value.name: value for value in graph.initializer}
        expected_shapes = ((12, 7), (7, 5), (5, 3))
        for node, expected_shape in zip(gemm_nodes, expected_shapes, strict=True):
            attributes = {
                value.name: helper.get_attribute_value(value)
                for value in node.attribute
            }
            self.assertEqual(attributes.get("transB", 0), 0)
            self.assertEqual(tuple(initializers[node.input[1]].dims), expected_shape)

    def test_catalog_models_produce_batch_by_1000_outputs(self) -> None:
        import torch
        from torchvision import models

        for spec in (
            model
            for model in load_catalog().models
            if model.architecture in VISION_ARCHITECTURES
        ):
            with torch.device("meta"):
                model = getattr(models, spec.architecture)(weights=None).eval()
                inputs = torch.empty(spec.input_shape, dtype=torch.float32)
            with torch.inference_mode():
                output = model(inputs)
            self.assertEqual(tuple(output.shape), (spec.batch, 1000), spec.id)
            self.assertEqual(output.dtype, torch.float32, spec.id)

    def test_catalog_preserves_old_models_and_adds_exact_new_contracts(self) -> None:
        catalog = load_catalog()
        self.assertEqual(catalog.schema_version, 2)
        self.assertEqual(len(catalog.models), 16)
        self.assertEqual(
            [model.id for model in catalog.models[:7]],
            [
                "mobilenet_v2_bs4",
                "resnet101_bs4",
                "resnet50_bs4",
                "efficientnet_b0_bs4",
                "densenet121_bs4",
                "squeezenet1_1_bs4",
                "shufflenet_v2_x1_0_bs4",
            ],
        )
        bert = catalog.model("bert_base_qa_bs4_seq384")
        self.assertEqual(bert.architecture, BERT_ARCHITECTURE)
        self.assertEqual(
            [(row.name, row.shape, row.dtype) for row in bert.inputs],
            [
                ("input_ids", (4, 384), "int64"),
                ("token_type_ids", (4, 384), "int64"),
                ("attention_mask", (4, 384), "int64"),
            ],
        )
        self.assertEqual(
            [(row.name, row.shape) for row in bert.outputs],
            [("start_logits", (4, 384)), ("end_logits", (4, 384))],
        )
        vgg = catalog.model("vgg16_bs4")
        self.assertEqual(vgg.architecture, "vgg16")
        yolo = catalog.model("yolov5s_bs4_640")
        self.assertEqual(yolo.architecture, YOLO_ARCHITECTURE)
        self.assertEqual(yolo.input_shape, (4, 3, 640, 640))
        self.assertEqual(
            [row.shape for row in yolo.outputs],
            [
                (4, 25200, 85),
                (4, 3, 80, 80, 85),
                (4, 3, 40, 40, 85),
                (4, 3, 20, 20, 85),
            ],
        )
        self.assertEqual(
            [model.id for model in catalog.models[10:]],
            [
                "resnet18_bs4",
                "resnet34_bs4",
                "convnext_tiny_bs2",
                "vit_b_16_bs1",
                "distilbert_qa_bs2_seq256",
                "roberta_base_qa_bs1_seq256",
            ],
        )
        distilbert = catalog.model("distilbert_qa_bs2_seq256")
        self.assertEqual(distilbert.architecture, DISTILBERT_ARCHITECTURE)
        self.assertEqual(
            [row.shape for row in distilbert.inputs], [(2, 256), (2, 256)]
        )
        roberta = catalog.model("roberta_base_qa_bs1_seq256")
        self.assertEqual(roberta.architecture, ROBERTA_ARCHITECTURE)
        self.assertEqual(
            [row.shape for row in roberta.outputs], [(1, 256), (1, 256)]
        )

    def test_reads_legacy_single_input_catalog(self) -> None:
        document = {
            "schema_version": 1,
            "models": [
                {
                    "id": "tiny_bs2",
                    "architecture": "tiny",
                    "batch": 2,
                    "input_shape": [2, 3],
                    "dtype": "float32",
                    "seed": 7,
                }
            ],
        }
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "models.json"
            import json

            path.write_text(json.dumps(document), encoding="utf-8")
            spec = load_catalog(path).model("tiny_bs2")
        self.assertEqual(spec.input_shape, (2, 3))
        self.assertEqual(spec.inputs, (TensorSpec("input", (2, 3), "float32"),))
        self.assertEqual(spec.outputs, (TensorSpec("logits", (2, 1000), "float32"),))

    def test_named_catalog_rejects_coerced_model_and_tensor_strings(self) -> None:
        import json

        base = {
            "schema_version": 2,
            "models": [
                {
                    "id": "tiny_bs2",
                    "architecture": "tiny",
                    "batch": 2,
                    "dtype": "float32",
                    "seed": 7,
                    "inputs": [
                        {"name": "input", "shape": [2, 3], "dtype": "float32"}
                    ],
                    "outputs": [
                        {"name": "logits", "shape": [2, 1000], "dtype": "float32"}
                    ],
                }
            ],
        }
        mutations = (
            ("id", 7),
            ("architecture", 7),
            ("dtype", 7),
            ("input_name", 7),
            ("input_dtype", 7),
        )
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "models.json"
            for label, value in mutations:
                with self.subTest(label=label):
                    document = json.loads(json.dumps(base))
                    if label == "input_name":
                        document["models"][0]["inputs"][0]["name"] = value
                    elif label == "input_dtype":
                        document["models"][0]["inputs"][0]["dtype"] = value
                    else:
                        document["models"][0][label] = value
                    path.write_text(json.dumps(document), encoding="utf-8")
                    with self.assertRaisesRegex(CatalogError, "must be a string"):
                        load_catalog(path)

    def test_bert_inputs_and_output_normalization_are_deterministic(self) -> None:
        import torch

        spec = load_catalog().model("bert_base_qa_bs4_seq384")
        first = materialize_inputs(spec)
        second = materialize_inputs(spec)
        self.assertEqual(tensor_sequence_sha256(first), tensor_sequence_sha256(second))
        self.assertTrue(torch.equal(dict(first)["attention_mask"], torch.ones((4, 384), dtype=torch.int64)))
        outputs = normalize_outputs(
            spec,
            (torch.empty((4, 384)), torch.empty((4, 384))),
        )
        self.assertEqual([name for name, _ in outputs], ["start_logits", "end_logits"])
        with self.assertRaisesRegex(CatalogError, "unsupported output structure"):
            normalize_outputs(
                spec,
                (
                    torch.empty((4, 384)),
                    torch.empty((4, 384)),
                    torch.empty((4, 384)),
                ),
            )

    def test_added_qa_inputs_and_outputs_are_deterministic(self) -> None:
        import torch

        for model_id, shape in (
            ("distilbert_qa_bs2_seq256", (2, 256)),
            ("roberta_base_qa_bs1_seq256", (1, 256)),
        ):
            with self.subTest(model_id=model_id):
                spec = load_catalog().model(model_id)
                first = materialize_inputs(spec)
                second = materialize_inputs(spec)
                self.assertEqual(
                    tensor_sequence_sha256(first), tensor_sequence_sha256(second)
                )
                self.assertEqual([name for name, _ in first], ["input_ids", "attention_mask"])
                self.assertTrue(
                    torch.equal(
                        dict(first)["attention_mask"],
                        torch.ones(shape, dtype=torch.int64),
                    )
                )
                normalized = normalize_outputs(
                    spec, (torch.empty(shape), torch.empty(shape))
                )
                self.assertEqual(
                    [name for name, _ in normalized],
                    ["start_logits", "end_logits"],
                )

    def test_roberta_export_uses_fixed_full_sequence_position_ids(self) -> None:
        import torch

        class FakeRoberta(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.position_ids = None

            def forward(
                self,
                *,
                input_ids,
                attention_mask,
                position_ids,
                return_dict,
            ):
                self.position_ids = position_ids
                return (torch.stack((position_ids, position_ids + 1), dim=-1).float(),)

        class FakeModel(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.config = type("Config", (), {"pad_token_id": 1})()
                self.roberta = FakeRoberta()
                self.qa_outputs = torch.nn.Identity()

        spec = load_catalog().model("roberta_base_qa_bs1_seq256")
        model = FakeModel().eval()
        exported = export_model(model, spec)
        inputs = dict(materialize_inputs(spec))
        start, end = exported(inputs["input_ids"], inputs["attention_mask"])

        expected = torch.arange(2, 258, dtype=torch.int64).unsqueeze(0)
        self.assertTrue(torch.equal(model.roberta.position_ids, expected))
        self.assertTrue(torch.equal(start, expected.float()))
        self.assertTrue(torch.equal(end, (expected + 1).float()))

    def test_legacy_classifier_input_bytes_remain_v43_compatible(self) -> None:
        spec = load_catalog().model("resnet50_bs4")
        inputs = materialize_inputs(spec)
        self.assertEqual([name for name, _ in inputs], ["input"])
        payload = inputs[0][1].numpy().tobytes(order="C")
        self.assertEqual(
            hashlib.sha256(payload).hexdigest(),
            "b42afafe55d8d6647a0f8ce51e02fceed983e486cc31bede964d191331bde115",
        )

    def test_yolo_normalization_keeps_decoded_and_raw_heads_without_nms(self) -> None:
        import torch

        spec = load_catalog().model("yolov5s_bs4_640")
        output = (
            torch.empty((4, 25200, 85)),
            [
                torch.empty((4, 3, 80, 80, 85)),
                torch.empty((4, 3, 40, 40, 85)),
                torch.empty((4, 3, 20, 20, 85)),
            ],
        )
        normalized = normalize_outputs(spec, output)
        self.assertEqual(
            [name for name, _ in normalized],
            ["predictions", "p3", "p4", "p5"],
        )

    def test_yolov5_implementation_is_pinned_and_version_drift_is_rejected(self) -> None:
        spec = load_catalog().model("yolov5s_bs4_640")
        implementation = model_implementation_contract(spec)
        self.assertEqual(implementation["package_version"], YOLOV5_PACKAGE_VERSION)
        self.assertEqual(implementation["class_count"], 80)
        self.assertFalse(implementation["nms"])
        self.assertEqual(len(implementation["anchors"]), 3)
        self.assertEqual(
            implementation["common_source"],
            {
                "path": "models/common.py",
                "sha256": YOLOV5_COMMON_SOURCE_SHA256,
            },
        )
        self.assertEqual(
            implementation["torch_utils_source"],
            {
                "path": "utils/torch_utils.py",
                "sha256": YOLOV5_TORCH_UTILS_SOURCE_SHA256,
            },
        )
        with patch(
            "costm.native.models.importlib.metadata.version",
            return_value="unsupported",
        ):
            with self.assertRaisesRegex(CatalogError, "unsupported"):
                model_implementation_contract(spec)
        with patch(
            "costm.native.models.YOLOV5_COMMON_SOURCE_SHA256",
            "0" * 64,
        ):
            with self.assertRaisesRegex(CatalogError, "common source differs"):
                model_implementation_contract(spec)

    def test_new_model_implementation_contracts_bind_torch_cuda_and_cudnn(self) -> None:
        import torch

        expected = {
            "torch_version": str(torch.__version__),
            "cuda_version": (
                None if torch.version.cuda is None else str(torch.version.cuda)
            ),
            "cudnn_version": (
                None
                if torch.backends.cudnn.version() is None
                else int(torch.backends.cudnn.version())
            ),
        }
        catalog = load_catalog()
        for model_id in (
            "bert_base_qa_bs4_seq384",
            "distilbert_qa_bs2_seq256",
            "roberta_base_qa_bs1_seq256",
            "vgg16_bs4",
            "yolov5s_bs4_640",
        ):
            with self.subTest(model_id=model_id):
                implementation = model_implementation_contract(
                    catalog.model(model_id)
                )
                self.assertEqual(implementation["runtime"], expected)

    def test_canonical_n3_n5_n7_membership_and_runtime_order(self) -> None:
        expected = {
            3: ("R50", "R101", "MV2"),
            5: ("R50", "R101", "MV2", "BERT", "D121"),
            7: ("R50", "R101", "MV2", "BERT", "D121", "VGG16", "YOLOv5s"),
        }
        for size, names in expected.items():
            with self.subTest(size=size):
                self.assertEqual(
                    tuple(row.display_name for row in display_model_set(size)), names
                )
                runtime = model_set(size)
                self.assertEqual(len(runtime), size)
                self.assertEqual(runtime[-1].model_id, "resnet50_bs4")
                self.assertEqual(
                    tuple(row.role for row in runtime),
                    ("BE",) * (size - 1) + ("HP",),
                )


if __name__ == "__main__":
    unittest.main()
