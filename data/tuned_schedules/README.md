# Audited TVM schedule bundles

These bundles contain only independently hashed unscheduled and tuned PrimFuncs.
They never contain an imported model graph, detached model parameters, a compiled
artifact, or a runtime profile.  The artifact builder reconstructs the approved
catalog model and accepts a schedule only after model identity, target, TVM
version, PrimFunc structure, and external ABI checks pass. Schema v2 stores one
shared schedule payload set and a sorted `models` identity list. `--model`
selects exactly one declared identity; missing, duplicate, or unknown identities
fail closed without reading schedules as model weights or compiled artifacts.

The current N=3 candidate uses the five-schedule MobileNetV2 hotset and the
shared six-schedule ResNet payload for both ResNet identities:

```bash
python -m costm.native.cli build --model mobilenet_v2_bs4 \
  --schedule-bundle data/tuned_schedules/mobilenet_v2_bs4/hotset5-6b43bc42ca5d/manifest.json \
  --output /tmp/mobilenet_v2_bs4

python -m costm.native.cli build --model resnet101_bs4 \
  --schedule-bundle data/tuned_schedules/resnet50_bs4/hotset6-5793ffb2d1c7/manifest.json \
  --output /tmp/resnet101_bs4

python -m costm.native.cli build --model resnet50_bs4 \
  --schedule-bundle data/tuned_schedules/resnet50_bs4/hotset6-5793ffb2d1c7/manifest.json \
  --output /tmp/resnet50_bs4
```

The full ResNet schedule set is intentional. A smaller subset matched one slow
Orion run by omitting valid schedules, but paired reruns showed that baseline
was not stable enough to justify keeping the model slower.

The target N=7 VGG16 artifact uses audited schedules for the three repeated
convolution symbols that dominate its native runtime:

```bash
python -m costm.native.cli build --model vgg16_bs4 \
  --schedule-bundle data/tuned_schedules/vgg16_bs4/hotset3-981c1f26949c/manifest.json \
  --output /tmp/vgg16_bs4
```

The bundle replaces only `fused_conv2d5_add2_relu2`,
`fused_conv2d7_add3_relu3`, and `fused_conv2d8_add4_relu4`. The native profile
must still validate all 21 launches at unrestricted and 8/16/32/64-SM contexts
before the artifact is admitted to a target binding.

The target D121 artifact uses audited schedules for the two repeated 3x3
convolutions with the largest cumulative unrestricted runtime:

```bash
python -m costm.native.cli build --model densenet121_bs4 \
  --schedule-bundle data/tuned_schedules/densenet121_bs4/hotset2-034d7c17e1d8/manifest.json \
  --output /tmp/densenet121_bs4
```

The bundle replaces only `conv2d24` and `conv2d50`. The native profile must
validate every launch and the reference output at unrestricted and
8/16/32/64-SM contexts before the artifact is used by a target binding.

The admitted BERT-base QA artifact keeps the exact batch-4, sequence-384 FP32
model and replaces four repeated matrix-multiply PrimFuncs:

- `fused_matmul_add2`
- `fused_matmul_add2_add`
- `fused_matmul3_add4_divide1_erf_add5_multiply1_multiply2`
- `fused_matmul4_add2_add`

The four-hotspot bundle is the default N=5/N=7 target binding. Relative to the
two-FFN artifact it lowers BERT service latency at every measured percentile;
the worst peer-model increase across service and E2E is 1.983% in N=5 and
0.684% in N=7, within the declared 2% engineering non-regression tolerance.

```bash
python -m costm.native.cli build --model bert_base_qa_bs4_seq384 \
  --schedule-bundle data/tuned_schedules/bert_base_qa_bs4/hotset4-9ada7aef9cf8/manifest.json \
  --output /tmp/bert_base_qa_bs4_seq384
```

The artifact preserves one CUDA launch per logical PrimFunc and does not
allocate mutable global scratch. Admission requires all 189 launches and both
QA outputs to validate at unrestricted and 8/16/32/64-SM contexts.
