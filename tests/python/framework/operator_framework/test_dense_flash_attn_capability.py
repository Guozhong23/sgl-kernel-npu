"""Isolated capability contracts; no NPU runtime or attention execution.

Unlike the positive device-accuracy cases in operators/attention/test_flash_attn.py,
these tests load the real capability helpers with simulated wheel metadata and
backend modules. The local runtime fixture overrides the framework's NPU bootstrap.
"""

import json
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, call

import pytest


@pytest.fixture(scope="session", autouse=True)
def npu_runtime():
    """Supply only the source path required by the existing package_factory."""
    return SimpleNamespace(
        source=Path(__file__).resolve().parents[4]
        / "python"
        / "sgl_kernel_npu"
        / "sgl_kernel_npu"
    )


@pytest.fixture
def capability(package_factory, npu_runtime, monkeypatch, tmp_path):
    # Any accidental runtime import fails instead of initializing an installed
    # package. package_factory loads generation.py without running parent init.
    for name in ("acl", "torch", "torch_npu", "sgl_kernel_npu"):
        monkeypatch.setitem(sys.modules, name, None)
    package = package_factory()
    generation = package.generation
    hardware = Mock(
        return_value=generation.Hardware(3510, generation.Generation.ARCH35)
    )
    monkeypatch.setattr(generation, "get_hardware", hardware)

    # Reuse the real leaf modules and registry, but never execute production
    # operators/__init__.py, utils/__init__.py or attention/__init__.py.
    for suffix in ("operators", "operators.utils", "operators.attention"):
        name = f"{package.namespace}.{suffix}"
        parent = ModuleType(name)
        parent.__package__ = name
        parent.__path__ = [str(npu_runtime.source.joinpath(*suffix.split(".")))]
        monkeypatch.setitem(sys.modules, name, parent)
    module = package.import_module("operators.attention.flash_attn")
    hardware.reset_mock()  # Registry initialization already consulted the mock.
    sdk = Mock(return_value="9.2.0")
    monkeypatch.setattr(module, "detect_cann_version", sdk)

    wheel = tmp_path / "sgl_kernel_npu"
    wheel.mkdir()
    monkeypatch.setattr(
        module, "__file__", str(wheel / "operators/attention/flash_attn.py")
    )
    dependency = {
        "name": "sgl_ops_transformer",
        "python_package": "sgl_ops_transformer",
        "arch_version": "3510",
        "cann_version": "9.2.0",
        "ops": ["flash_attn", "flash_attn_metadata"],
        "python_bindings": True,
        "binding": "upstream_jit",
    }
    manifest = {
        "schema_version": 1,
        "arch_version": "3510",
        "third_party": [dependency],
    }
    manifest_path = wheel / "_build_manifest.json"

    def write_manifest():
        manifest_path.write_text(json.dumps(manifest))

    ops_name = "sgl_kernel_npu._third_party.sgl_ops_transformer.ops"
    binding_name = ops_name + ".attention.flash_attn.flash_attn"
    ops, extension = ModuleType(ops_name), ModuleType("simulated_dense_extension")
    computations = []
    for target in (ops, extension):
        for name in ("flash_attn", "flash_attn_metadata"):
            function = Mock(
                name=name,
                side_effect=AssertionError("Capability queries must not execute ops"),
            )
            setattr(target, name, function)
            computations.append(function)
    load = Mock(return_value=extension)
    binding = ModuleType(binding_name)
    binding.flash_attn_op_builder = SimpleNamespace(load=load)

    def resolve(name):
        if name == ops_name:
            return ops
        if name == binding_name:
            return binding
        raise AssertionError(f"Unexpected backend import or fallback: {name}")

    importer = Mock(side_effect=resolve)
    # Replace this leaf's importlib reference, not the global import machinery.
    monkeypatch.setattr(module, "importlib", SimpleNamespace(import_module=importer))
    yield SimpleNamespace(
        module=module,
        generation=generation,
        hardware=hardware,
        sdk=sdk,
        wheel=wheel,
        manifest=manifest,
        dependency=dependency,
        manifest_path=manifest_path,
        write_manifest=write_manifest,
        ops=ops,
        extension=extension,
        importer=importer,
        load=load,
        ops_name=ops_name,
        binding_name=binding_name,
    )
    for function in computations:
        function.assert_not_called()


@pytest.mark.parametrize(
    "absence",
    [
        "manifest",
        "main-profile",
        "flash_attn",
        "flash_attn_metadata",
        "vendor-only",
        "wheel-architecture",
        "profile-architecture",
        "profile-cann-version",
    ],
)
def test_optional_pair_absence_needs_no_sdk_or_backend(capability, absence):
    if absence == "main-profile":
        capability.manifest["third_party"] = [{"name": "sgl_ops_transformer_dsv4"}]
    elif absence in ("flash_attn", "flash_attn_metadata"):
        capability.dependency["ops"].remove(absence)
    elif absence == "vendor-only":
        capability.dependency["python_bindings"] = False
        capability.dependency["binding"] = "vendor_only"
    elif absence == "wheel-architecture":
        capability.manifest["arch_version"] = "2201"
    elif absence == "profile-architecture":
        capability.dependency["arch_version"] = "2201"
    elif absence == "profile-cann-version":
        capability.dependency["cann_version"] = "9.1.0"
    if absence != "manifest":
        capability.write_manifest()
    capability.sdk.side_effect = RuntimeError("SDK is deliberately not initialized")

    assert capability.module.supports_dense_flash_attn_sinks() is False

    capability.sdk.assert_not_called()
    capability.importer.assert_not_called()
    capability.load.assert_not_called()


@pytest.mark.parametrize("unsupported", ["architecture", "cann-version"])
def test_unsupported_runtime_does_not_load_backend(capability, unsupported):
    capability.write_manifest()
    if unsupported == "architecture":
        generation = capability.generation
        capability.hardware.return_value = generation.Hardware(
            2201, generation.Generation.ARCH22
        )
    else:
        capability.sdk.return_value = "9.1.0"

    assert capability.module.supports_dense_flash_attn_sinks() is False

    if unsupported == "architecture":
        capability.sdk.assert_not_called()
    else:
        capability.sdk.assert_called_once_with()
    capability.importer.assert_not_called()
    capability.load.assert_not_called()


@pytest.mark.parametrize("detector", ["hardware", "sdk"])
def test_detection_failure_is_not_optional_absence(capability, detector):
    capability.write_manifest()
    error = RuntimeError(f"{detector} detection failed")
    getattr(capability, detector).side_effect = error

    with pytest.raises(RuntimeError) as caught:
        capability.module.supports_dense_flash_attn_sinks()

    assert caught.value is error
    capability.importer.assert_not_called()
    capability.load.assert_not_called()


@pytest.mark.parametrize("damage", ["invalid-json", "bundle-without-manifest"])
def test_corrupt_packaging_is_not_optional_absence(capability, damage):
    if damage == "invalid-json":
        capability.manifest_path.write_text("{")
        expected_error = json.JSONDecodeError
    else:
        (capability.wheel / "_third_party/sgl_ops_transformer").mkdir(parents=True)
        expected_error = RuntimeError

    with pytest.raises(expected_error):
        capability.module.supports_dense_flash_attn_sinks()

    capability.sdk.assert_not_called()
    capability.importer.assert_not_called()
    capability.load.assert_not_called()


@pytest.mark.parametrize(
    "python_bindings,binding",
    [(True, "vendor_only"), (False, "upstream_jit"), (True, "unknown_binding")],
    ids=["python-marked-vendor-only", "vendor-marked-python", "unknown-binding"],
)
def test_invalid_binding_manifest_propagates(capability, python_bindings, binding):
    capability.dependency.update(python_bindings=python_bindings, binding=binding)
    capability.write_manifest()

    with pytest.raises(RuntimeError):
        capability.module.supports_dense_flash_attn_sinks()

    capability.sdk.assert_not_called()
    capability.importer.assert_not_called()
    capability.load.assert_not_called()


@pytest.mark.parametrize(
    "failure", ["missing-bundle", "missing-dependency", "import-error"]
)
def test_declared_bundle_import_errors_propagate(capability, failure):
    capability.write_manifest()
    if failure == "import-error":
        error = ImportError("undefined symbol in bundled extension")
    else:
        name = (
            capability.ops_name
            if failure == "missing-bundle"
            else "bundled_extension_dependency"
        )
        error = ModuleNotFoundError("declared backend cannot be imported", name=name)
    capability.importer.side_effect = error

    with pytest.raises(type(error)) as caught:
        capability.module.supports_dense_flash_attn_sinks()

    assert caught.value is error
    capability.importer.assert_called_once_with(capability.ops_name)
    capability.load.assert_not_called()


@pytest.mark.parametrize("target", ["ops", "extension"])
@pytest.mark.parametrize("export", ["flash_attn", "flash_attn_metadata"])
def test_declared_pair_requires_both_python_and_native_exports(
    capability, target, export
):
    capability.write_manifest()
    delattr(getattr(capability, target), export)

    with pytest.raises(AttributeError, match=export):
        capability.module.supports_dense_flash_attn_sinks()

    if target == "ops":
        capability.load.assert_not_called()
    else:
        capability.load.assert_called_once_with()


def test_native_loader_error_propagates_and_can_retry(capability):
    capability.write_manifest()
    error = RuntimeError("native bridge ABI mismatch")
    capability.load.side_effect = error

    with pytest.raises(RuntimeError) as caught:
        capability.module.supports_dense_flash_attn_sinks()
    assert caught.value is error
    capability.load.assert_called_once_with()

    capability.load.side_effect = None
    assert capability.module.supports_dense_flash_attn_sinks() is True
    assert capability.module.supports_dense_flash_attn_sinks() is True
    assert capability.load.call_count == 2  # Failure is retried; success is cached.


def test_success_resolves_both_exports_and_caches_native_loading(capability):
    capability.write_manifest()

    assert capability.module.supports_dense_flash_attn_sinks() is True
    assert capability.module.supports_dense_flash_attn_sinks() is True

    assert capability.importer.call_args_list == [
        call(capability.ops_name),
        call(capability.binding_name),
    ]
    capability.load.assert_called_once_with()


@pytest.fixture
def metadata_dispatch(capability, monkeypatch):
    backend = Mock(return_value=object())
    lookup = Mock(return_value=backend)
    monkeypatch.setattr(capability.module, "get_impl_by_name", lookup)
    return backend, lookup


@pytest.mark.parametrize("layout", [None, "BSND", "BNSD"])
def test_metadata_without_length_tensors_defaults_to_no_mask(
    capability, metadata_dispatch, layout
):
    backend, lookup = metadata_dispatch
    result = capability.module.flash_attn_metadata(
        16,
        2,
        64,
        batch_size=2,
        max_seqlen_q=8,
        max_seqlen_kv=65,
        layout_q=layout,
        layout_kv=layout,
        layout_out=layout,
    )
    lookup.assert_called_once_with("attention.flash_attn_metadata", "auto")
    assert result is backend.return_value
    backend.assert_called_once_with(
        16,
        2,
        64,
        head_dim_v=-1,
        cu_seqlens_q=None,
        cu_seqlens_kv=None,
        seqused_q=None,
        seqused_kv=None,
        batch_size=2,
        max_seqlen_q=8,
        max_seqlen_kv=65,
        mask_mode=0,
        win_left=-1,
        win_right=-1,
        layout_q=layout or "BSND",
        layout_kv=layout or "BSND",
        layout_out=layout or "BSND",
        is_grad_enabled=False,
    )


@pytest.mark.parametrize("mask_mode,win_left,win_right", [(3, -1, -1), (4, 127, 0)])
@pytest.mark.parametrize("explicit_maxima", [False, True])
def test_metadata_paged_lengths_preserve_explicit_mask_and_maxima(
    capability, metadata_dispatch, mask_mode, win_left, win_right, explicit_maxima
):
    backend, _ = metadata_dispatch
    cu_q, used_q, used_kv = object(), object(), object()
    maxima = dict(max_seqlen_q=8, max_seqlen_kv=128) if explicit_maxima else {}
    capability.module.flash_attn_metadata(
        16,
        2,
        64,
        head_dim_v=64,
        batch_size=2,
        cu_seqlens_q=cu_q,
        seqused_q=used_q,
        seqused_kv=used_kv,
        layout_q="TND",
        layout_kv="PA_BBND",
        layout_out="TND",
        mask_mode=mask_mode,
        win_left=win_left,
        win_right=win_right,
        **maxima,
    )
    arguments = backend.call_args.kwargs
    assert arguments["cu_seqlens_q"] is cu_q
    assert arguments["seqused_q"] is used_q
    assert arguments["seqused_kv"] is used_kv
    assert arguments["cu_seqlens_kv"] is None
    assert arguments["max_seqlen_q"] == (8 if explicit_maxima else -1)
    assert arguments["max_seqlen_kv"] == (128 if explicit_maxima else -1)
    assert arguments["head_dim_v"] == 64
    assert arguments["mask_mode"] == mask_mode
    assert arguments["win_left"] == win_left
    assert arguments["win_right"] == win_right


def test_metadata_dense_used_lengths_allow_native_sentinels(capability, metadata_dispatch):
    backend, _ = metadata_dispatch
    used_q, used_kv = object(), object()
    capability.module.flash_attn_metadata(16, 2, 64, seqused_q=used_q, seqused_kv=used_kv)
    arguments = backend.call_args.kwargs
    assert arguments["seqused_q"] is used_q
    assert arguments["seqused_kv"] is used_kv
    assert arguments["batch_size"] == -1
    assert arguments["max_seqlen_q"] == -1
    assert arguments["max_seqlen_kv"] == -1
    assert arguments["mask_mode"] == 0


@pytest.mark.parametrize(
    "overrides,missing",
    [
        ({"layout_q": "TND"}, "cu_seqlens_q"),
        ({"layout_kv": "TND"}, "cu_seqlens_kv"),
        ({"layout_kv": "PA_BBND"}, "seqused_kv"),
        ({"layout_kv": "PA_BNBD"}, "seqused_kv"),
        ({"layout_kv": "PA_NZ"}, "seqused_kv"),
        ({"batch_size": None}, "batch_size"),
        ({"max_seqlen_q": None}, "max_seqlen_q"),
        ({"max_seqlen_q": -1}, "max_seqlen_q"),
        ({"max_seqlen_kv": None}, "max_seqlen_kv"),
        ({"max_seqlen_kv": -1}, "max_seqlen_kv"),
    ],
)
def test_metadata_missing_layout_lengths_fail_before_native_dispatch(
    capability, metadata_dispatch, overrides, missing
):
    backend, lookup = metadata_dispatch
    arguments = dict(batch_size=2, max_seqlen_q=8, max_seqlen_kv=65)
    arguments.update(overrides)
    with pytest.raises(ValueError, match=missing):
        capability.module.flash_attn_metadata(16, 2, 64, **arguments)
    lookup.assert_not_called()
    backend.assert_not_called()
