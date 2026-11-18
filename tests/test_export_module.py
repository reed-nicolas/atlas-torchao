"""Module-factory export, native capture, and independent bundle verification."""
import hashlib
import inspect
import json

import pytest
import torch
from torch import nn

from test_fx_export import PINNED_TORCH
from test_tile_flow_defects import _script

export_module = _script("export_module").export_module

pytestmark = pytest.mark.skipif(torch.__version__ < PINNED_TORCH,
                                reason=f"torch.export captures need the pinned torch {PINNED_TORCH} "
                                       f"(found {torch.__version__})")


@pytest.mark.parametrize("width", [32, 64])
def test_export_module(tmp_path, width):
    def build():
        return nn.Sequential(nn.Linear(width, 32, bias=True), nn.ReLU()).to(torch.bfloat16)

    torch.manual_seed(17)
    cases = [(torch.randn(32, width, dtype=torch.bfloat16,
                          generator=torch.Generator().manual_seed(seed)),) for seed in (41, 42)]
    root = tmp_path / "bundle"
    result = export_module(build, cases, cases, algo="atlas_v1_awq_tile_static", out_dir=root)
    assert result["ok"], result["failed"]
    assert result == json.loads((root / "verify_bundle.json").read_text())
    fresh = json.loads((root / "fx" / "fresh_process_verification.json").read_text())
    assert fresh["status"] == "passed" and fresh["cases"] == len(cases)
    assert fresh["code_scale_bytes_preserved"] and fresh["all_outputs_byte_identical"]
    manifest = json.loads((root / "fx" / "fx_manifest.json").read_text())
    assert manifest["provenance"]["export_manifest_sha256"] == hashlib.sha256(
        (root / "export" / "manifest.json").read_bytes()).hexdigest()
    model_record = json.loads((root / "export" / "manifest.json").read_text())["model"]
    assert model_record["factory"] == f"{build.__module__}:{build.__qualname__}"
    assert model_record["factory_source_sha256"] == hashlib.sha256(inspect.getsource(build).encode("utf-8")).hexdigest()
