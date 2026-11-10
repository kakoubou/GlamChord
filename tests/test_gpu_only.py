"""AI models run on the GPU only: no CPU device in the config, no CPU fallback at run time."""
import json
import shutil
from pathlib import Path

import pytest
import yaml

from glamchord import tools
from glamchord.config import ConfigError, validate
from glamchord.tools import GpuUnavailable, require_gpu, run_adapter


def _schema(root):
    return json.loads((root / "config/schema.json").read_text())


def _defaults(root):
    data = yaml.safe_load((root / "config/default.yaml").read_text())
    data["instruments"] = yaml.safe_load((root / "config/instruments.yaml").read_text())
    return data


def test_cpu_device_rejected(root):
    data = _defaults(root)
    data["separate"]["bs_roformer"]["device"] = "cpu"
    with pytest.raises(ConfigError, match="device"):
        validate(data, _schema(root))


def test_cuda_index_accepted(root):
    data = _defaults(root)
    data["separate"]["bs_roformer"]["device"] = "cuda:0"
    validate(data, _schema(root))


def _fake_root(tmp_path: Path, root: Path, gpu_check) -> Path:
    (tmp_path / "config").mkdir()
    shutil.copy(root / "config/default.yaml", tmp_path / "config/default.yaml")
    env = tmp_path / "envs/fake/bin"
    env.mkdir(parents=True)
    (env / "python").symlink_to(shutil.which("python3"))
    vendor = {"envs": {"fake": {"path": "envs/fake", "gpu_check": gpu_check}}}
    (tmp_path / "config/vendor.yaml").write_text(yaml.safe_dump(vendor))
    return tmp_path


@pytest.mark.parametrize("gpu_check", ["raise SystemExit(1)", None])
def test_no_gpu_raises(tmp_path, root, gpu_check):
    fake = _fake_root(tmp_path, root, gpu_check)
    with pytest.raises(GpuUnavailable):
        require_gpu(fake, "fake", "test-step")


def test_gpu_present_passes(tmp_path, root):
    fake = _fake_root(tmp_path, root, "raise SystemExit(0)")
    require_gpu(fake, "fake", "test-step")


def test_adapter_not_started_without_gpu(tmp_path, root, monkeypatch):
    fake = _fake_root(tmp_path, root, "raise SystemExit(1)")
    started = []
    monkeypatch.setattr(tools, "run_logged", lambda *a, **k: started.append(a))
    cfg = {"tools": {"env_python": {"fake": "envs/fake/bin/python"}}}
    with pytest.raises(GpuUnavailable):
        run_adapter(root=fake, cfg=cfg, song_dir=tmp_path / "song", step="s", env_name="fake", adapter="x.py", params={})
    assert not started


def test_adapters_have_no_cpu_fallback(root):
    for adapter in (root / "adapters").glob("*.py"):
        text = adapter.read_text()
        assert 'device = "cpu"' not in text, adapter.name
