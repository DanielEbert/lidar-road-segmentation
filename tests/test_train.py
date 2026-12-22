import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest


@pytest.fixture
def train(monkeypatch):
    """tools/train.py with LitePT replaced, so that this runs without a GPU."""
    for name in ("lidar_road.litept_path", "lidar_road.litept_dataset", "lidar_road.litept_evaluator",
                 "lidar_road.litept_trainer", "engines", "engines.defaults", "engines.launch", "engines.train"):
        monkeypatch.setitem(sys.modules, name, MagicMock())
    path = Path(__file__).parent.parent / "tools" / "train.py"
    spec = importlib.util.spec_from_file_location("train_under_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("batch_size, scale_lr, factor", [(12, True, 1), (3, True, 0.5), (3, False, 1)])
def test_learning_rate(train, batch_size, scale_lr, factor):
    cfg = SimpleNamespace(
        batch_size=batch_size, base_batch_size=12, scale_lr=scale_lr, optimizer=SimpleNamespace(lr=0.002),
        scheduler=SimpleNamespace(max_lr=[0.002, 0.0002]), param_dicts=[dict(keyword="block", lr=0.0002)],
    )
    train.scale_learning_rate(cfg)
    assert cfg.optimizer.lr == pytest.approx(0.002 * factor)
    assert cfg.scheduler.max_lr == pytest.approx([0.002 * factor, 0.0002 * factor])
    assert cfg.param_dicts[0]["lr"] == pytest.approx(0.0002 * factor)
