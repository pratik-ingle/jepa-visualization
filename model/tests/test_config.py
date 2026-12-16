import pytest

from jepa_viz.config import build
from jepa_viz.train import parse_sets


def test_cli_overrides_accept_scientific_notation():
    # YAML 1.1 parses "3e-4" as a string; overrides must still become numbers.
    cfg = build("lejepa", parse_sets(["optim.lr=3e-4", "reg.lam=1e-2", "log.every=1e2"]))
    assert cfg.optim.lr == pytest.approx(3e-4) and isinstance(cfg.optim.lr, float)
    assert cfg.reg.lam == pytest.approx(1e-2) and isinstance(cfg.reg.lam, float)
    assert cfg.log.every == 100 and isinstance(cfg.log.every, int)


def test_cli_overrides_keep_existing_parsing():
    cfg = build("ijepa", parse_sets(["optim.lr=0.0003", "ema.shared=true", "mask.pred_scale=[0.05, 0.1]", "optim.name=sgd"]))
    assert cfg.optim.lr == 0.0003
    assert cfg.ema.shared is True
    assert cfg.mask.pred_scale == (0.05, 0.1)
    assert cfg.optim.name == "sgd"


def test_cli_override_rejects_non_numbers_for_numeric_keys():
    with pytest.raises(ValueError, match="optim.lr"):
        build("ijepa", parse_sets(["optim.lr=fast"]))
