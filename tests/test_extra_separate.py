"""Extra separators (`separate.extra`) and the violin part that reads the bowed-strings stem."""
from types import SimpleNamespace

from glamchord.pipeline import _all_stem_names, _extra_names


def test_violin_part_reads_an_extra_stem(cfg):
    song = SimpleNamespace(cfg=cfg)
    assert "violin" in _extra_names(song)
    assert cfg["parts"]["violin"]["stem"] == "violin"
    assert cfg["parts"]["violin"]["tool_params"]["instruments"] == ["violin"]
    assert _all_stem_names(song) == [*cfg["separate"]["sources"], "violin"]


def test_disabled_extra_separator_writes_no_stem(cfg):
    cfg["separate"]["extra"]["strings"]["enabled"] = False
    song = SimpleNamespace(cfg=cfg)
    assert _extra_names(song) == []
    assert _all_stem_names(song) == cfg["separate"]["sources"]


def test_vocals_part_is_unchanged(cfg):
    vocals = cfg["parts"]["vocals"]
    assert vocals["display_instrument"] == "violin"
    assert vocals["tool_params"]["instruments"] == ["voice"]
