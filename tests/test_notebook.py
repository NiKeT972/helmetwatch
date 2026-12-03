"""The committed Kaggle notebook must match its generator, and every code cell must compile."""
import importlib.util
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _builder():
    spec = importlib.util.spec_from_file_location("build_notebook", ROOT / "training" / "build_notebook.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_notebook_in_sync_with_builder():
    b = _builder()
    committed = json.loads((ROOT / "training" / "train_kaggle.ipynb").read_text(encoding="utf-8"))
    assert b.code_cells(committed) == b.code_cells(b.build()), "run: python training/build_notebook.py"


def test_code_cells_compile_and_settings_are_safe():
    b = _builder()
    cells = b.code_cells(b.build())
    for i, src in enumerate(cells):
        compile(src, f"cell{i}", "exec")
    settings = cells[0]
    assert "SMOKE = False" in settings          # the committed notebook does the real run
    assert not re.search(r"hf_[A-Za-z0-9]{20,}", "".join(cells))  # no token; it comes from Kaggle Secrets
