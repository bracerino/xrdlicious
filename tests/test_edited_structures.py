"""Run from the repository root: python -m pytest tests (or run this file)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from more_funct.rust_ui import clean_name, free_name  # noqa: E402


def test_names():
    assert clean_name("  STO strained.cif ", "x") == "STO strained"
    assert clean_name("../a/b:c", "x") == "_a_b_c"
    assert clean_name("", "x") == clean_name(" .. ", "x") == clean_name(None, "x") == "x"
    assert len(clean_name("a" * 300, "x")) == 100


def test_never_replaces_a_structure():
    taken = ["SrTiO3.cif", "a.vasp", "b.cif", "b_2.cif"]
    assert free_name("new", taken) == "new"
    assert free_name("srtio3", taken) == "srtio3_2"
    assert free_name("a", taken) == "a_2"
    assert free_name("b", taken) == free_name("b_2", taken) == "b_3"


if __name__ == "__main__":
    test_names()
    test_never_replaces_a_structure()
    print("ok")
