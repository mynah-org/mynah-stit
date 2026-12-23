"""Pure parts of the Allophant runner (the model itself runs only in its own environment)."""
import importlib.util
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "allophant_runner", Path(__file__).parents[1] / "examples/runners/allophant_runner.py")
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def test_to_database_spelling_rules():
    assert mod.to_database("t͡s") == "ts"
    assert mod.to_database("ǁ") == "kǁ"
    assert mod.to_database("ǃʰ") == "kǃʰ"
    assert mod.to_database("ᵑǀ") == "ŋǀ"
    assert mod.to_database("ᶢǃ") == "ɡǃ"
    assert mod.to_database("kʼ") == "kʼ"
    assert mod.to_database("a") == "a"


def test_reference_inventory_drops_unknown_and_ambiguous():
    known = {"ts", "kǁ", "a", "kʼ"}
    keep, drop = mod.reference_inventory(["t͡s", "ts", "ǁ", "a", "a", "ɬ", "kʼ"], known)
    assert keep == {"t͡s": "ts", "ǁ": "kǁ", "a": "a", "kʼ": "kʼ"}
    assert drop == ["ts", "ɬ"]            # "ts" would come back as "t͡s"; "ɬ" is not in the database
    assert len(set(keep.values())) == len(keep)
