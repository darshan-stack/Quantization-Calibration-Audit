from __future__ import annotations

from qca.provenance import sha256_json


def test_json_fingerprint_is_independent_of_mapping_insertion_order():
    assert sha256_json({"alpha": 1, "beta": {"x": True}}) == sha256_json(
        {"beta": {"x": True}, "alpha": 1}
    )


def test_json_fingerprint_changes_when_value_changes():
    assert sha256_json({"seed": 1}) != sha256_json({"seed": 2})


def test_json_fingerprint_preserves_list_order():
    assert sha256_json({"sample_ids": ["a", "b"]}) != sha256_json(
        {"sample_ids": ["b", "a"]}
    )
