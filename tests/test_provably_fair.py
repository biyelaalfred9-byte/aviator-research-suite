import pytest

from src.provably_fair import verify_round


VALID_RECORD = {
    "round_id": "test-001",
    "server_seed": "server-seed-example",
    "client_seed_1": "client-one",
    "client_seed_2": "client-two",
    "client_seed_3": "client-three",
    "expected_server_seed_sha256": "7889f43678e2b8d762fbe714991b44d8b1a2eb46968a6294d77e493bace30375",
    "expected_combined_sha512": (
        "dda5ba4eddd1deae26e155fe8ac193aacc8a7e68f0bb14aa0779f6bc868bd5f"
        "59ce33604e07c4d41c857dde0f138f056ba1a14f9e30551043050d5a899dcf872"
    ),
    "displayed_multiplier": 2.17,
}


def test_valid_round_verifies_both_hashes():
    report = verify_round(VALID_RECORD)
    assert report["verified_hash_pipeline"] is True
    assert report["checks"]["server_seed_sha256_matches_pre_round_commitment"] is True
    assert report["checks"]["combined_sha512_matches_displayed_hash"] is True
    assert report["multiplier_reproduced"] is None


def test_wrong_commitment_fails_only_commitment_check():
    record = {**VALID_RECORD, "expected_server_seed_sha256": "0" * 64}
    report = verify_round(record)
    assert report["verified_hash_pipeline"] is False
    assert report["checks"]["server_seed_sha256_matches_pre_round_commitment"] is False
    assert report["checks"]["combined_sha512_matches_displayed_hash"] is True


def test_wrong_combined_hash_fails_digest_check():
    record = {**VALID_RECORD, "expected_combined_sha512": "0" * 128}
    report = verify_round(record)
    assert report["verified_hash_pipeline"] is False
    assert report["checks"]["combined_sha512_matches_displayed_hash"] is False


def test_invalid_hash_length_is_rejected():
    record = {**VALID_RECORD, "expected_combined_sha512": "abc"}
    with pytest.raises(ValueError, match="128 hexadecimal"):
        verify_round(record)


def test_whitespace_is_not_silently_normalized():
    record = {**VALID_RECORD, "server_seed": " server-seed-example"}
    with pytest.raises(ValueError, match="whitespace"):
        verify_round(record)


def test_real_betpawa_round_4022261_matches_sha512_and_decimal():
    from src.provably_fair import verify_observed_round

    record = {
        "round_id": "4022261",
        "displayed_multiplier": 53.79,
        "server_seed": "Llm6egbhL6XgqzUzary1hiXEyej15hgLKGcWJHZ6",
        "client_seed_1": "fb53d3378bec7831b612",
        "client_seed_2": "504f3cc7b138dd4db05e",
        "client_seed_3": "5f275030948b7bc53d2e",
        "expected_combined_sha512": (
            "fb6261a2f56df55ebb8cf01a836ade6884ce3302aeb1cb08fa8e13df8e4009c9"
            "a30d11f17573b2a0a494d9215543175f87b8028677ecbe0a8110698f171fed82"
        ),
        "displayed_decimal": 4422399414982367,
    }
    report = verify_observed_round(record)
    assert report["combined_sha512_matches"] is True
    assert report["displayed_decimal_matches"] is True
    assert report["server_commitment_checked"] is False
