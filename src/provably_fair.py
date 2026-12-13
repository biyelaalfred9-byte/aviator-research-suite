"""Independent verifier for the documented BetPawa Aviator seed/hash steps.

This implements only what the supplied in-game explanation documents:
SHA-256(server_seed) and SHA-512(server_seed + client_seed_1 + client_seed_2
+ client_seed_3), encoded as UTF-8 with no separators.

The hash-to-multiplier conversion is intentionally NOT implemented because
the supplied explanation does not specify its mathematical formula.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any


_HEX_256 = re.compile(r"^[0-9a-fA-F]{64}$")
_HEX_512 = re.compile(r"^[0-9a-fA-F]{128}$")


def _required_text(record: dict[str, Any], key: str) -> str:
    value = record.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"{key} must be a non-empty string")
    if value != value.strip():
        raise ValueError(f"{key} must not contain leading/trailing whitespace")
    return value


def verify_round(record: dict[str, Any]) -> dict[str, Any]:
    """Verify a completed round's published commitment and combined digest.

    Required keys:
      server_seed, client_seed_1, client_seed_2, client_seed_3,
      expected_server_seed_sha256, expected_combined_sha512

    Optional keys:
      round_id, displayed_multiplier

    This function does not claim to verify the multiplier conversion.
    """
    if not isinstance(record, dict):
        raise TypeError("round record must be a JSON object")

    server_seed = _required_text(record, "server_seed")
    clients = [
        _required_text(record, "client_seed_1"),
        _required_text(record, "client_seed_2"),
        _required_text(record, "client_seed_3"),
    ]
    expected_commit = _required_text(record, "expected_server_seed_sha256")
    expected_digest = _required_text(record, "expected_combined_sha512")

    if not _HEX_256.fullmatch(expected_commit):
        raise ValueError("expected_server_seed_sha256 must be 64 hexadecimal characters")
    if not _HEX_512.fullmatch(expected_digest):
        raise ValueError("expected_combined_sha512 must be 128 hexadecimal characters")

    # Exact order and concatenation shown in the in-game diagram: AB + CD + EF + GH.
    combined = server_seed + "".join(clients)
    actual_commit = hashlib.sha256(server_seed.encode("utf-8")).hexdigest()
    actual_digest = hashlib.sha512(combined.encode("utf-8")).hexdigest()

    commitment_match = actual_commit.lower() == expected_commit.lower()
    digest_match = actual_digest.lower() == expected_digest.lower()

    return {
        "round_id": record.get("round_id"),
        "displayed_multiplier": record.get("displayed_multiplier"),
        "checks": {
            "server_seed_sha256_matches_pre_round_commitment": commitment_match,
            "combined_sha512_matches_displayed_hash": digest_match,
        },
        "verified_hash_pipeline": commitment_match and digest_match,
        "multiplier_reproduced": None,
        "multiplier_note": (
            "Not checked: the supplied game explanation does not specify "
            "the SHA-512-to-multiplier conversion formula."
        ),
        "method": {
            "encoding": "UTF-8",
            "server_commitment": "SHA256(server_seed)",
            "combined_input_order": [
                "server_seed", "client_seed_1", "client_seed_2", "client_seed_3"
            ],
            "combined_hash": "SHA512(server_seed + client_seed_1 + client_seed_2 + client_seed_3)",
            "separators": "none",
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Verify an Aviator provably-fair round record.")
    parser.add_argument("record", type=Path, help="Path to a JSON round record")
    parser.add_argument("--output", type=Path, help="Optional path for the JSON verification report")
    args = parser.parse_args()

    record = json.loads(args.record.read_text(encoding="utf-8"))
    report = verify_round(record)
    rendered = json.dumps(report, indent=2, ensure_ascii=False)
    if args.output:
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()


def verify_observed_round(record: dict[str, Any]) -> dict[str, Any]:
    """Verify a revealed round when its earlier server commitment is unavailable.

    Checks the combined SHA-512 and, when supplied, the displayed decimal
    against the first 13 hexadecimal characters. It deliberately does not
    claim that the SHA-256 pre-round commitment was checked.
    """
    server_seed = _required_text(record, "server_seed")
    clients = [
        _required_text(record, "client_seed_1"),
        _required_text(record, "client_seed_2"),
        _required_text(record, "client_seed_3"),
    ]
    expected_digest = _required_text(record, "expected_combined_sha512")
    if not _HEX_512.fullmatch(expected_digest):
        raise ValueError("expected_combined_sha512 must be 128 hexadecimal characters")

    actual_digest = hashlib.sha512(
        (server_seed + "".join(clients)).encode("utf-8")
    ).hexdigest()
    digest_match = actual_digest.lower() == expected_digest.lower()

    prefix = actual_digest[:13]
    calculated_decimal = int(prefix, 16)
    displayed_decimal = record.get("displayed_decimal")
    decimal_match = (
        int(displayed_decimal) == calculated_decimal
        if displayed_decimal is not None else None
    )

    return {
        "round_id": record.get("round_id"),
        "displayed_multiplier": record.get("displayed_multiplier"),
        "combined_sha512_matches": digest_match,
        "calculated_sha512": actual_digest,
        "first_13_hex": prefix,
        "calculated_decimal": calculated_decimal,
        "displayed_decimal_matches": decimal_match,
        "server_commitment_checked": False,
        "multiplier_formula_reproduced": False,
    }
