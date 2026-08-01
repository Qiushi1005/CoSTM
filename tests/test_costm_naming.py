from __future__ import annotations

import unittest

from costm.naming import canonical_keys, canonical_name


class CoSTMNamingTests(unittest.TestCase):
    def test_canonical_name_is_stable(self) -> None:
        self.assertEqual(canonical_name("costm_adaptive"), "costm_adaptive")

    def test_canonical_keys_preserve_values(self) -> None:
        self.assertEqual(canonical_keys({"CoSTM": 1}), {"CoSTM": 1})

    def test_empty_identifier_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "non-empty"):
            canonical_name("")


if __name__ == "__main__":
    unittest.main()
