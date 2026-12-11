import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

from busca_114_gpu import (
    TARGET,
    cubic_roots_for_p,
    digits_to_range,
    exact_solution,
    interval_lift_bounds,
    load_checkpoint,
    make_p_filter_tables,
    passes_qr_filter,
    checkpoint_payload,
    write_checkpoint,
)


class Busca114MathTests(unittest.TestCase):
    def test_digit_ranges_match_analysis_bounds(self):
        self.assertEqual(digits_to_range(15, 18), (10**14, 10**18))
        self.assertEqual(digits_to_range(19, 20), (10**18, 10**20))

    def test_roots_cover_all_residues_for_both_p_signs(self):
        for p in (-10, -7, -3, 3, 7, 10):
            modulus, roots = cubic_roots_for_p(p)
            residue = (TARGET - pow(p, 3, modulus)) % modulus
            root_set = set(roots)
            for z in range(-60, 61):
                self.assertEqual(
                    z % modulus in root_set,
                    pow(z, 3, modulus) == residue,
                    (p, z),
                )

    def test_interval_lifts_include_negative_and_positive_z(self):
        root, modulus = 5, 21
        values = set()
        for lower, upper in ((-50, -1), (1, 50)):
            k_min, count = interval_lift_bounds(root, modulus, lower, upper)
            values.update(root + (k_min + i) * modulus for i in range(count))
        self.assertEqual(values, {-37, -16, 5, 26, 47})

    def test_exact_solution_uses_arbitrary_integer_identity(self):
        self.assertEqual(exact_solution(5, 4, target=99), (3, 2, 4))

    def test_qr_filter_keeps_a_known_solution(self):
        target = 3**3 + 2**3 + 4**3
        self.assertEqual(target, 99)
        self.assertTrue(passes_qr_filter(5, 4, target=target))

    def test_p_filters_keep_known_signed_sum(self):
        tables = make_p_filter_tables(target=99)
        self.assertTrue(all(table[5 % modulus] for modulus, table in tables.items()))

    def test_checkpoint_round_trip_and_rejects_changed_search_range(self):
        args = Namespace(
            p_digits_min=15,
            p_digits_max=18,
            z_digits_min=19,
            z_digits_max=20,
            p_min=10**14,
            p_max=10**18,
            z_abs_min=10**18,
            z_abs_max=10**20 - 1,
        )
        stats = {"p_values": 500, "root_records": 100, "gpu_tests": 2000, "qr_hits": 4}
        with tempfile.TemporaryDirectory() as temporary_directory:
            path = Path(temporary_directory) / "checkpoint.json"
            write_checkpoint(path, checkpoint_payload(args, 10**14 + 500, stats))
            self.assertEqual(load_checkpoint(path, args), (10**14 + 500, stats))
            args.z_digits_max = 19
            with self.assertRaises(ValueError):
                load_checkpoint(path, args)


if __name__ == "__main__":
    unittest.main()
