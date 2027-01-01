"""Release matrix and result identity checks, independent of the host ISA."""

import unittest
from argparse import Namespace

from release_bench import case_key, cases, result_id


class BootstrapCases(unittest.TestCase):
    def setUp(self):
        self.build = {
            "presets": ["full"],
            "shaped_presets": {"dense": ["dense_b16", "dense_b64", "dense_b256"]},
            "gbfv": ["ring", "field"],
        }
        self.opts = Namespace(presets=None, gbfv=None, pow2="both")

    def test_only_full_layouts_expand_rotation_keys(self):
        jobs = list(cases(self.build, "bootstrapping", self.opts, ["direct"]))
        self.assertEqual(jobs, [
            ("full", False, "direct"), ("full", True, "direct"),
            ("dense_b16", False, "direct"), ("dense_b64", False, "direct"), ("dense_b256", False, "direct"),
        ])
        self.opts.pow2 = "on"
        self.assertEqual(list(cases(self.build, "bootstrapping", self.opts, ["direct"])), [("full", True, "direct")])
        self.opts.presets = ["dense"]
        with self.assertRaisesRegex(SystemExit, "dense_b16 requires default rotation keys"):
            list(cases(self.build, "bootstrapping", self.opts, ["direct"]))

    def test_shaped_batch_selection_and_comparisons(self):
        self.opts.presets = ["dense_b64"]
        self.assertEqual(list(cases(self.build, "bootstrapping", self.opts, ["direct"])), [("dense_b64", False, "direct")])
        self.opts.presets = ["dense", "dense_b64"]
        jobs = list(cases(self.build, "bootstrapping", self.opts, ["direct", "replay"]))
        self.assertEqual(len(jobs), 6)
        self.assertEqual(len({result_id("gpu", "bootstrapping", *job) for job in jobs}), 6)

        def key(values):
            shape = {"values": values, "unit": "U32_45", "maps": "dense"}
            preset = {"name": "dense", "pow2_keys": False, "shaping": shape}
            return case_key({"suite": "bootstrapping", "preset": preset})

        self.assertNotEqual(key(16), key(64))

    def test_gbfv_modes_have_distinct_resume_keys(self):
        jobs = cases(self.build, "gbfv", self.opts, ["direct", "replay"])
        ids = [result_id("gpu", "gbfv", *job) for job in jobs]
        self.assertEqual(ids, [
            "gpu/gbfv/ring/direct", "gpu/gbfv/ring/replay",
            "gpu/gbfv/field/direct", "gpu/gbfv/field/replay",
        ])
        self.opts.gbfv = ["ring"]
        self.assertEqual(list(cases(self.build, "gbfv", self.opts, ["direct"])), [("ring", None, "direct")])
