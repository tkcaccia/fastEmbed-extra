from pathlib import Path
import runpy
import unittest


HERE = Path(__file__).parent
TAIL = runpy.run_path(str(HERE / "track-historical-tsne-tail.py"))


class HistoricalTailTests(unittest.TestCase):
    def test_frozen_selection_decodes_with_the_standard_library(self):
        selection = HERE / "historical-selection"
        rows, groups = TAIL["load_selection"](selection / "selected-rows.npz",
                                              selection / "tail-groups.u32")
        self.assertEqual({name: len(ids) for name, ids in rows.items()},
                         {"arc": 7271, "far": 8518, "control": 2048})
        self.assertEqual(len(set(groups)), 45)
        self.assertEqual(len(set(rows["far"]) | set(rows["control"])), 10_566)

    def test_relative_radii_are_invariant_to_rotation_scale_and_translation(self):
        far = [(0, 3), (1, 0), (0, -2)]
        controls = [(0, 1), (1, 0), (0, -1), (-1, 0)]
        flags = [True, False, True]
        groups = [1, 2, 1]
        measure = TAIL["measure"]
        expected = measure(far, controls, flags, groups)

        def transform(coords):
            return [(4 - 2 * y, 7 + 2 * x) for x, y in coords]

        observed = measure(transform(far), transform(controls), flags, groups)
        self.assertEqual(observed["historically_marked_arc"], expected["historically_marked_arc"])
        self.assertEqual(observed["historical_duplicate_groups"], expected["historical_duplicate_groups"])
        self.assertEqual(observed["control"], expected["control"])
        self.assertEqual(expected["historically_marked_arc"]["rows_above_1_5_times_control_q95"], 2)

    def test_coincident_controls_cannot_define_a_scale(self):
        with self.assertRaisesRegex(ValueError, "no usable radial scale"):
            TAIL["measure"]([(2, 0)], [(0, 0), (0, 0)], [True], [1])
