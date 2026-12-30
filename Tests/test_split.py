"""Run from the repo root: python -m unittest discover Tests   (no dataset needed)"""
import json
import sys
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from Utils import split as sp


RECORD = {"train": {"../Data/A/structure_2": [1, 5], "../Data/B/structure_2": [0]},
          "valid": {"../Data/A/structure_1": [3]},
          "test": {"..\\Data\\B\\structure_9": [2, 4]}}


class SplitTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.ckpt = self.root / "Results" / "Paper" / "2024_01_01"
        self.ckpt.mkdir(parents=True)
        self.write(RECORD)
        (self.ckpt / "training_args.json").write_text(json.dumps({"dataset_name": "A", "other_datasets": ["B"]}))

    def write(self, record):
        (self.ckpt / sp.SPLIT_FILE).write_text(json.dumps(record))

    def args(self, **kwargs):
        base = dict(split_from=self.ckpt, dataset_name=None, other_datasets=None, data_num=None, ckpt_dir=None, comment=None)
        return Namespace(**{**base, **kwargs})

    def test_load_keeps_order_and_same_number_in_two_datasets(self):
        split = sp.load_split(self.ckpt)
        self.assertEqual(list(split["train"].items()), [("A/structure_2", (1, 5)), ("B/structure_2", (0,))])
        self.assertEqual(split["test"], {"B/structure_9": (2, 4)})

    def test_save_does_not_depend_on_data_root(self):
        split = sp.load_split(self.ckpt)
        moved = {g: {f"/mnt/disk/{k}": v for k, v in split[g].items()} for g in sp.GROUPS}
        sp.save_split(self.root, moved)
        self.assertEqual(sp.load_split(self.root), split)
        self.assertIn('"../Data/A/structure_2"', (self.root / sp.SPLIT_FILE).read_text())

    def test_structure_in_two_groups_is_rejected(self):
        self.write({**RECORD, "test": {"../Data/A/structure_1": [2]}})
        with self.assertRaisesRegex(sp.SplitError, "more than once"):
            sp.load_split(self.ckpt)

    def test_no_split_file(self):
        with self.assertRaisesRegex(sp.SplitError, "sampled nodes"):
            sp.load_split(self.root)

    def test_missing_structures_are_counted_per_dataset(self):
        keys = ["A/structure_1", "A/structure_2", "B/structure_2"]
        for key in keys:
            (self.root / key).mkdir(parents=True)
            for name in sp.REQUIRED_FILES:
                (self.root / key / name).touch()
        sp.check_structures(keys, self.root)
        (self.root / "A/structure_2/ground_motion_2.txt").unlink()
        with self.assertRaisesRegex(sp.SplitError, r"^2 structures(.|\n)*A: 1(.|\n)*C: 1"):
            sp.check_structures(keys + ["C/structure_1"], self.root)

    def test_split_from_fills_in_everything(self):
        args = self.args()
        self.assertEqual(sp.resolve_data_args(args), sp.load_split(self.ckpt))
        self.assertEqual((args.dataset_name, args.other_datasets, args.data_num), ("A", ["B"], 4))
        self.assertEqual(args.ckpt_dir, self.ckpt.parent)
        self.assertIn("2024_01_01", args.comment)

    def test_split_from_accepts_agreeing_and_rejects_conflicting_args(self):
        sp.resolve_data_args(self.args(dataset_name="A", other_datasets=["B"], data_num=4))
        for bad in ({"dataset_name": "B"}, {"other_datasets": []}, {"data_num": 3}):
            with self.assertRaisesRegex(sp.SplitError, "does not agree"):
                sp.resolve_data_args(self.args(**bad))

    def test_new_split(self):
        args = self.args(split_from=None)
        self.assertIsNone(sp.resolve_data_args(args))
        self.assertEqual((args.dataset_name, args.other_datasets), (sp.DEFAULT_DATASET, sp.DEFAULT_OTHER_DATASETS))
        self.assertEqual(args.ckpt_dir, sp.DEFAULT_CKPT_DIR)
        args = self.args(split_from=None, dataset_name="X")
        sp.resolve_data_args(args)
        self.assertEqual((args.other_datasets, args.ckpt_dir), ([], Path("../Results/X")))


if __name__ == "__main__":
    unittest.main()
