"""Run from the repo root: python -m unittest discover Tests   (no dataset needed)"""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import evaluate
from Utils.split import SplitError


def epoch(n, acc, peak):
    return f"- Epo: {n:03d}, T_Acc: 0.1, V_Acc: 0.2, t_Acc: {acc}, T_Peak_Acc: 0.3, V_Peak_Acc: 0.4, t_Peak_Acc: {peak}, T_Loss: 0.5\n"


class EvaluateTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def test_record_is_the_last_saved_epoch(self):
        log = self.root / "record.log"
        saved = "- Trained model saved, valid loss: 0.1\n"
        log.write_text(epoch(0, -0.6537, 0.1) + saved + epoch(1, 0.9239, 0.9794) + saved + epoch(2, 0.9999, 0.9999))
        self.assertEqual(evaluate.read_recorded_accuracy(log, "test"), (1, 0.9239, 0.9794))
        self.assertEqual(evaluate.read_recorded_accuracy(log, "valid"), (1, 0.2, 0.4))
        log.write_text(epoch(0, -0.6537, 0.1) + saved)
        self.assertEqual(evaluate.read_recorded_accuracy(log, "test")[1], -0.6537)
        log.write_text("nothing yet\n")
        self.assertIsNone(evaluate.read_recorded_accuracy(log, "test"))

    def test_agrees(self):
        self.assertTrue(evaluate.agrees(0.92394, 0.9239))
        self.assertTrue(evaluate.agrees(0.92401, 0.9239))
        self.assertFalse(evaluate.agrees(0.9242, 0.9239))

    def test_checkpoint_without_sampled_nodes(self):
        (self.root / "data_paths.json").write_text(json.dumps({"test": ["../Data/A/structure_1"]}))
        with self.assertRaisesRegex(SplitError, "--all_nodes"):
            evaluate.load_structures(self.root, "test", all_nodes=False)
        self.assertEqual(evaluate.load_structures(self.root, "test", all_nodes=True), (["A/structure_1"], None))


if __name__ == "__main__":
    unittest.main()
