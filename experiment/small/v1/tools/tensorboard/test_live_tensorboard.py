import csv
from pathlib import Path
import shutil
import unittest
import uuid

from live_tensorboard import CSV_FIELDS, CsvFollower, Reset, Scalars


class CsvFollowerTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(__file__).resolve().parent / ("_fixture_" + uuid.uuid4().hex)
        self.root.mkdir()
        self.path = self.root / "loss.csv"
        self.warnings = []
        self.follower = CsvFollower(self.path, warn=self.warnings.append)
        self.addCleanup(self.cleanup)

    def cleanup(self):
        resolved = self.root.resolve()
        assert resolved.parent == Path(__file__).resolve().parent
        assert resolved.name.startswith("_fixture_")
        shutil.rmtree(resolved)

    def write(self, rows):
        with self.path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(CSV_FIELDS)
            writer.writerows(rows)

    @staticmethod
    def row(step, loss=.5, seconds=2.):
        return [step, step * 2048, loss, .25, .2, .1, 600, .0001, seconds]

    def test_actual_csv_maps_values_and_ignores_no_change(self):
        self.write([self.row(1)])
        events = list(self.follower.poll())
        self.assertEqual(events[0], Reset())
        self.assertEqual(events[1].step, 1)
        self.assertEqual(events[1].values["train/loss"], .5)
        self.assertEqual(events[1].values["timing/step_seconds"], 2.)
        self.assertEqual(list(self.follower.poll()), [])

    def test_partial_tail_waits_for_newline_and_emits_once(self):
        self.write([self.row(1)])
        list(self.follower.poll())
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(",".join(map(str, self.row(2))))
        self.assertEqual(list(self.follower.poll()), [])
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write("\n")
        events = list(self.follower.poll())
        self.assertEqual([item.step for item in events], [2])
        self.assertEqual(list(self.follower.poll()), [])

    def test_atomic_resume_replacement_purges_and_replays_canonical_csv(self):
        self.write([self.row(1), self.row(2), self.row(3)])
        list(self.follower.poll())
        replacement = self.root / "loss.reconciled.tmp"
        with replacement.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(CSV_FIELDS)
            writer.writerows([self.row(1), self.row(2, .7)])
        replacement.replace(self.path)
        events = list(self.follower.poll())
        self.assertEqual(events[0], Reset())
        self.assertEqual([item.step for item in events[1:]], [1, 2])
        self.assertEqual(events[-1].values["train/loss"], .7)

    def test_in_place_truncation_and_same_size_correction_reset(self):
        self.write([self.row(1), self.row(2), self.row(3)])
        list(self.follower.poll())
        self.write([self.row(1)])
        events = list(self.follower.poll())
        self.assertEqual(events[0], Reset())
        self.write([self.row(1, .8)])
        corrected = list(self.follower.poll())
        self.assertEqual(corrected[0], Reset())
        self.assertEqual(corrected[-1].values["train/loss"], .8)

    def test_appended_rewind_marks_session_purge_before_corrected_step(self):
        self.write([self.row(1), self.row(2), self.row(3)])
        list(self.follower.poll())
        with self.path.open("a", newline="", encoding="utf-8") as handle:
            csv.writer(handle).writerow(self.row(2, .1))
        events = list(self.follower.poll())
        self.assertEqual(events[0], Reset(2))
        self.assertEqual(events[1].step, 2)
        self.assertEqual(events[1].values["train/loss"], .1)

    def test_finite_filter_and_invalid_complete_rows_do_not_kill_follower(self):
        self.write([self.row(1, seconds="nan"), ["incomplete"], self.row("wrong"),
                    self.row(2), self.row(3, loss=1e100)])
        events = list(self.follower.poll())
        rows = [event for event in events if isinstance(event, Scalars)]
        self.assertEqual([event.step for event in rows], [1, 2, 3])
        self.assertNotIn("timing/step_seconds", rows[0].values)
        self.assertIn("train/loss", rows[0].values)
        self.assertNotIn("train/loss", rows[-1].values)  # Event scalar is float32.
        self.assertEqual(len(self.warnings), 2)

    def test_empty_new_file_can_receive_header_and_first_update_later(self):
        self.path.touch()
        self.assertEqual(list(self.follower.poll()), [Reset()])
        self.write([self.row(1)])
        rows = [event for event in self.follower.poll() if isinstance(event, Scalars)]
        self.assertEqual([event.step for event in rows], [1])

    def test_foreign_schema_is_refused(self):
        self.path.write_text("step,other\n1,2\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Small/v1"):
            list(self.follower.poll())


if __name__ == "__main__":
    unittest.main()
