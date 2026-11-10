"""Fast launcher checks without model construction or filesystem writes."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest import mock

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

import train


class LayoutBoundaryTests(unittest.TestCase):
    def test_default_paths_are_inside_this_version(self):
        with mock.patch.object(train, "connect_shared") as connect, \
                mock.patch.object(train, "get_views", return_value=(object(), object())), \
                mock.patch.object(train, "execute", return_value=0) as execute:
            self.assertEqual(train.main(["--cache", str(HERE / "tests/_scratch/cache"),
                                         "--inspect"]), 0)
        args = execute.call_args.args[0]
        self.assertEqual(args.base_parent, HERE / "cache_reader")
        self.assertEqual(args.small_config, HERE / "configs/model_small.json")
        self.assertEqual(args.run, HERE / "runs/vq-vae-small-v1-epoch1-01")
        self.assertEqual(connect.call_args.args[0], HERE / "cache_reader")

    def test_redirected_runs_root_is_rejected_before_any_output(self):
        self.assert_redirected_root_rejected("runs", "inside experiment/small/v1/runs/")

    def test_redirected_data_root_is_rejected_before_any_output(self):
        self.assert_redirected_root_rejected("data", "data")

    def assert_redirected_root_rejected(self, directory, message):
        # Model a Windows junction without requiring symlink creation rights.
        runs = HERE / "runs"
        redirected = HERE / directory
        outside = HERE.parent / ("redirected-test-" + directory)
        original_resolve = Path.resolve

        def redirected_resolve(path, *args, **kwargs):
            resolved = original_resolve(path, *args, **kwargs)
            if resolved.is_relative_to(redirected):
                return outside / resolved.relative_to(redirected)
            return resolved

        args = SimpleNamespace(run=runs / "test-junction", inspect=True,
                               small_config=HERE / "configs/model_small.json",
                               disable_moe=False, effective_batch=384)
        cache = SimpleNamespace(root=HERE / "tests/_scratch/cache", identity="cache-fixture")
        view = mock.MagicMock(identity="view-fixture")
        view.__len__.return_value = 1
        settings = dict(transformer_config=dict(num_layers=6), d_model=512, use_moe=True)
        with mock.patch.object(Path, "resolve", autospec=True,
                               side_effect=redirected_resolve), \
                mock.patch.object(Path, "mkdir") as mkdir, \
                mock.patch.object(Path, "write_text") as write_text, \
                mock.patch.object(train, "model_settings", return_value=settings):
            with self.assertRaisesRegex(ValueError, message):
                train.execute(args, cache, view, view)
        mkdir.assert_not_called()
        write_text.assert_not_called()


if __name__ == "__main__":
    unittest.main()
