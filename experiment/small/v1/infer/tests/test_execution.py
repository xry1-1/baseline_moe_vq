"""Atomic inference transactions and label-independent actor boundary."""
import json
from pathlib import Path
import sys
import unittest
import uuid
from unittest.mock import patch
import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))


class TransactionTests(unittest.TestCase):
    def root(self):
        path = HERE / 'tests/_scratch' / uuid.uuid4().hex
        path.mkdir(parents=True)
        return path

    def test_committed_cursor_and_state_survive_orphaned_next_chunk(self):
        from recorder import Recorder
        root = self.root()
        rec = Recorder(root, {'job': 'fixture'})
        rec.commit(0, {'prediction': np.array([1.], np.float32)}, {'case': 0},
                   {'cursor': 1, 'memory': [2], 'metrics': {'count': 1}})
        # A crash before the pointer commit must not advance the cursor.
        np.savez(root / 'chunks/case-00000001.npz', prediction=np.array([99]))
        resumed = Recorder(root, {'job': 'fixture'})
        self.assertEqual(resumed.state['cursor'], 1)
        self.assertEqual(resumed.state['memory'], [2])
        resumed.commit(1, {'prediction': np.array([2.])}, {'case': 1},
                       {'cursor': 2, 'memory': [2, 3], 'metrics': {'count': 2}})
        self.assertEqual(len(list(resumed.chunks())), 2)
        self.assertEqual(len(list((root / 'states').glob('*.pt'))), 1)

    def test_changed_binding_and_corrupt_committed_prediction_rejected(self):
        from recorder import Recorder
        root = self.root()
        rec = Recorder(root, {'job': 'fixture'})
        rec.commit(0, {'prediction': np.array([1.])}, {}, {'cursor': 1})
        with self.assertRaises(ValueError):
            Recorder(root, {'job': 'different'})
        (root / 'chunks/case-00000000.npz').write_bytes(b'corrupt')
        with self.assertRaises(ValueError):
            Recorder(root, {'job': 'fixture'})

    def test_actor_has_no_target_or_unobserved_values(self):
        from run import actor_input
        row = dict(x=np.arange(1024, dtype=np.float32).reshape(2,512),
                   x_valid=np.ones((2,512), bool), observed_mask=np.ones((2,512), bool),
                   y=np.array([999]), label=1, anomaly_labels=np.array([1]))
        row['observed_mask'][:, :32] = False
        original = actor_input(row)
        row['x'][:, :32] = -1e30
        row['y'][:] = -999
        row['label'] = 0
        changed = actor_input(row)
        self.assertEqual(set(original), {'x', 'valid', 'observed'})
        for key in original:
            np.testing.assert_array_equal(original[key], changed[key])

    def test_live_collector_retries_if_writer_reclaims_old_state(self):
        from recorder import Recorder
        root=self.root()
        writer=Recorder(root,{'job':'live'})
        writer.commit(0,{'prediction':np.array([1])},{},{'cursor':1})
        old=root/writer.pointer['path']
        original=Path.open
        moved=[False]
        def raced(path,*args,**kwargs):
            if path==old and not moved[0]:
                moved[0]=True
                writer.commit(1,{'prediction':np.array([2])},{},{'cursor':2})
                raise FileNotFoundError(str(path))
            return original(path,*args,**kwargs)
        with patch.object(Path,'open',raced):
            reader=Recorder(root,{'job':'live'})
        self.assertTrue(moved[0])
        self.assertEqual(reader.state['cursor'],2)


if __name__ == '__main__':
    unittest.main()
