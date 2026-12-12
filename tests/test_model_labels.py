import unittest
from shelf_audit.model_labels import foreground_indices


class LabelContractTests(unittest.TestCase):
    def test_background_is_never_counted_as_product(self):
        self.assertEqual(foreground_indices([0, 1, 0, 1]), [0, 2])
        self.assertEqual(foreground_indices([1, 1]), [])

    def test_unexpected_slot_is_rejected(self):
        for labels in ([2], [-1], [.5]):
            with self.assertRaises(ValueError):
                foreground_indices(labels)
