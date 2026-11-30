import unittest

from scripts.ae.serving.topo_grammar import enumerate_128gpu_specs
from scripts.ae.serving.pool_evaluation import _pool_fabric_bandwidth_cap


class CaseOneRailTest(unittest.TestCase):
    def setUp(self):
        self.specs = enumerate_128gpu_specs(128)
        self.lookup = {spec.spec_id: spec for spec in self.specs}

    def test_existing_ids_remain_stable(self):
        self.assertEqual(self.lookup["topo024"].family, "switched")
        self.assertEqual(self.lookup["topo027"].family, "nvl72")

    def test_rail_is_appended_and_feasible(self):
        rail = self.lookup["topo061"]
        self.assertEqual(rail.family, "railfattree")
        self.assertTrue(rail.feasible)
        self.assertEqual(rail.links_per_gpu, 1)

    def test_rail_pool_bandwidth_uses_one_link_per_gpu(self):
        row = {"family": "railfattree", "spec_id": "topo061"}
        self.assertEqual(_pool_fabric_bandwidth_cap(row, 16), 600.0)


if __name__ == "__main__":
    unittest.main()
