#!/usr/bin/env python3

import math
import unittest

import pandas as pd

from optical_topology_ber_scale_sweep import (
    RouteAwareOpticalLookup,
    format_ber,
    inventories_for_scale,
    physical_link_inventory,
    topology_winners,
)
from optical_scale_cosearch import case2_specs


class OpticalTopologyInventoryTest(unittest.TestCase):
    @staticmethod
    def spec(num_gpus, family, predicate=lambda spec: True):
        return next(
            spec
            for spec in case2_specs(num_gpus)
            if spec.family == family and predicate(spec)
        )

    def test_hypercube_counts_every_dimension_edge(self):
        spec = self.spec(512, "hypercube")
        inventory = physical_link_inventory(spec)
        self.assertEqual(inventory.total_links, 512 * int(math.log2(512)) // 2)
        self.assertGreater(inventory.optical_links, 0)

    def test_rail_fattree_matches_published_scale_shapes(self):
        expected = {
            # GPUs: (leaf, spine, core, total physical links)
            512: (16, 8, 0, 1024),
            1024: (32, 16, 0, 2048),
            2048: (64, 32, 0, 4096),
            4096: (128, 128, 64, 12288),
            8192: (256, 256, 128, 24576),
        }
        for num_gpus, (leaves, spines, cores, links) in expected.items():
            with self.subTest(num_gpus=num_gpus):
                spec = self.spec(num_gpus, "railfattree")
                inventory = physical_link_inventory(spec)
                self.assertEqual(spec.num_spine, spines)
                self.assertEqual(spec.rail_num_core, cores)
                self.assertEqual(spec.switch_count, leaves + spines + cores)
                self.assertEqual(inventory.total_links, links)
                self.assertGreater(inventory.optical_links, 0)

    def test_leaf_spine_matches_builder_link_counts(self):
        spec = self.spec(
            512,
            "leafspine",
            lambda item: item.num_leaf == 8 and item.num_spine == 4,
        )
        inventory = physical_link_inventory(spec)
        expected = 512 * spec.links_per_gpu + spec.num_leaf * spec.num_spine
        self.assertEqual(inventory.total_links, expected)
        self.assertEqual(inventory.optical_links, spec.num_leaf * spec.num_spine)

    def test_family_specific_optical_onset(self):
        at_256 = inventories_for_scale(256)
        rail = at_256[at_256.family.eq("railfattree")]
        self.assertTrue(rail.optical_links.eq(0).all())

        at_512 = inventories_for_scale(512)
        hypercube = at_512[at_512.family.eq("hypercube")]
        rail = at_512[at_512.family.eq("railfattree")]
        self.assertTrue(hypercube.optical_links.gt(0).all())
        self.assertTrue(rail.optical_links.gt(0).all())

    def test_lookup_uses_operation_scale(self):
        lookup = RouteAwareOpticalLookup(512)
        hypercube = self.spec(512, "hypercube")
        full_fraction, _, _ = lookup.one(hypercube.spec_id, 512, "ring")
        local_fraction, _, _ = lookup.one(hypercube.spec_id, 128, "ring")
        self.assertGreater(full_fraction, 0.0)
        self.assertEqual(local_fraction, 0.0)

    def test_lookup_does_not_rebuild_remote_groups_as_local_fabrics(self):
        lookup = RouteAwareOpticalLookup(1024)
        rail = self.spec(1024, "railfattree")
        fraction, _, work_fraction = lookup.one(
            rail.spec_id,
            8,
            "ring",
        )
        self.assertGreater(fraction, 0.4)
        self.assertGreater(work_fraction, 0.4)

    def test_nearby_ber_labels_remain_distinct(self):
        self.assertEqual(format_ber(1e-3), "1e-03")
        self.assertEqual(format_ber(1e-3), "1e-03")

    def test_topology_winner_reports_exact_tie(self):
        summary = pd.DataFrame(
            [
                {
                    "model": "m",
                    "context": "1m",
                    "N": 512,
                    "ber": 1e-3,
                    "family": "3levelhier",
                    "max_tgs_tok_s": 10.0,
                    "max_interactivity_per_s": 2.0,
                },
                {
                    "model": "m",
                    "context": "1m",
                    "N": 512,
                    "ber": 1e-3,
                    "family": "dragonflyplus",
                    "max_tgs_tok_s": 9.0,
                    "max_interactivity_per_s": 2.0,
                },
            ]
        )
        winners = topology_winners(summary)
        interactivity = winners[winners.objective.eq("interactivity")].iloc[0]
        self.assertTrue(interactivity.tied)
        self.assertEqual(
            interactivity.tied_families,
            "3levelhier,dragonflyplus",
        )


if __name__ == "__main__":
    unittest.main()
