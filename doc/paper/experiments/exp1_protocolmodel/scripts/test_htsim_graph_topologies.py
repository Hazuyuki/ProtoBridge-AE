#!/usr/bin/env python3

import importlib.util
import sys
import tempfile
import unittest
from collections import deque
from pathlib import Path


SCRIPT = Path(__file__).with_name("run_exp1_7_astra_matrix.py")
SPEC = importlib.util.spec_from_file_location("astra_matrix", SCRIPT)
ASTRA_MATRIX = importlib.util.module_from_spec(SPEC)
assert SPEC.loader is not None
sys.modules[SPEC.name] = ASTRA_MATRIX
SPEC.loader.exec_module(ASTRA_MATRIX)
Case = ASTRA_MATRIX.Case


def make_case(platform: str, ranks: int, bandwidth_gbps: float) -> Case:
    return Case(
        platform=platform,
        config="test",
        collective="allreduce",
        algorithm="ring",
        protocol="test",
        num_ranks=ranks,
        topologies=("Ring",),
        dimensions=(ranks,),
        bandwidth_gbps=bandwidth_gbps,
        latency_ns=100.0 if platform != "c500" else 5000.0,
        implementation="ring",
        data_size=1024,
        reference_latency_us=1.0,
    )


def distances(ranks: int, links: list[tuple[int, int, float, float]], src: int):
    adjacency = [set() for _ in range(ranks)]
    for left, right, _, _ in links:
        if left < ranks and right < ranks:
            adjacency[left].add(right)
            adjacency[right].add(left)
    result = [-1] * ranks
    result[src] = 0
    pending = deque([src])
    while pending:
        node = pending.popleft()
        for peer in adjacency[node]:
            if result[peer] < 0:
                result[peer] = result[node] + 1
                pending.append(peer)
    return result


class HTSimGraphTopologyTest(unittest.TestCase):
    def test_c500_is_direct_full_mesh(self):
        switches, links = ASTRA_MATRIX.htsim_graph_links(
            make_case("c500", 4, 512.0)
        )
        self.assertEqual(switches, 0)
        self.assertEqual(len(links), 6)
        self.assertEqual(
            {(left, right) for left, right, _, _ in links},
            {(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)},
        )
        self.assertTrue(all(bandwidth == 512.0 for _, _, bandwidth, _ in links))

    def test_c500_eight_gpu_uses_host_path(self):
        switches, links = ASTRA_MATRIX.htsim_graph_links(
            make_case("c500", 8, 512.0)
        )
        self.assertEqual(switches, 2)
        self.assertEqual(len(links), 21)
        self.assertIn((8, 9, 1024.0, 500.0), links)
        for base, host_switch in ((0, 8), (4, 9)):
            self.assertEqual(
                sum(
                    left in range(base, base + 4)
                    and right in range(base, base + 4)
                    for left, right, _, _ in links
                ),
                6,
            )
            self.assertEqual(
                sum(
                    left in range(base, base + 4) and right == host_switch
                    for left, right, _, _ in links
                ),
                4,
            )

    def test_ub_has_row_column_routes_and_direct_ring(self):
        switches, links = ASTRA_MATRIX.htsim_graph_links(
            make_case("ub", 64, 448.0)
        )
        self.assertEqual(switches, 0)
        self.assertEqual(len(links), 448)
        endpoints = {
            frozenset((left, right))
            for left, right, _, _ in links
        }
        for rank in range(64):
            self.assertIn(frozenset((rank, (rank + 1) % 64)), endpoints)
            path_lengths = distances(64, links, rank)
            self.assertTrue(all(0 <= length <= 2 for length in path_lengths))
        self.assertTrue(all(bandwidth == 448.0 for _, _, bandwidth, _ in links))

    def test_nvl72_has_eighteen_planes(self):
        switches, links = ASTRA_MATRIX.htsim_graph_links(
            make_case("nvl72", 72, 7200.0)
        )
        self.assertEqual(switches, 18)
        self.assertEqual(len(links), 72 * 18)
        self.assertTrue(all(bandwidth == 400.0 for _, _, bandwidth, _ in links))
        for rank in range(72):
            self.assertEqual(
                sum(left == rank for left, _, _, _ in links),
                18,
            )
        for plane in range(18):
            switch = 72 + plane
            self.assertEqual(
                sum(right == switch for _, right, _, _ in links),
                72,
            )

    def test_graph_file_declares_generated_link_count(self):
        case = make_case("ub", 64, 448.0)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "ub.graph"
            ASTRA_MATRIX.write_htsim_graph_topology(path, case)
            lines = path.read_text().splitlines()
        self.assertEqual(lines[:5], [
            "HTSIM_GRAPH 1",
            "Hosts 64",
            "Switches 0",
            "QueuePackets 32768",
            "Links 448",
        ])
        self.assertEqual(len(lines), 5 + 448)


if __name__ == "__main__":
    unittest.main()
