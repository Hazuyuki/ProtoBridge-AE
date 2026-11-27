#!/usr/bin/env python3

import math
import unittest

import pandas as pd

from run_case1_h200_surrogate import (
    CASE1_GPUS,
    CASE1_STRATEGIES,
    DEFAULT_OUTPUT_TOKENS,
    ENDPOINT_BANDWIDTH_GBPS,
    LINK_RATE_GBPS,
    LINKS_PER_GPU,
    Case1Spec,
    _valid_design_candidates,
    _controlled_gain,
    canonical_specs,
    decode_communication,
    colocated_tpot_with_prefill_us,
    end_to_end_tgs_per_gpu,
    kv_transfer_us,
    prefill_communication,
)
import apply_serving_roofline as serving
from paper_dse_figures import pool_batch_summary
from pdsplit_strategies import STRATEGIES
from plot_case1_h200_surrogate import apply_packet_adjustments
from prefill_bulk_model import load_profile as load_surrogate_profile
from serving_parallelism import load_parallelism_profile, parallel_variants
from serving_roofline import load_model_profile
from topo_grammar import enumerate_128gpu_specs


class Case1H200ProfileTest(unittest.TestCase):
    def test_pool_allowed_summary_keeps_no_pool_option(self):
        rows = []
        common = {
            "model": "glm-5.2",
            "context": "1m",
            "batch": 1,
            "status": "ok",
            "pool_content": "kv",
            "pool_storage_gb": 0.0,
            "pool_required_gb": 0.0,
        }
        rows.append(
            {
                **common,
                "pool_tier": "none",
                "tgs_tok_s": 100.0,
            }
        )
        rows.append(
            {
                **common,
                "pool_tier": "hbf",
                "pool_storage_gb": 0.0,
                "pool_required_gb": 0.0,
                "tgs_tok_s": 200.0,
            }
        )
        rows.append(
            {
                **common,
                "pool_tier": "hbf",
                "pool_storage_gb": 10.0,
                "pool_required_gb": 10.0,
                "tgs_tok_s": 80.0,
            }
        )
        summary = pool_batch_summary(pd.DataFrame(rows))
        row = summary[
            (summary["model"] == "glm-5.2") & (summary["batch"] == 1)
        ].iloc[0]
        self.assertEqual(row["best_no_pool_tgs"], 100.0)
        self.assertEqual(row["best_pool_tgs"], 200.0)
        self.assertEqual(row["best_active_pool_tgs"], 80.0)

    def test_controlled_gain_ignores_zero_storage_pool_row(self):
        keys = {
            "model": "glm-5.2",
            "spec_id": "topo027",
            "context": "1m",
            "batch": 1,
            "strategy": "tp_full",
            "pcp": 1,
            "dcp": 1,
            "moe_backend": "none",
            "pool_content": "kv",
            "pool_fanout": "sidecar",
            "pool_required_gb": 0.0,
            "pool_kv_handoff_fraction": 0.0,
            "ttft_us": 10.0,
            "tpot_us": 10.0,
            "interactivity_per_s": 100.0,
        }
        rows = [
            {
                **keys,
                "pool_tier": "none",
                "pool_nodes": 0,
                "pool_storage_gb": 0.0,
                "tgs_tok_s": 100.0,
            },
            {
                **keys,
                "pool_tier": "hbf",
                "pool_nodes": 1,
                "pool_storage_gb": 0.0,
                "tgs_tok_s": 999.0,
            },
            {
                **keys,
                "pool_tier": "hbf",
                "pool_nodes": 2,
                "pool_storage_gb": 10.0,
                "pool_required_gb": 10.0,
                "pool_kv_handoff_fraction": 1.0,
                "tgs_tok_s": 110.0,
                "interactivity_per_s": 110.0,
            },
        ]
        result = _controlled_gain(pd.DataFrame(rows), "glm-5.2")
        self.assertIsNotNone(result)
        self.assertEqual(result["pool_nodes"], 2)
        self.assertEqual(result["pool_tgs_tok_s"], 110.0)

    def test_noop_pool_configurations_are_removed(self):
        candidates = pd.DataFrame(
            [
                {"pool_tier": "none", "pool_content": "none", "pool_nodes": 0},
                {"pool_tier": "hbf", "pool_content": "none", "pool_nodes": 8},
                {"pool_tier": "hbf", "pool_content": "kv", "pool_nodes": 8},
            ]
        )
        filtered = _valid_design_candidates(candidates)
        self.assertEqual(len(filtered), 2)
        self.assertFalse(
            ((filtered["pool_tier"] == "hbf") & (filtered["pool_content"] == "none")).any()
        )

    def test_fixed_endpoint_budget(self):
        self.assertEqual(CASE1_GPUS, 128)
        for source in enumerate_128gpu_specs(128):
            spec = Case1Spec(source)
            self.assertEqual(spec.links_per_gpu, LINKS_PER_GPU)
            self.assertEqual(LINK_RATE_GBPS, 200.0)
            self.assertEqual(ENDPOINT_BANDWIDTH_GBPS, 3600.0)
            self.assertLessEqual(spec.bw_eff_gbps, ENDPOINT_BANDWIDTH_GBPS)

    def test_rebuild_keeps_endpoint_budget(self):
        source = next(
            spec for spec in enumerate_128gpu_specs(128)
            if spec.family == "fattree"
        )
        rebuilt = Case1Spec(source).rebuild_at(64)
        self.assertEqual(rebuilt.links_per_gpu, 18)
        self.assertEqual(rebuilt.bw_eff_gbps, 3600.0)

    def test_old_link_profiles_collapse(self):
        source = enumerate_128gpu_specs(128)
        hypercubes = [spec.spec_id for spec in source if spec.family == "hypercube"]
        canonical = canonical_specs(hypercubes)
        self.assertEqual(len(canonical), 1)

    def test_single_switch_is_excluded(self):
        source = enumerate_128gpu_specs(128)
        switched = [spec.spec_id for spec in source if spec.family == "switched"]
        self.assertEqual(canonical_specs(switched), {})

    def test_unrealizable_direct_degree_is_rejected(self):
        fullmesh = next(
            spec for spec in enumerate_128gpu_specs(128)
            if spec.family == "fullmesh"
        )
        self.assertFalse(Case1Spec(fullmesh).feasible)

    def test_end_to_end_tgs_counts_input_and_output_tokens(self):
        self.assertEqual(DEFAULT_OUTPUT_TOKENS, 1024)
        self.assertAlmostEqual(
            end_to_end_tgs_per_gpu(
                input_tokens=1024,
                output_tokens=1024,
                prefill_time_us=1_000_000.0,
                decode_time_us=1_000_000.0,
                replicas=1,
                batch=1,
                gpus=1,
            ),
            1024.0,
        )

    def test_disaggregated_tgs_pipelines_prefill_and_decode(self):
        colocated = end_to_end_tgs_per_gpu(
            input_tokens=1024,
            output_tokens=1024,
            prefill_time_us=1_000_000.0,
            decode_time_us=500_000.0,
            replicas=1,
            batch=1,
            gpus=1,
        )
        disaggregated = end_to_end_tgs_per_gpu(
            input_tokens=1024,
            output_tokens=1024,
            prefill_time_us=1_000_000.0,
            decode_time_us=500_000.0,
            replicas=1,
            batch=1,
            gpus=1,
            disaggregated=True,
        )
        self.assertAlmostEqual(colocated, 2048.0 / 1.5)
        self.assertAlmostEqual(disaggregated, 2048.0)

    def test_disaggregated_tgs_uses_independent_phase_rates(self):
        without_transfer_limit = end_to_end_tgs_per_gpu(
            input_tokens=1000,
            output_tokens=1000,
            prefill_time_us=2_000_000.0,
            decode_time_us=1_000_000.0,
            gpus=128,
            disaggregated=True,
            prefill_replicas=12,
            decode_replicas=4,
            prefill_batch=4,
            decode_batch=8,
        )
        transfer_limited = end_to_end_tgs_per_gpu(
            input_tokens=1000,
            output_tokens=1000,
            prefill_time_us=2_000_000.0,
            decode_time_us=1_000_000.0,
            gpus=128,
            disaggregated=True,
            prefill_replicas=12,
            decode_replicas=4,
            prefill_batch=4,
            decode_batch=8,
            kv_transfer_time_us=250_000.0,
        )
        self.assertAlmostEqual(without_transfer_limit, 375.0)
        self.assertAlmostEqual(transfer_limited, 250.0)

    def test_case1_contains_independent_phase_replica_allocations(self):
        strategy = CASE1_STRATEGIES["pd_ind_tp8x12_tp8x4"]
        self.assertEqual(strategy["P"], 96)
        self.assertEqual(strategy["D"], 32)

    def test_colocated_tpot_includes_prefill_service(self):
        self.assertAlmostEqual(
            colocated_tpot_with_prefill_us(100.0, 1023.0, 1023),
            101.0,
        )

    def test_context_sharded_prefill_preserves_the_persistent_kv_capacity(self):
        import apply_serving_roofline as roofline
        model = load_model_profile("glm-5.2")
        strategy = STRATEGIES["tp16_full"]
        parallel = load_parallelism_profile()
        variant = next(v for v in parallel_variants(strategy, model, parallel)
                       if v.pcp == 16 and v.dcp == 16)
        row = pd.Series({"model": "glm-5.2", "context": "1m", "batch": 64,
                         "strategy": "tp16_full", "family": "railfattree"})
        spec = canonical_specs(["topo061"])["topo061"]
        profile = load_surrogate_profile()
        prefill = prefill_communication(row, strategy, variant, spec, profile,
                                        chunk_tokens=8192, input_tokens=8192,
                                        kv_context_tokens=1_048_576)
        decode = decode_communication(row, strategy, variant, spec, profile, 1023)
        result = roofline._evaluate(
            row, strategy, variant, prefill, decode, 0.0, "none", 0, "none",
            "sidecar", parallel, pool_bandwidth_cap_fn=lambda n: n * 450,
            decode_steps=1023, prefill_batch=64, prefill_chunk_tokens=8192,
            prefill_input_tokens=8192, kv_context_tokens=1_048_576,
            prefill_kv_shards=variant.pcp,
        )
        # With identical context and batch, PCP/DCP store the same total KV.
        # Only replicated attention weights differ between the two phases.
        attention_replication = model.attention_weight_params * (1 - 1 / 16) / 1e9
        self.assertAlmostEqual(result["prefill_mem_needs_gb"] -
                               result["decode_mem_needs_gb"], attention_replication)
        self.assertGreater(result["prefill_mem_needs_gb"], 141.0)
        self.assertLess(result["prefill_mem_needs_gb"], 4096.0 + 141.0)
        self.assertEqual(result["status"], "ok")

    def test_prefill_communication_counts_the_full_chunked_batch(self):
        spec = canonical_specs(["topo061"])["topo061"]
        strategy = STRATEGIES["tp16_full"]
        model = load_model_profile("glm-5.2")
        variant = next(
            item
            for item in parallel_variants(
                strategy, model, load_parallelism_profile()
            )
            if item.pcp == 16 and item.dcp == 16
        )
        profile = load_surrogate_profile()
        base = {
            "model": "glm-5.2",
            "context": "1m",
            "strategy": "tp16_full",
        }
        batch_one = prefill_communication(
            pd.Series({**base, "batch": 1}),
            strategy,
            variant,
            spec,
            profile,
        )
        batch_64 = prefill_communication(
            pd.Series({**base, "batch": 64}),
            strategy,
            variant,
            spec,
            profile,
        )
        self.assertGreater(batch_64["total_us"], batch_one["total_us"])

    def test_prefill_communication_separates_input_from_kv_context(self):
        spec = canonical_specs(["topo061"])["topo061"]
        strategy = STRATEGIES["tp16_full"]
        model = load_model_profile("glm-5.2")
        variant = next(
            item
            for item in parallel_variants(
                strategy, model, load_parallelism_profile()
            )
            if item.pcp == 16 and item.dcp == 16
        )
        row = pd.Series(
            {
                "model": "glm-5.2",
                "context": "1m",
                "batch": 1,
                "strategy": "tp16_full",
            }
        )
        profile = load_surrogate_profile()
        short = prefill_communication(
            row,
            strategy,
            variant,
            spec,
            profile,
            chunk_tokens=8192,
            input_tokens=8192,
            kv_context_tokens=1_048_576,
        )
        full = prefill_communication(
            row,
            strategy,
            variant,
            spec,
            profile,
            chunk_tokens=8192,
            input_tokens=1_048_576,
            kv_context_tokens=1_048_576,
        )
        self.assertLess(short["total_us"], full["total_us"])

    def test_chunked_evaluation_separates_request_ttft_from_batch_completion(self):
        row = pd.Series(
            {
                "model": "glm-5.2",
                "context": "1m",
                "batch": 32,
                "strategy": "tp8_full",
                "pool_tier": "none",
                "pool_content": "none",
                "pool_nodes": 0,
                "pool_fanout": "sidecar",
            }
        )
        strategy = STRATEGIES["tp8_full"]
        model = load_model_profile("glm-5.2")
        variant = next(
            item
            for item in parallel_variants(
                strategy, model, load_parallelism_profile()
            )
            if item.pcp == 8 and item.dcp == 8
        )
        spec = canonical_specs(["topo027"])["topo027"]
        profile = load_surrogate_profile()
        prefill = prefill_communication(
            row, strategy, variant, spec, profile, chunk_tokens=8192
        )
        decode = decode_communication(
            row, strategy, variant, spec, profile, 1023
        )
        result = serving._evaluate(
            row,
            strategy,
            variant,
            prefill,
            decode,
            0.0,
            "none",
            0,
            "none",
            "sidecar",
            load_parallelism_profile(),
            pool_bandwidth_cap_fn=lambda active: 1e12,
            decode_steps=1023,
            prefill_batch=32,
            prefill_chunk_tokens=8192,
        )
        self.assertEqual(result["prefill_chunks_per_request"], 128)
        self.assertEqual(result["prefill_total_chunks"], 4096)
        self.assertLess(result["ttft_us"], result["prefill_total_us"])

    def test_kv_transfer_counts_batch_for_every_replica(self):
        spec = canonical_specs(["topo061"])["topo061"]
        strategy = STRATEGIES["pd_64_64"]
        base = {
            "model": "glm-5.2",
            "context": "1m",
            "strategy": "pd_64_64",
            "pool_tier": "hbf",
            "pool_content": "kv",
        }
        batch_one = kv_transfer_us(
            pd.Series({**base, "batch": 1}), strategy, spec
        )
        batch_64 = kv_transfer_us(
            pd.Series({**base, "batch": 64}), strategy, spec
        )
        self.assertTrue(
            math.isclose(batch_64, 64.0 * batch_one, rel_tol=1e-12)
        )

    def test_colocated_execution_has_no_kv_handoff(self):
        spec = canonical_specs(["topo061"])["topo061"]
        strategy = STRATEGIES["tp16_full"]
        row = pd.Series(
            {
                "model": "glm-5.2",
                "context": "1m",
                "batch": 32,
                "strategy": "tp16_full",
                "pool_tier": "hbf",
                "pool_content": "kv",
            }
        )
        self.assertEqual(kv_transfer_us(row, strategy, spec), 0.0)

    def test_stale_packet_adjustment_is_not_applied_by_point_id(self):
        front = pd.DataFrame(
            [
                {
                    "point_id": "G1",
                    "model": "glm-5.2",
                    "interactivity_per_s": 35.0,
                    "tgs_tok_s": 2_800.0,
                }
            ]
        )
        stale = pd.DataFrame(
            [
                {
                    "point_id": "G1",
                    "model": "glm-5.2",
                    "interactivity_surrogate_per_s": 37.0,
                    "tgs_surrogate_tok_s": 82_000.0,
                    "interactivity_protobridge_per_s": 36.0,
                    "tgs_protobridge_tok_s": 81_000.0,
                }
            ]
        )
        adjusted = apply_packet_adjustments(front, stale)
        self.assertEqual(adjusted.loc[0, "tgs_tok_s"], 2_800.0)


if __name__ == "__main__":
    unittest.main()
