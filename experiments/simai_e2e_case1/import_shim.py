import sys
sys.path.insert(0, "/share_data/zhuyu/ns-3.47/scripts")
import serving_roofline as _sr
_orig = _sr.strategy_resources
def _safe(*a, **k):
    try:
        return _orig(*a, **k)
    except ValueError:
        return {"configured_p_gpus": 0, "configured_d_gpus": 0,
                "prefill_replicas": 0, "decode_replicas": 0}
_sr.strategy_resources = _safe
import topo_grammar as _tg
from dataclasses import fields as _fields, fields
# TopoSpec lost rail_* attrs in the Oct-7 edit; Case1Spec (Aug-20, untracked)
# still reads them. Restore defaults so the Aug-20 interface works.
for _attr, _default in [("rail_count", 0), ("rail_nodes_per_leaf", 0),
                        ("rail_links_per_spine", 0), ("rail_num_core", 0)]:
    if not hasattr(_tg.TopoSpec, _attr):
        setattr(_tg.TopoSpec, _attr, _default)
import run_case1_h200_surrogate as _rc
Case1Spec = _rc.Case1Spec
