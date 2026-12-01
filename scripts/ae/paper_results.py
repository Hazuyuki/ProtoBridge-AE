"""Write a figure-by-figure index from the measurements of a paper AE run."""
import csv
import json
import statistics
from pathlib import Path
from tempfile import TemporaryDirectory

import reproduce as ae
from reproduce_surrogate_and_g1 import three_seed_ranking
from replay_pool_points import DESIGN, METRICS


# Each CSV entry names the columns identifying a point and the values to compare.
# An empty metric list retains every non-key column. JSON entries select subtrees.
FIGURE_TABLES = {
    6: (
        ("mechanisms/formula-validation.csv", "mechanism size_mib", ""),
        ("mechanisms/formula-ablation.csv", "mechanism", "full_mape_pct without_term_mape_pct"),
        ("mechanisms/contention.csv", "size_mib offered_load burst_packets phase", ""),
        ("mechanisms/joint_validation.csv", "size_mib", ""),
        ("mechanisms/joint-mape.json", "", ""),
    ),
    7: (("fig07/algo.csv", "algo", "latency_bandwidth_mape_pct surrogate_mape_pct"),
        ("fig07/data_size.csv", "data_size", "latency_bandwidth_mape_pct surrogate_mape_pct"),
        ("fig07/predictions.csv", "config_id", "actual_us latency_bandwidth_us surrogate_us "
                                            "latency_bandwidth_ape_pct surrogate_ape_pct")),
    9: (
        ("figures/fidelity-summary.json", "", "models"),
        ("h200/details.csv", "config data_size_bytes", "sim_time_us reference_latency_us error_pct published_point"),
        ("platforms/c500/details.csv", "rc_generation collective num_gpus data_size_bytes", "sim_time_us reference_latency_us error_pct"),
        ("platforms/nvl72/details.csv", "data_size_bytes", "sim_time_us reference_latency_us error_pct"),
        ("ub/paired-latencies.csv", "collective data_size_bytes", "sim_time_us real_time_us error_pct"),
        ("baselines/astra/calibrated.csv", "backend platform config data_size_bytes", "status reference_latency_us latency_us error_pct"),
    ),
    11: (
        ("fig11/predictions.csv", "config_id", "actual_us surrogate_us lbw_us ape_pct repeats"),
        ("fig11/ranks.csv", "config_id", "actual_us_rank surrogate_us_rank"),
        ("fig11/summary.json", "", "mape_pct p95_ape_pct correct_pairs comparable_pairs ranking_accuracy_pct"),
    ),
    12: (
        ("fig12/accuracy.csv", "model", "mape_pct global_rank_pct comparable_pairs correct_pairs "
         "within_group_rank_pct within_group_pairs within_group_correct within_group_prediction_ties "
         "original_mape_pct matches_original_2dp"),
        ("fig12/test-predictions.csv", "config_id", ""),
        ("fig12/holdouts.csv", "held_out model", "mape_pct"),
        ("fig12/budgets.csv", "model target_budget_pct", ""),
        ("fig12/budget-summary.csv", "model", ""),
    ),
    13: (("simai/e2e.csv", "tp batch", ""), ("simai/summary.json", "", "paper_mape_pct")),
    14: (
        ("fig14/designs.csv", " ".join(DESIGN), " ".join(METRICS)),
        ("fig14/frontier.csv", " ".join(DESIGN), " ".join(METRICS)),
        ("fig14/g1-selected.csv", "point", ""),
        ("headlines/g1/g1-summary.json", "", "g1_gains"),
    ),
    16: (("fig16/sensitivity.csv", "sweep value", ""),),
    17: (
        ("cpo/operations/operation_summary.csv", "model component profile",
         "operation_time_us operation_time_min_us operation_time_max_us retransmitted_packets "
         "operation_time_per_mib_us oe_operation_time_us speedup_vs_oe latency_normalized_to_oe"),
        ("cpo/operations/summary.json", "", "operations runs complete_runs profiles matching_reference_latency_and_counters"),
    ),
}
SUITE_TABLES = (("results.csv", "measurement", "paper measured matches_printed_precision"),)


def json_values(mapping, prefix=()):
    for name in sorted(mapping):
        value = mapping[name]
        path = (*prefix, name)
        if isinstance(value, dict):
            yield from json_values(value, path)
        else:
            yield "/".join(prefix), name, value


def g1_gains(summary):
    if "g1_gains" in summary:
        return summary["g1_gains"]
    # Previously exported summaries store the same two ratios under a different key.
    metrics = {"interactivity_per_s", "tgs_tok_s"}
    matches = [value for value in summary.values() if isinstance(value, dict) and value.keys() == metrics]
    if len(matches) != 1:
        raise ValueError("Expected one pair of Figure 14 G1 gain metrics")
    return matches[0]


def figure_values(out, figure):
    tables = SUITE_TABLES if figure == "suite" else FIGURE_TABLES[figure]
    for filename, keys, metrics in tables:
        if filename == "fig07/predictions.csv" and not (out / filename).exists():
            # Earlier Figure 7 outputs contain only the two panel tables.
            continue
        with (out / filename).open(newline="") as stream:
            if filename.endswith(".json"):
                data = json.load(stream)
                if metrics == "g1_gains":
                    data = {"g1_gains": g1_gains(data)}
                selected = {key: data[key] for key in metrics.split()} if metrics else data
                for group, metric, value in json_values(selected):
                    if filename == "figures/fidelity-summary.json" and metric in {
                            "configurations", "timedOutConfigurations", "unsupportedConfigurations"}:
                        continue
                    yield figure, filename, group, metric, value
                continue
            reader = csv.DictReader(stream)
            if filename == "fig07/predictions.csv":
                # Earlier per-configuration tables labeled their individual errors as MAPE.
                reader.fieldnames = [name.replace("_mape_pct", "_ape_pct") for name in reader.fieldnames]
            key_fields = keys.split()
            fields = metrics.split() or [name for name in (reader.fieldnames or ()) if name not in key_fields]
            seen = set()
            for row in sorted(reader, key=lambda entry: tuple(entry[key] for key in key_fields)):
                point = ", ".join(f"{key}={row[key]}" for key in key_fields)
                if point in seen:
                    raise ValueError(f"Duplicate configuration in {filename}: {point}")
                seen.add(point)
                for field in fields:
                    yield figure, filename, point, field, row[field]
            if not seen:
                raise ValueError(f"Empty figure output: {filename}")


def write_figure_results(out, figure=None):
    figures = (*FIGURE_TABLES, "suite") if figure is None else [figure]
    dest = out / "figure-results.csv" if figure is None else out / f"fig{figure:02d}/figure-results.csv"
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as temp:
        staged = Path(temp) / dest.name
        with staged.open("w", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(("figure", "output_file", "configuration", "metric", "value"))
            for number in figures:
                writer.writerows(figure_values(out, number))
        staged.replace(dest)
    print(dest)


def report(out, *, include_figure_results=False):
    def read(name):
        return json.loads((out / name).read_text())

    verification = read("headlines/verification.json")
    if not verification["all_checks_pass"]:
        raise ValueError("Surrogate accuracy or Figure 14 gain verification failed")
    surrogate = read("headlines/analysis/surrogate-summary.json")
    g1 = g1_gains(read("headlines/g1/g1-summary.json"))
    geometry = read("figures/fidelity-summary.json")["models"]
    operations = read("cpo/operations/summary.json")
    h200 = read("h200/coverage.json")
    with (out / "simai/e2e.csv").open() as stream:
        serving = list(csv.DictReader(stream))
    serving_cases = [(int(row["tp"]), int(row["batch"])) for row in serving]
    if sorted(serving_cases) != [(tp, batch) for tp in (8, 16, 32) for batch in (8, 32, 64)]:
        raise ValueError("Incomplete Figure 13 serving comparison")
    if (h200["runs"], h200["hardware_points"]) != (693, 230):
        raise ValueError("Incomplete Figure 9 H200 measurements")
    if operations["complete_runs"] != operations["runs"] or not operations["runs"]:
        raise ValueError("Incomplete Figure 17 operation measurements")
    for artifact in ("fig14/g1-selected.csv", "cpo/paper-operations/runs.csv", "cpo/operations/operation_summary.csv"):
        if not (out / artifact).is_file():
            raise FileNotFoundError(out / artifact)
    with (out / "fig14/g1-selected.csv").open() as stream:
        points = {row["point"]: row for row in csv.DictReader(stream)}
    for key, gain in g1.items():
        ratio = float(points["G1"][key]) / float(points["no-pool maximum"][key])
        if abs(gain - ratio) > 1e-9:
            raise ValueError(f"G1 replay and frontier disagree for {key}")
    rows = []

    def add(measurement, paper, value, evidence):
        if not (out / evidence).is_file():
            raise FileNotFoundError(out / evidence)
        places = len(paper.partition(".")[2])
        rows.append(dict(measurement=measurement, paper=paper, measured=value,
                         matches_printed_precision=round(value, places) == float(paper), evidence=evidence))

    joint_table = "mechanisms/joint_validation.csv"
    with (out / joint_table).open() as stream:
        joint = list(csv.DictReader(stream))
    for key, label, expected in (("cc", "contention", "0.01"), ("rc", "retry", "7.2")):
        error = statistics.mean(abs(float(r[f"oracle_joint_{key}"]) / float(r[f"ns_joint_{key}"]) - 1)
                                for r in joint) * 100
        add(f"Fig. 6 credit with {label} MAPE (%)", expected, error, joint_table)
    for group, printed in (
        ("algo", (("ring", "72.9", "10.6"), ("tree", "36.9", "15.1"), ("nvls", "58.5", "9.7"))),
        ("data_size", (("4096", "41.1", "9.1"), ("65536", "43.3", "7.1"),
                       ("1048576", "27.2", "14.0"), ("16777216", "74.2", "17.9"),
                       ("268435456", "98.2", "11.3"))),
    ):
        path = f"fig07/{group}.csv"
        if (out / path).is_file():
            with (out / path).open() as stream:
                measurements = {row[group]: row for row in csv.DictReader(stream)}
            for key, baseline, surrogate_error in printed:
                label = key.upper() if group == "algo" else f"{key} bytes"
                for name, paper, field in (("latency-bandwidth", baseline, "latency_bandwidth_mape_pct"),
                                           ("surrogate", surrogate_error, "surrogate_mape_pct")):
                    add(f"Fig. 7 {label} {name} MAPE (%)", paper, float(measurements[key][field]), path)
    for platform, value, baseline in (("h200", "17.76", "52.01"), ("c500", "10.33", "28.85"),
                                       ("nvl72", "1.76", "15.62"), ("ub", "2.77", "18.49")):
        scores = {name: model["byPlatform"][platform]["meanMapePercent"] for name, model in geometry.items()}
        add(f"Fig. 9 {platform.upper()} MAPE (%)", value, scores.pop("protobridge"), "figures/fidelity-summary.json")
        add(f"Fig. 9 {platform.upper()} best ASTRA backend MAPE (%)", baseline, min(scores.values()),
            "figures/fidelity-summary.json")
    fec_path = "fig11/summary.json"
    if (out / fec_path).is_file():
        fec = read(fec_path)
        add("Fig. 11(a) MAPE (%)", "12.2", fec["mape_pct"], fec_path)
        add("Fig. 11(a) 95th percentile absolute percentage error (%)", "23.7", fec["p95_ape_pct"], fec_path)
    add("Section V-C surrogate MAPE, successful-seed configuration means (%)", "13.4", surrogate["reproduced_mape_pct"],
        "headlines/analysis/surrogate-summary.json")
    ranking = surrogate.get("three_seed_ranking")
    if ranking is None:  # Older native runs already contain the per-configuration predictions.
        with (out / "headlines/analysis/predictions.csv").open() as stream:
            _, ranking = three_seed_ranking(csv.DictReader(stream))
    add("Surrogate within-task ranking, three complete seeds (%)", "87.8", ranking["accuracy_pct"],
        "headlines/analysis/predictions.csv")
    # The original exporter and the stand-alone runner name their numeric outputs differently.
    accuracy_path = "fig12/plotdata_panel_a.csv"
    current = out / "fig12/accuracy.csv"
    if current.is_file():
        with current.open() as stream:
            if {"model", "mape_pct", "global_rank_pct"}.issubset(csv.DictReader(stream).fieldnames or []):
                accuracy_path = "fig12/accuracy.csv"
    if (out / accuracy_path).is_file():
        aliases = {"RF": "Random forest", "Lat.-BW": "Latency-bandwidth"}
        with (out / accuracy_path).open() as stream:
            fit = {aliases.get(row["model"], row["model"]): row for row in csv.DictReader(stream)}
        for model, printed in (("Surrogate", "13.4"), ("Latency-bandwidth", "60.6"), ("Random forest", "30.7"),
                               ("XGBoost", "38.4")):
            add(f"Fig. 12(a) {model} MAPE (%)", printed, float(fit[model]["mape_pct"]), accuracy_path)
    budget_path = ("fig12/budget-summary.csv" if (out / "fig12/budget-summary.csv").is_file()
                   else "fig12/plotdata_panel_c_summary.csv")
    if (out / budget_path).is_file():
        with (out / budget_path).open() as stream:
            for row in csv.DictReader(stream):
                printed = {"Surrogate": "31.6", "Latency-bandwidth": "99.2"}[row["model"]]
                add(f"Fig. 12(c) {row['model']} simulation budget (%)", printed,
                    float(row["zero_regret_budget_pct"]), budget_path)
    errors = [statistics.mean(float(row[f"ape_{metric}_pct"]) for row in serving)
              for metric in ("ttft_s", "tpot_ms", "tgs")]
    add("Fig. 13 minimum MAPE across serving metrics (%)", "4.5", min(errors), "simai/e2e.csv")
    add("Fig. 13 maximum MAPE across serving metrics (%)", "7.9", max(errors), "simai/e2e.csv")
    for key in ("interactivity_per_s", "tgs_tok_s"):
        add(f"Fig. 14 G1 {key} gain (×)", "1.31", g1[key], "headlines/g1/g1-summary.json")

    ae.save_csv(out / "results.csv", rows)
    if include_figure_results:
        write_figure_results(out)
    lines = ["# Paper results", "", "The paper column uses values printed in the manuscript. The measured column uses the experiment outputs linked in each row.", "", "| Measurement | Paper | Measured | Evidence |",
             "|---|---:|---:|---|"]
    for row in rows:
        evidence = row["evidence"]
        lines.append(f"| {row['measurement']} | {row['paper']} | {row['measured']:.8g} | "
                     f"[{Path(evidence).name}]({evidence}) |")
    matches = operations["matching_reference_latency_and_counters"] == operations["runs"]
    status = ("All Figure 17 latencies and packet counters match the reference."
              if matches else "Some Figure 17 latencies or packet counters differ from the reference.")
    lines.extend(["", f"{status} [Operation summary](cpo/operations/summary.json)", "",
                  "The overall surrogate error uses completed seeds. [Seed coverage](headlines/analysis/seed-coverage.csv) · "
                  "[Excluded attempts](headlines/analysis/excluded-runs.csv)"])
    links = []
    for name, path in (
        ("Fig. 7 simulated and predicted latencies", "fig07/predictions.csv"),
        ("Fig. 7 MAPE by algorithm", "fig07/algo.csv"),
        ("Fig. 7 MAPE by payload size", "fig07/data_size.csv"),
        ("Fig. 11 simulated and predicted latencies", "fig11/predictions.csv"),
        ("Fig. 11 prediction error and ranking", "fig11/summary.json"),
        ("Fig. 12 grouped holdout errors", accuracy_path),
        ("Fig. 12 leave-group-out errors", "fig12/holdouts.csv"),
        ("Fig. 12 candidate budgets", budget_path),
        ("Fig. 14 recomputed frontier", "fig14/frontier.csv"),
        ("Fig. 16 pool sensitivity", "fig16/sensitivity.csv"),
        ("Shared packet job outcomes", "surrogate-figures/packets/execution.json"),
    ):
        if (out / path).is_file():
            links.append(f"- [{name}]({path})")
    if links:
        lines.extend(["", "## Further per-figure measurements", "", *links])
    if (out / "figure-results.csv").is_file():
        lines.extend(["", "[Per-figure measurements](figure-results.csv)"])
    (out / "REPORT.md").write_text("\n".join(lines) + "\n")
    if not matches:
        raise ValueError("Figure 17 latencies or counters differ from the reference. See REPORT.md.")
