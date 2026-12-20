"""Post-prediction assessment of third-party checks against the released contracts."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path


HERE = Path(__file__).resolve().parent
OUT = HERE / "output"
RELEASE = HERE.parent / "production_corpus/output"
PRIOR = HERE.parent / "independent_evaluation/output"


def obj(path):
    return json.loads(path.read_text(encoding="utf8"))


def rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf8").splitlines() if line]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def index(records, key):
    result = {r[key]: r for r in records}
    if len(result) != len(records):
        raise ValueError(f"Repeated {key}")
    return result


def require(test, message):
    if not test:
        raise ValueError(message)


def dump(path, data, jsonl=False):
    text = ("".join(json.dumps(x, sort_keys=True, allow_nan=False)+"\n" for x in data)
            if jsonl else json.dumps(data, indent=2, sort_keys=True, allow_nan=False)+"\n")
    tmp = path.with_suffix(".tmp")
    tmp.write_text(text, encoding="utf8")
    tmp.replace(path)


def archived_labels():
    cases = index(rows(RELEASE/"cases.jsonl"), "pair_id")
    links = rows(RELEASE/"solutions/answers.jsonl")
    require(set(index(links,"pair_id")) == set(cases), "Missing canonical case in solution crosswalk")
    linked = defaultdict(list)
    for link in links:
        linked[link["blind_id"]].append(cases[link["pair_id"]])
    for group in linked.values():
        require(len({(p["verdict"], p["split"], p["study"]) for p in group})==1,
                "Collapsed blind contract has incompatible metadata")
    return linked


def verify_flag(pair, row, point):
    from independent_evaluation import authority
    from independent_evaluation.grade import numerical
    ref = authority.truth(pair, point, high_precision=True)
    actual = authority.original(pair, point)
    return numerical(ref, actual, row["execution"]["tolerances"])


def counts(data):
    table = {}
    for status in ("verified_mismatch","agreement_at_tested_points"):
        subset = [r for r in data if r["verdict"] == status]
        decisions = Counter(r["tool_decision"] for r in subset)
        table[status] = {"total":len(subset), "flags":decisions["flag"],
                         "no_flags":decisions["no_flag"], "incomplete_or_unsupported":len(subset)-decisions["flag"]-decisions["no_flag"]}
    require(sum(x["total"] for x in table.values())==len(data), "Unknown release verdict")
    return table


def compact(row):
    return {k: row[k] for k in ("id","pair_id","family","mechanism","split","verdict","tool_decision")}


def summarize(linked):
    representatives = {}
    for row in linked:
        representatives.setdefault(row["id"], row)
    visible = list(representatives.values())
    groups = defaultdict(list)
    for row in linked:
        if row["mechanism"]:
            groups[row["mechanism"]].append(row)
    affected = [r for r in visible if r["verdict"]=="verified_mismatch"]
    agreement = [r for r in visible if r["verdict"]=="agreement_at_tested_points"]
    aligned = [r for r in visible if r["tool_decision"] in {"flag","no_flag"}]
    return {
        "unique_blind_inputs":counts(visible), "linked_release_configurations":counts(linked),
        "fresh_production_blind":counts([r for r in visible if r["study"]=="program_production"]),
        "prospective_holdout_blind":counts([r for r in visible if r["split"]=="held_out"]),
        "by_mechanism_linked_configurations":{k:counts(rs) for k,rs in sorted(groups.items())},
        "missed_witnessed_cases":[compact(r) for r in affected if r["tool_decision"]=="no_flag"],
        "flags_on_agreement_cases":[compact(r) for r in agreement if r["tool_decision"]=="flag"],
        "incomplete_or_unsupported_cases":[compact(r) for r in visible if r["tool_decision"] not in {"flag","no_flag"}],
        "paired_prior_source_contract_on_tool_checked_probes":{
            "witnessed_flag":sum(r["prior_source_flag_on_eligible"] for r in affected),
            "agreement_flag":sum(r["prior_source_flag_on_eligible"] for r in agreement)},
        "paired_prior_self_gradient_on_tool_checked_probes":{
            "witnessed_flag":sum(r["prior_self_flag_on_eligible"] for r in affected),
            "agreement_flag":sum(r["prior_self_flag_on_eligible"] for r in agreement)},
        "retrospective_hybrid_tool_or_prior_source_forward_on_same_checked_probes":{
            "witnessed_flag":sum(r["tool_decision"]=="flag" or r["prior_value_flag_on_eligible"] for r in affected),
            "agreement_flag":sum(r["tool_decision"]=="flag" or r["prior_value_flag_on_eligible"] for r in agreement),
            "scope":"Post-hoc union with the earlier independent source-versus-candidate forward-value check; requires the corpus source contract."},
        "pair_level_disagreements_with_prior_self_gradient_on_tool_checked_probes":[compact(r) for r in aligned
            if (r["tool_decision"]=="flag")!=r["prior_self_flag_on_eligible"]],
        "missed_cases_with_prior_forward_mismatch_and_consistent_self_gradient":[compact(r) for r in affected if
            r["tool_decision"]=="no_flag" and r["prior_value_flag_on_eligible"] and not r["prior_self_flag_on_eligible"]],
        "pair_level_disagreements_with_prior_source_on_tool_checked_probes":[compact(r) for r in visible if
            r["tool_decision"] in {"flag","no_flag"} and (r["tool_decision"]=="flag")!=r["prior_source_flag_on_eligible"]],
        "first_flag_original_backend_confirmation":dict(Counter(r["first_flag_original"]["label"] for r in visible if r["first_flag_original"])),
        "agreement_flags_with_confirmed_release_discrepancy":[compact(r) for r in agreement if
            r["tool_decision"]=="flag" and r["first_flag_original"]["label"]!="agreement"],
        "agreement_flags_without_release_discrepancy_at_first_flag":[compact(r) for r in agreement if
            r["tool_decision"]=="flag" and r["first_flag_original"]["label"]=="agreement"],
    }


def compare_prediction(pred, row, prior_pred, cases, decision, eligible, failed):
    """Compare a native tool decision to independently recorded probes at equal inputs."""
    bid = row["id"]
    old = prior_pred["probes"]
    require(len(old) == 20 and len(set(eligible)) == len(eligible), "Incomplete prior run or repeated probe")
    require(all(0 <= i < len(old) for i in eligible), "Bad probe offset")
    require(set(failed) <= set(eligible), "Flagged an untested input")
    require((decision=="flag")==bool(failed), "Native tool decision conflicts with probe outcomes")
    tested = [old[i] for i in eligible]
    prior_value = any(p["value_error_ratio"]>1 for p in tested)
    prior_source = prior_value or any(p["source_gradient_error_ratio"]>1 for p in tested)
    prior_self = any(p["self_gradient_error_ratio"]>1 for p in tested)
    for p in cases:
        require(row["source"]==p["source_contract"] and row["candidate"]==p["blind_candidate"],
                "Incompatible case for blind input")
        witness = verify_flag(p,row,old[failed[0]]["x"]) if failed else None
        yield {"id":bid,"pair_id":p["pair_id"],"mechanism":p["root_cause_group"],
               "family":p["source_family"],"split":p["split"],"study":p["study"],"verdict":p["verdict"],
               "defect_origin":p["defect_origin"],"tool_decision":decision,"checked_probe_indices":eligible,
               "probe_statuses":[x["status"] for x in pred["points"]],
               "flagged_probe_indices":failed,"first_flag_coordinates":old[failed[0]]["x"] if failed else None,
               "first_flag_original":witness,"prior_value_flag_on_eligible":prior_value,
               "prior_source_flag_on_eligible":prior_source,"prior_self_flag_on_eligible":prior_self}


def score_case(pred, row, prior, group):
    points = pred["points"]
    require(sorted(q["slot"] for q in points)==list(range(1,21)), "Slot accounting differs from 20")
    points = sorted(points,key=lambda x:x["slot"])
    require(points==pred["points"], "Native results in wrong slot order")
    require(all(q["x"]==old["x"] for q,old in zip(points,prior["probes"],strict=True)),
            "Third-party tool and earlier evaluator received different coordinates")
    require(all(q["status"] in {"flag","pass","outside_stencil","error"} for q in points),
            "Unknown native probe disposition")
    for q in points:
        fits = all(lo<=v-1e-6 and v+1e-6<=hi for n,v in zip(row["coordinates"]["ordered_parameters"],q["x"],strict=True)
                   for lo,hi in [row["source"]["domains"][n]])
        if q["status"]!="error":
            require((q["status"]=="outside_stencil")==(not fits),"Incorrect gradcheck domain disposition")
    eligible = [q["slot"]-1 for q in points if q["status"] in {"flag","pass"}]
    failed = [q["slot"]-1 for q in points if q["status"]=="flag"]
    errors = [q for q in points if q["status"]=="error"]
    decision = ("flag" if failed else "unsupported" if not eligible else "partial" if errors else "no_flag")
    require(decision==pred["status"], "Native case decision differs from slot dispositions")
    return list(compare_prediction(pred,row,prior,group,decision,eligible,failed))


def probe_counts(records):
    counts = Counter()
    for r in records:
        counts.update(r["probe_statuses"])
    return {k:counts[k] for k in ("flag","pass","outside_stencil","error")}


def run():
    receipt = obj(OUT/"prediction_receipt.json")
    require(sha(OUT/"predictions.jsonl")==receipt["predictions_sha256"],"Native prediction digest differs from receipt")
    require(sha(OUT/"blind_predictions.jsonl")==receipt["blind_predictions_sha256"],"Interpreted prediction digest differs from receipt")
    require(sha(RELEASE/"blind/cases.jsonl")==receipt["blind_sha256"],"Blind input digest differs from receipt")
    native = index(rows(OUT/"predictions.jsonl"),"invocation_id")
    interp = index(rows(OUT/"blind_predictions.jsonl"),"id")
    blind = index(rows(RELEASE/"blind/cases.jsonl"),"id")
    linked = archived_labels()
    prior_receipt = obj(PRIOR/"prediction_receipt.json")
    require(sha(PRIOR/"predictions.jsonl")==prior_receipt["predictions_sha256"] and
            prior_receipt["blind_sha256"]==receipt["blind_sha256"],"Prior comparison predictions differ")
    prior = index(rows(PRIOR/"predictions.jsonl"),"id")
    require(set(interp)==set(blind)==set(linked)==set(prior), "Incomplete blind case coverage")
    require(len(native)==sum(len(group) for group in linked.values()),"Incomplete native case coverage")
    from .released import invocation_id
    used = set()
    scores = []
    secondary = []
    mismatch_slots=[]
    for bid,row in blind.items():
        it = interp[bid]
        require(it["invocation_id"]==bid,"Interpreted run mixed blind IDs")
        # The native pass adjudicates first flags against each linked configuration.
        # Also adjudicate the secondary pass in case its first flag differs.
        interpreted = score_case(it,row,prior[bid],linked[bid][:1])[0]
        secondary.append(interpreted)
        for case in linked[bid]:
            token = invocation_id(case["pair_id"])
            require(token not in used, "Duplicate native invocation")
            used.add(token)
            n = native[token]
            require(n["id"]==bid,"Native invocation bound to incorrect blind case")
            score = score_case(n,row,prior[bid],[case])[0]
            score["native_invocation_id"]=token
            score["interpreted_decision"]=interpreted["tool_decision"]
            scores.append(score)
            for i,(a,b) in enumerate(zip(score["probe_statuses"],interpreted["probe_statuses"],strict=True)):
                if a!=b:
                    mismatch_slots.append(dict(id=bid,pair_id=case["pair_id"],slot=i+1,native=a,interpreted=b))
    require(used==set(native),"Unmatched native invocation")
    blind_groups=defaultdict(list)
    for r in scores: blind_groups[r["id"]].append(r)
    # A tool's outcomes on byte-identical blind descriptions could differ on two runtime
    # configurations; require agreement before publishing unique-case native counts.
    require(all(len({(r["tool_decision"],tuple(r["probe_statuses"])) for r in g})==1 for g in blind_groups.values()),
            "Collapsed descriptions have different native behavior; report separately before deduplication")
    unique=[g[0] for g in blind_groups.values()]
    paired_probe_counts = Counter()
    for r in unique:
        for i in r["checked_probe_indices"]:
            native_flag = r["probe_statuses"][i] == "flag"
            previous_flag = prior[r["id"]]["probes"][i]["self_gradient_error_ratio"] > 1
            tag = ("both_flag" if native_flag and previous_flag else "tool_only" if native_flag
                   else "prior_self_only" if previous_flag else "both_pass")
            paired_probe_counts[tag] += 1
    report=summarize(scores)
    report.update(predictions_sha256=receipt["predictions_sha256"],blind_predictions_sha256=receipt["blind_predictions_sha256"],
        prior_predictions_sha256=prior_receipt["predictions_sha256"],
        dispositions={"native_invocations":probe_counts(scores),"unique_native_inputs":probe_counts(unique),
                      "interpreted_inputs":probe_counts(secondary)},
        paired_probe_comparison_with_prior_self_gradient={tag:paired_probe_counts[tag] for tag in
                                                          ("both_flag","both_pass","tool_only","prior_self_only")},
        eligible_probe_count_histogram=dict(Counter(len(r["checked_probe_indices"]) for r in unique)),
        interpreted_unique=counts(secondary),native_interpreted_slot_disagreements=mismatch_slots,
        native_interpreted_case_disagreements=[compact(r) for r in scores if r["tool_decision"]!=r["interpreted_decision"]],
        skipped_probe_detail=[{"id":r["id"],"outside_domain_slots":[i+1 for i,s in enumerate(r["probe_statuses"]) if s=="outside_stencil"],
                              "error_slots":[i+1 for i,s in enumerate(r["probe_statuses"]) if s=="error"]}
                             for r in unique if any(s in {"outside_stencil","error"} for s in r["probe_statuses"])])
    dump(OUT/"case_scores.jsonl",scores,jsonl=True)
    dump(OUT/"summary.json",report)
    print(json.dumps({"unique_blind_inputs":report["unique_blind_inputs"],"dispositions":report["dispositions"],
                      "transports_disagree":len(mismatch_slots)}))
    return report


if __name__=="__main__":
    run()
