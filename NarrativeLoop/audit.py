"""Audit raw archives and build a fact-sensitive test index. Python 3.10+, no ML libraries.
Example: python audit.py --cache ./local-corpus --fetch
No source stories are written into the output files.
"""
from pathlib import Path
from collections import Counter, defaultdict
from itertools import product
from zipfile import ZipFile
from urllib.request import urlopen, Request
import argparse, base64, csv, hashlib, json, re, tarfile

ROOT = Path(__file__).resolve().parent
SOURCES = json.loads((ROOT / "sources.json").read_bytes())


def read_input(folder, name, fetch):
    path = folder / name
    meta = SOURCES[name]

    def check(raw):
        if len(raw) != meta["size"] or hashlib.sha256(raw).hexdigest() != meta["sha256"]:
            raise ValueError(f"Hash or size mismatch: {name}")
        return raw
    if path.exists():
        check(path.read_bytes())
    elif fetch:
        folder.mkdir(exist_ok=True, parents=True)
        for mode in ("url", "github_blob"):
            if mode not in meta:
                continue
            try:
                req = Request(meta[mode], headers={"User-Agent": "NLP-class-data-audit/1"})
                with urlopen(req, timeout=55) as r:
                    data = r.read()
                if mode == "github_blob":
                    data = base64.b64decode(json.loads(data)["content"])
                path.write_bytes(check(data))
                break
            except Exception as e:
                print(f"Download failed ({name}, {mode}): {e}")
    if not path.exists():
        raise FileNotFoundError(f"{path} missing. Use --fetch or check sources.json")
    return path


def fan_audit(path):
    with tarfile.open(path, "r:gz") as arc:
        rows = json.load(arc.extractfile("fantom_v1.json"))
    # The short-context evaluator excludes 'no:long' binary questions.
    # Model-independent rules use ONLY the raw speaker sequence, never the fact,
    # the annotations, joining_speaker or the yes/no ratio for each fact.
    by_pair = defaultdict(lambda: defaultdict(list))
    results = defaultdict(Counter)
    belief_types = Counter()
    seen = set()
    ambiguities = Counter()
    for r in rows:
        ctx = r["short_context"]
        speakers = [x.split(":", 1)[0].strip() for x in ctx.strip().splitlines() if ":" in x]
        order = list(dict.fromkeys(speakers))
        counts = Counter(speakers)
        least = min(order, key=counts.get)
        ambiguities["ties_for_fewest"] += int(list(counts.values()).count(counts[least]) > 1)

        def gap(person):
            idx = [i for i, speaker in enumerate(speakers) if speaker == person]
            return max((b - a - 1 for a, b in zip(idx, idx[1:])), default=0)

        rules = {"everyone_knows": None, "first": speakers[0],
                 "longest_internal_silence": max(order, key=gap), "fewest_lines": least}
        all_correct = {key: True for key in rules}
        belief_types.update(q["tom_type"] for q in r["beliefQAs"])
        kept_actors = set()
        for i, q in enumerate(r["infoAccessibilityQAs_binary"]):
            if q["correct_answer"] == "no:long":
                continue
            answer = q["correct_answer"]
            assert answer in ("yes", "no")
            actor = re.fullmatch(r"Does (.+?) know this information\?", q["question"])[1]
            assert actor in speakers and actor not in kept_actors
            kept_actors.add(actor)
            key = (ctx, actor)
            assert (r["set_id"], i) not in seen
            seen.add((r["set_id"], i))
            by_pair[key][answer].append((r["set_id"], i, r["conv_id"], r["factQA"]["question"]))
            for label, unaware in rules.items():
                pred = "no" if actor == unaware else "yes"
                results[label][answer + "_" + pred] += 1
                all_correct[label] &= answer == pred
        # Count group speaker tags as written, without mapping them onto the cast.
        ambiguities["sets_with_extra_speaker_tags"] += int(set(speakers) != kept_actors)
        for label in rules:
            results[label]["all_in_set"] += int(all_correct[label])

    for group in results.values():
        a, b, c, d = (group[n] for n in ("yes_yes", "yes_no", "no_yes", "no_no"))
        group["accuracy"] = (a + d) / (a + b + c + d)
        group["macro_f1"] = a / (2*a+b+c) + d / (2*d+b+c)
        group["exact_set"] = group["all_in_set"] / len(rows)

    # Pair selection is for evaluation ONLY. Keep gold answers out of the index.
    # All possible yes/no pairs for a given context and actor are kept.
    index, conversations, contexts, n_mixed, n_rows = [], set(), set(), 0, 0
    for (ctx, actor), sides in by_pair.items():
        if len(sides) != 2:
            continue
        n_mixed += 1
        n_rows += sum(map(len, sides.values()))
        contexts.add(ctx)
        gid = hashlib.sha256((ctx + "\n" + actor).encode()).hexdigest()[:16]
        for a, b in product(sides["yes"], sides["no"]):
            assert a[2] == b[2] and a[3] != b[3]
            conversations.add(a[2])
            left, right = sorted([a, b], key=lambda x: x[:2])
            index.append([gid, a[2], left[0], left[1], right[0], right[1]])
    assert len(set(x[0] for x in index)) == n_mixed
    return {"sets": len(rows), "conv_ids": len({x["conv_id"] for x in rows}),
            "short_contexts": len({x["short_context"] for x in rows}),
            "belief_questions_by_type": dict(belief_types),
            "short_binary_rows": len(seen), "speaker_diagnostics": dict(ambiguities),
            "rules": {k: dict(v) for k, v in results.items()},
            "contrast": {"groups": n_mixed, "short_contexts": len(contexts),
                         "conv_ids": len(conversations), "involved_rows": n_rows,
                         "all_pairs": len(index)}}, sorted(index)


def csv_rows(p):
    with p.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def json_lines(p):
    return [json.loads(x) for x in p.read_text(encoding="utf-8-sig").splitlines() if x.strip()]


def rest(paths):
    counts = {}
    omni = json_lines(paths["omni.jsonl"])
    stories = {x["story"] for x in omni}
    bs = [b for x in omni for b in x["beliefs"]]
    counts["OmniToM"] = {"stories": len(stories), "beliefs": len(bs)}
    for k in ("knowledge_access", "order", "mental_source", "truth_status"):
        counts["OmniToM"][k] = dict(Counter(b["labels"][k] for b in bs))
    for col in ("false_belief", "attention", "percepts"):
        qs = json_lines(paths[col + ".jsonl"])
        counts["ToMBench_" + col] = {
            "items": len(qs), "stories_zh": len(set(q["故事"] for q in qs)),
            "stories_en": len(set(q["STORY"] for q in qs)),
            "exact_en_story_matches_omni": len({q["STORY"] for q in qs} & stories),
            "questions_per_story": dict(Counter(Counter(q["故事"] for q in qs).values()))}
    with ZipFile(paths["tomi.zip"]) as arc:
        for split in ("train", "val", "test"):
            lines = arc.read("tomi_balanced_story_types/fb_all_" + split + ".txt").decode().splitlines()
            seen, current, number = set(), [], 0
            for line in lines:
                if line.startswith("1 "):
                    current = []
                if "?" in line:
                    number += 1
                    seen.add(tuple(current))
                else:
                    current.append(line)
            counts["ToMi_" + split] = {"stories": len(seen), "questions": number}
    rows = csv_rows(paths["explore.csv"])
    counts["ExploreToM_sample"] = {
        "items": len(rows), "stories": len(set(r["infilled_story"] for r in rows)),
        "structures": len(set(r["story_structure"] for r in rows)),
        "order": dict(Counter(r["qprop=nth_order"] for r in rows))}
    for dataset, group in [("percept_tomi", "story"), ("percept_fantom", "part_id")]:
        rows = csv_rows(paths[dataset + ".csv"])
        counts[dataset] = {"rows": len(rows), group: len(set(q[group] for q in rows))}
    mu = json.loads(paths["musr_object.json"].read_bytes())
    counts["MuSR_object"] = {"stories": len(mu), "items": sum(len(r["questions"]) for r in mu)}
    meta = json.loads(paths["meta_data.json"].read_bytes())
    counts["OpenToM"] = {"base_meta_ids": len(meta)}
    for task in ["location_cg_fo", "location_cg_so"]:
        rows = json.loads(paths[task + ".json"].read_bytes())
        assert set(rows) == set(meta)
        counts["OpenToM"][task] = sum(map(len, rows.values()))
    counts["Jev_ToM_external_OpenJev_0.6B"] = next(
        r for r in csv_rows(paths["benchmark_performance.csv"]) if r["model"] == "OpenJev-0.6B")
    movies = csv_rows(paths["stage.csv"])
    ids = {r["movie_id"] for r in movies}
    assert len(ids) == len(movies)
    qa = [(movie, q) for movie in sorted(ids) for q in csv_rows(paths["stage_" + movie + ".csv"])]
    counts["STAGE_zhuiwen_snapshot"] = {
        "films": len(movies), "sum_metadata_scene_counts": sum(int(r["num_scenes"]) for r in movies),
        "qa": len(qa), "with_evidence": sum(bool(q["evidence"].strip()) for _, q in qa),
        "types": dict(Counter(q["qa_type"] for _, q in qa)),
        "films_with_dialogue_beliefs": len({m for m, q in qa if q["qa_type"] == "dialogue/beliefs"})}
    return counts



def rcounts(fr):
    roles=[r for film in fr for r in film['roles']]
    mem=[m for r in roles for m in r['memories']]
    links=[k for m in mem for k in m.get('knowledge_access',[])]
    by_fact=defaultdict(set)
    by_person=defaultdict(set)
    access_by_fact=defaultdict(set)
    unused=0
    for film in fr:
        for r in film['roles']:
            for m in r['memories']:
                for a in m.get('knowledge_access',[]):
                    if a.get("acquired_at_scene") is None:
                        unused+=1
                        continue
                    k=(film['movie_id'],a['fact_id'])
                    by_fact[k].add((r['character_id'],a['acquired_at_scene']))
                    by_person[k,r['character_id']].add(a['acquired_at_scene'])
                    access_by_fact[k].add(a['access_type'])
    same={f:xs for f,xs in by_fact.items() if len({p for p,scene in xs})>=2}
    diff={f:xs for f,xs in same.items() if len({scene for p,scene in xs})>=2}
    first={f for f,xs in same.items() if len({min(by_person[f,p])for p,scene in xs})>=2}
    return dict(roles=len(roles), memories=len(mem), knowledge_access_links=len(links),
                nonempty_distinct_access_ids=len({x['access_id'] for x in links if x.get('access_id')}),
                by_type=dict(Counter(x['access_type'] for x in links)),
                unanchored_links=unused,
                distinct_facts=len(by_fact), shared_by_2=len(same), different_acquisition_scene=len(diff),
                different_first_access=len(first),
                films_with_asynchronous_facts=len({film for film,fid in first}),
                different_access_mode=sum(len(access_by_fact[f])>=2 for f in same),
                multi_time_role_facts=sum(len(v)>1 for v in by_person.values()))

def role_modes(fr):
    grouped = defaultdict(lambda: defaultdict(set))
    actor_graphs = set()
    for movie in fr:
        for r in movie["roles"]:
            actor_graphs.add((movie["movie_id"],r["character_id"]))
            for m in r["memories"]:
                for edge in m.get("knowledge_access",[]):
                    grouped[movie["movie_id"],edge["fact_id"]][r["character_id"]].add(edge["access_type"])
    combos=Counter()
    for _,char in grouped.items():
        if len(char)>1:
            combos["+".join(sorted(set.union(*char.values())))] += 1
    return {"film_role_keys":len(actor_graphs),
            "ambiguous_role_facts":sum(len(v)>1 for char in grouped.values() for v in char.values()),
            "mode_combinations_shared":dict(combos),
            "role_facts":sum(map(len,grouped.values()))}

def stage_v0(paths):
    def load_all(suffix):
        return [json.loads(f.read_bytes()) for key,f in paths.items() if key.endswith(suffix)]
    state=load_all("_task_1_reference_state_update.json")
    ask=load_all("_task_3_single_turn.json")
    role=load_all("_task_3_role_assets.json")
    ids={m["movie_id"] for m in state}
    assert len(ids)==len(state)==len(ask)==len(role)==42
    assert ids=={m["movie_id"] for m in ask}=={m["movie_id"] for m in role}
    assert ids=={m["movie_id"] for m in csv_rows(paths["stage.csv"])}
    assert all(m["language"] in ("Chinese", "zh") for m in state+ask+role)
    trajectories=[t for m in state for t in m["trajectories"]]
    ck=[c for t in trajectories for c in t["checkpoints"]]
    prompts=[i for m in ask for i in m["instances"]]
    ev=[i["evaluator_reference"] for i in prompts]
    refs=[x.get("temporal_reference", x) for x in ev]
    stats={"films":len(ids), "trajectories":len(trajectories),"checkpoints":len(ck),
           "state_claim_occurrences":sum(len(c["evaluation_target"]["current_state"]) for c in ck),
           "single_turn":len(prompts), "nested_refs":sum("temporal_reference" in x for x in ev),
           "boundary_risk_type":dict(Counter(x["boundary_risk_type"] for x in refs)),
           "prompt_family":dict(Counter(x["prompt_family"] for x in refs)),
           "future_forbidden_ids_nonempty":sum(bool(x.get("future_forbidden_fact_ids")) for x in refs),
           "access":rcounts(role),"mode_audit":role_modes(role)}
    # Count a fact once, even when the set of roles contains >2 people.
    # The CSV is an annotation candidate index. It must NOT be used as model input.
    indexes=[]
    for film in role:
        grouped=defaultdict(dict)
        for person in film["roles"]:
            for m in person["memories"]:
                for edge in m.get("knowledge_access", []):
                    grouped[edge["fact_id"]][person["character_id"]] = (
                        edge["access_type"],edge["acquired_at_scene"])
        for fact, by_person in grouped.items():
            modes={mode for mode,_ in by_person.values()}
            if {"witnessed","told"} <= modes:
                scene={n for _,n in by_person.values()}
                assert len(scene)==1
                members=sorted(pid for pid,(mode,_) in by_person.items() if mode in ("witnessed","told"))
                indexes.append([film["movie_id"], fact, next(iter(scene)), "|".join(members)])
    stats["witnessed_and_told_fact_keys"]=len(indexes)
    stats["witnessed_and_told_films"]=len({r[0] for r in indexes})
    # Only compare fingerprints recorded at audit time. Full scripts are not included.
    observed=json.loads((ROOT / "script_hashes.json").read_bytes())
    snapshots={row["film"]:row for row in observed}
    assert set(snapshots)==ids
    for film in state:
        pair=snapshots[film["movie_id"]]
        assert pair["stage_v0_sha256"]==film["script"]["sha256"]
        assert pair["file_scenes"]==film["script"]["scene_count"]
    stats["archived_script_hash_matches"]=sum(
        x["file_sha256"]==x["stage_v0_sha256"] for x in observed)
    return stats, sorted(indexes)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", type=Path, required=True)
    ap.add_argument("--fetch", action="store_true", help="Download missing public sources into the cache")
    ap.add_argument("--out", type=Path, default=ROOT / "recheck")
    ap.add_argument("--fan-only", action="store_true")
    args = ap.parse_args()
    need = ["fantom.tar.gz"] if args.fan_only else list(SOURCES)
    paths = {name: read_input(args.cache, name, args.fetch) for name in need}
    fan, pairs = fan_audit(paths["fantom.tar.gz"])
    data = {"FANToM": fan}
    if not args.fan_only:
        data.update(rest(paths))
    args.out.mkdir(parents=True, exist_ok=True)
    if not args.fan_only:
        data["STAGE_v0"], candidates=stage_v0(paths)
        with (args.out / "stage_candidates.csv").open("w", newline="", encoding="utf-8") as fh:
            w=csv.writer(fh)
            w.writerow(["film", "fact", "annotated_scene", "candidate_role_ids"])
            w.writerows(candidates)
    with (args.out / "pairs.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["group_hash", "conv_id", "set_id_a", "qa_index_a", "set_id_b", "qa_index_b"])
        w.writerows(pairs)
    (args.out / "audit.json").write_text(
        json.dumps(data, indent=2, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    print(f"Validated {len(paths)} inputs, {len(pairs)} pairs, {fan['contrast']['groups']} groups")


if __name__ == "__main__":
    main()
