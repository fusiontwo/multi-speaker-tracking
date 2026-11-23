"""Rebuild activity decisions from the initial SC and channel-subset segment predictions."""

import sys
import numpy as np
import pandas as pd
from common import BASE, MAN, MET, OUT, lines, read, save
from activity import score
from experiments.spatial_channel_budget import multiple_choice_oracle


def main(with_extensions):
    ss = {s["session"]: s for s in lines(MAN) if s["dataset"] == "libricss"}
    root = MET / "estimated_spatial_channels"
    full = MET / "estimated_spatial_full"
    cost = {
        (x["profile"], x["index"]): x["wall_seconds"]
        for x in read(root / "commands.json")
        if x["split"] == "test"
    }
    c7 = {
        x["index"]: x["wall_seconds"]
        for x in read(full / "process_recovery/audit.json")["commands"]
        if x["split"] == "test"
    }
    initial = MET / "espnet_libricss_sc_test"
    original = {s["session"]: s for s in lines(initial / "predictions.jsonl")}
    oldmap = {
        s["session"]: {v: k for k, v in s["mapping"].items()}
        for s in lines(initial / "evaluation/metrics.jsonl")
    }
    result = []
    by_record = []
    for item in read(root / "plan.json"):
        if item["split"] != "test":
            continue
        i = item["index"]
        sid = item["input"]["session"]
        s = ss[sid]
        prior = original[sid]
        tr, _, mapping = score(s, prior["segments"], "SC", initial / "predictions.jsonl")
        assert mapping == oldmap[sid]
        base = pd.DataFrame(tr).set_index("utterance_id")
        actions = ["channel2", "channel4", "channel7"]
        if with_extensions and sid.startswith("overlap_ratio_30."):
            actions += ["wide_a", "wide_b"]
        for action in actions:
            if action.startswith("wide"):
                p = OUT / "04_channel_ablation" / f"{action}_{i:03}.json"
                src = read(p)
                sec = src["seconds"]
            else:
                d = (full if action == "channel7" else root / action) / "test" / f"{i:03}"
                p = d / "prediction.json"
                src = read(p)
                run = read(d / "run.json")
                sec = c7.get(i, run["additional_wall_seconds"]) if action == "channel7" else cost[action, i]
            t, _, _ = score(s, src["segments"], action, p, mapping)
            v = pd.DataFrame(t).set_index("utterance_id")
            a = base.coverage.reindex(v.index)
            b = v.coverage
            q = v[["session", "group", "speaker", "duration", "overlap", "source"]].assign(
                action=action,
                initial=a,
                after=b,
                gain=(a < 0.05) & (b >= 0.5),
                damage=(a >= 0.5) & (b < 0.5),
                severe=a < 0.05,
                covered=a >= 0.5,
            )
            result.append(q.reset_index())
            by_record.append(
                dict(
                    session=sid,
                    group=s["leakage_group"],
                    index=i,
                    action=action,
                    gain=q.gain.sum(),
                    damage=q.damage.sum(),
                    miss=q.severe.sum(),
                    covered=q.covered.sum(),
                    seconds=sec,
                    audio_s=item["input"]["duration"],
                    after_adequate=(b >= 0.5).sum(),
                    turns=len(q),
                )
            )
    table = pd.concat(result)
    session = pd.DataFrame(by_record)
    session["net"] = session.gain - session.damage
    save(table, "04_channel_ablation/channel_turns.csv.gz")
    save(session, "04_channel_ablation/recording_cost_outcomes.csv")
    common = read(MET / "estimated_spatial_budget/completion.json")["total_feature_wall_seconds"]
    groups = session.set_index(["session", "action"])
    rows = []
    purchases = []
    for file in ["spatial_channel_budget.jsonl", "spatial_channel_random.jsonl"]:
        for plan in lines(BASE / "results/recovery_oracle" / file):
            buy = plan["selected"]
            ids = [x["session"] for x in buy]
            assert len(ids) == len(set(ids))
            v = groups.loc[[(x["session"], x["action"]) for x in buy]] if buy else groups.iloc[:0]
            additional = (
                v.seconds.sum()
                + (common if plan["budget_fraction"] else 0)
                + (
                    plan["selection_seconds"]
                    if plan["budget_fraction"] and not plan["selection_is_analysis_only"]
                    else 0
                )
            )
            assert (
                np.isclose(additional, plan["charged_additional_seconds"])
                and additional <= plan["budget_seconds"] + 1e-5
            )
            assert (v.gain.sum(), v.damage.sum()) == (plan["recovered_activity"], plan["damage_utterances"])
            row = dict(
                policy=plan["policy"],
                budget=plan["budget_seconds"],
                fraction=plan["budget_fraction"],
                seed=plan["seed"],
                cost=additional,
                gain=int(v.gain.sum()),
                damage=int(v.damage.sum()),
                net=int(v.net.sum()),
                recordings=len(v),
            )
            for act in ["channel2", "channel4", "channel7"]:
                row[act] = sum(x["action"] == act for x in buy)
            rows.append(row)
            # Same-trigger dynamic and fixed allocation are compared in a shared cohort.
            if plan["policy"] in ["oracle_dynamic", "oracle_fixed_channel7"]:
                index = session[session.action == "channel7"].set_index("session")
                for sid, r in index.iterrows():
                    sel = v.xs(sid, level="session").iloc[0] if sid in ids else None
                    purchases.append(
                        dict(
                            group=r.group,
                            session=sid,
                            policy=plan["policy"],
                            fraction=plan["budget_fraction"],
                            gain=sel.gain if sel is not None else 0,
                            damage=sel.damage if sel is not None else 0,
                            miss=r.miss,
                        )
                    )
    save(pd.DataFrame(rows), "07_compute_tradeoff/channel_policies.csv")
    save(pd.DataFrame(purchases), "07_compute_tradeoff/channel_allocations.csv")
    # Independently solve the two decision endpoints from the native recording outcomes.
    checks = []
    for f in [0.5, 1.0]:
        t, g, d = [
            session[session.action.str.startswith("channel")]
            .pivot(index="session", columns="action", values=k)
            .sort_index(axis=1)
            .to_numpy()
            for k in ("seconds", "gain", "damage")
        ]
        for name, ind in [("oracle_dynamic", [0, 1, 2]), ("oracle_fixed_channel7", [2])]:
            choice = [
                (i, ind[j])
                for i, j in multiple_choice_oracle(t[:, ind], g[:, ind], d[:, ind], f * t.max(1).sum())
            ]
            out = (sum(g[i, j] for i, j in choice), sum(d[i, j] for i, j in choice))
            ref = next(r for r in rows if r["policy"] == name and r["fraction"] == f)
            assert out == (ref["gain"], ref["damage"])
            checks.append(dict(fraction=f, policy=name, gain=out[0], damage=out[1]))
            choices = multiple_choice_oracle(t[:, ind], (g - d)[:, ind], d[:, ind], f * t.max(1).sum())
            picks = [(i, ind[j]) for i, j in choices]
            checks.append(
                dict(
                    fraction=f,
                    policy=name + "_net_objective",
                    gain=sum(g[i, j] for i, j in picks),
                    damage=sum(d[i, j] for i, j in picks),
                )
            )
    save(pd.DataFrame(checks), "07_compute_tradeoff/optimizer_recheck.csv")


if __name__ == "__main__":
    main("--registered-only" not in sys.argv)
