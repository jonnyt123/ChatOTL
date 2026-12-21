"""F103: prevalence-aware cost-sensitive pair correction with disjoint holdouts."""
from pathlib import Path

import plan102 as old
from plan102 import (
    SEEDS, MODES, STEPS, REPLAY, POSITIONS, GENRES, CAP,
    clauses, groups, hash_rows, plan, pick, acquire, quarantine,
)
from corpus86 import c, load, require
from panel94 import fresh_new

F101_RESULTS = old.F101_RESULTS
F102_RESULTS = '780f06c8bbc9425e80aeda2ceecfb589e0a967d746e41d782b491ac77f75caf8'
F102_IDS = 'eefaec33eb8316af7abd881a257eee6ee4b1a4f1f18f9fd3bebf1408ac111571'
LR = old.LR
THRESHOLDS = {"control": 0.0, "neutral": 0.0}
NEGATIVE_WEIGHTS = {"control": 1.0, "neutral": 2.0}


def threshold(mode):
    require(mode in THRESHOLDS, "confidence mode")
    return THRESHOLDS[mode]


def negative_weight(mode):
    require(mode in NEGATIVE_WEIGHTS, "objective mode")
    return NEGATIVE_WEIGHTS[mode]


def prepare(root, cache, held94, held95, held101, held102):
    natural, panels, manifest, ids = old.prepare(root, cache, held94, held95, held101)
    f102 = Path(held102).read_bytes()
    require(c.filehash(Path(held102)) == old.hash_rows(ids["f102-identities.json"]),
            "F102 identity fingerprint")
    require(c.canonical(ids["f102-identities.json"]) == f102, "F102 identity replay")

    _, aux, _, _ = load(root, cache)
    historic_keys = (
        "fresh_validation", "fresh_test", "f94", "f95", "f96",
        "f98_validation", "f98_test", "f99_validation", "f99_test",
        "f100_validation", "f100_test", "f101_validation", "f101_test",
        "f102_validation", "f102_test", "mnli_validation", "mnli_test",
    )
    historic = {key: panels[key] for key in historic_keys}
    fresh = fresh_new(root, cache, natural, aux, panels, historic)
    parts = {"f103_validation": fresh[:900], "f103_test": fresh[900:]}
    inventory = {key: [c.row_manifest(row) for row in rows] for key, rows in parts.items()}

    fit = natural + [row for batch in groups("fit") for row in batch + clauses(batch)]
    excluded = quarantine(
        fit,
        [c.row_manifest(row) for rows in historic.values() for row in rows],
        c,
    )
    for key, rows in parts.items():
        require(len(rows) == 900 and [row["label"] for row in rows] == [0, 1, 2] * 300,
                "fresh balance")
        quarantine(fit, inventory[key], c)
        quarantine(rows, [c.row_manifest(row) for prior in historic.values() for row in prior], c)
    quarantine(parts["f103_test"], inventory["f103_validation"], c)

    panels.update(parts)
    ids["f103-identities.json"] = inventory
    f102_holdout = manifest["fresh_holdout_sha256"]
    updated = dict(
        manifest,
        foundation=103,
        previous_manifest=hash_rows(manifest),
        excluded_f101=old.F101_IDS,
        excluded_f102=f102_holdout,
        excluded_inventory=list(excluded),
        fresh_holdout_sha256=hash_rows(inventory),
        fresh_holdout_counts={key: len(rows) for key, rows in inventory.items()},
        objectives=["prevalence_aware_cost_sensitive_pair_flip_log_loss"],
        flip_thresholds=THRESHOLDS,
        negative_weights=[NEGATIVE_WEIGHTS["control"], NEGATIVE_WEIGHTS["neutral"]],
        initial_bias={"control": -1.0, "neutral": -1.0},
        learning_rate=LR,
        effective_learning_rate=LR,
        sidecar_parameters=4865,
    )
    return natural, panels, updated, ids


def preflight(*args):
    natural, panels, manifest, _ = prepare(*args)
    return natural, panels, manifest
