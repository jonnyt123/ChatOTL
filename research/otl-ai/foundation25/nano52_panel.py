"""Prepare a new multi-author Nano qualification candidate panel.

No model is loaded, scored, trained, or selected. Outputs are candidate-only.
The panel must pass independent rights, leakage, and human review before final use.
"""
import hashlib
import json
import pathlib
import random
import re
import subprocess
import sys

# Original-language text editions only. Publication and death dates are
# provenance signals, not a legal opinion or an automatic rights clearance.
SPECS = (
    (55, "The Wonderful Wizard of Oz", "Baum", 1900, 1919),
    (113, "The Secret Garden", "Burnett", 1911, 1924),
    (45, "Anne of Green Gables", "Montgomery", 1908, 1942),
    (514, "Little Women", "Alcott", 1868, 1888),
    (289, "The Wind in the Willows", "Grahame", 1908, 1932),
    (1874, "The Railway Children", "Nesbit", 1906, 1924),
    (1661, "The Adventures of Sherlock Holmes", "Doyle", 1892, 1930),
    (215, "The Call of the Wild", "London", 1903, 1916),
    (271, "Black Beauty", "Sewell", 1877, 1878),
    (236, "The Jungle Book", "Kipling", 1894, 1936),
)

PANEL_SIZE = 512
SEED = 520119


def validate_specs(specs=SPECS):
    if len(specs) != 10:
        raise ValueError("Nano52 requires ten independently authored source works")
    ids = [item[0] for item in specs]
    titles = [item[1].casefold() for item in specs]
    surnames = [item[2].casefold() for item in specs]
    if len(set(ids)) != 10 or len(set(titles)) != 10 or len(set(surnames)) != 10:
        raise ValueError("Nano52 source IDs, titles, and authors must be unique")
    for book_id, title, surname, publication, death in specs:
        if book_id <= 0 or not title or not surname:
            raise ValueError("Invalid source specification")
        if not (1700 <= publication <= 1930 and 1700 <= death <= 1955):
            raise ValueError(f"Source does not meet the pre-1931 / pre-1956 candidate screen: {book_id}")
    return True


def select_round_robin(rows, specs=SPECS, count=PANEL_SIZE, seed=SEED):
    """Select evenly across source works without any model-based ranking."""
    rng = random.Random(seed)
    groups = []
    for book_id, *_ in specs:
        group = [row for row in rows if row["source_book"] == book_id]
        rng.shuffle(group)
        groups.append(group)
    chosen = []
    while len(chosen) < count and any(groups):
        for group in groups:
            if group and len(chosen) < count:
                chosen.append(group.pop())
    if len(chosen) != count:
        raise ValueError(f"Expected {count} eligible passages, found {len(chosen)}")
    ids = [row["id"] for row in chosen]
    hashes = [row["normalized_sha256"] for row in chosen]
    if len(set(ids)) != count or len(set(hashes)) != count:
        raise ValueError("Selected passages must have unique IDs and normalized text")
    return chosen




def verify_output_directory(directory, digest):
    """Verify every retained artifact against its pinned SHA-256 inventory."""
    sums = directory / "SHA256SUMS"
    if not sums.is_file():
        raise ValueError(f"Missing SHA256SUMS: {directory}")
    verified = {}
    for line_number, line in enumerate(sums.read_text(encoding="utf-8").splitlines(), 1):
        expected, name = line.split("  ", 1)
        if pathlib.Path(name).name != name or name in verified or digest(directory / name) != expected:
            raise ValueError(f"Invalid retained artifact at {directory}:{line_number}")
        verified[name] = expected
    return verified

def main():
    from diverse43 import fetch, words, acquire, segments, write, digest, ROOT
    from reconcile45 import cases

    validate_specs()
    root, work, out = map(pathlib.Path, sys.argv[1:])
    work.mkdir(parents=True, exist_ok=False)
    out.mkdir(parents=True, exist_ok=False)

    old = root / "foundation43/diverse-output"
    for line in (old / "SHA256SUMS").read_text().splitlines():
        expected, name = line.split("  ", 1)
        assert pathlib.Path(name).name == name and digest(old / name) == expected
    oldmeta = json.loads((old / "manifest.json").read_text())
    prior_source_ids = {item["id"] for item in oldmeta["sources"]}
    assert not ({item[0] for item in SPECS} & prior_source_ids)

    # Screen directly against the prior Nano50 candidate panel and its prompt set.
    # These are not final tests, but cross-panel overlap should still be excluded.
    nano50_panel = root / "foundation49/panel-output"
    nano50_inputs = root / "foundation50/inputs-output"
    nano50_panel_hashes = verify_output_directory(nano50_panel, digest)
    nano50_input_hashes = verify_output_directory(nano50_inputs, digest)
    nano50_panel_manifest = json.loads((nano50_panel / "manifest.json").read_text())
    nano50_input_manifest = json.loads((nano50_inputs / "manifest.json").read_text())
    assert nano50_panel_manifest["selected_passages"] == 512
    assert nano50_panel_manifest["training_admission"] == 0
    assert nano50_panel_manifest["final_evaluation_admission"] == 0
    assert nano50_panel_manifest["historical_clearance_complete"] is False
    assert nano50_input_manifest["passages"] == 512
    assert nano50_input_manifest["narrative_triplets"] == 256
    assert nano50_input_manifest["generation_prompts"] == 100
    assert nano50_input_manifest["panel_sha256"] == nano50_panel_hashes["candidate-panel.jsonl"]
    assert nano50_input_manifest["final_evaluation_admission"] == 0
    assert nano50_input_manifest["actual_updates"] == 0
    assert nano50_input_manifest["scores_computed"] is False
    assert nano50_input_manifest["promotion"] == "blocked"
    nano50_passages = [
        json.loads(line)
        for line in (nano50_panel / "candidate-panel.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    assert len(nano50_passages) == 512 and len({row["id"] for row in nano50_passages}) == 512
    assert len({row["normalized_sha256"] for row in nano50_passages}) == 512
    assert all(isinstance(row.get("text"), str) and row["text"].strip() for row in nano50_passages)
    nano50_prompts = json.loads((nano50_inputs / "generation-candidates.json").read_text())
    assert len(nano50_prompts) == 100
    assert len({item["id"] for item in nano50_prompts}) == 100
    assert len({item["prompt"] for item in nano50_prompts}) == 100
    assert all(isinstance(item.get("prompt"), str) and item["prompt"].strip() and item.get("requires_ending") is True for item in nano50_prompts)
    assert "generation-candidates.json" in nano50_input_hashes

    seen = set()
    rows = []
    sources = []
    vocab = {}
    for book_id, title, surname, publication_year, death_year in SPECS:
        landing = f"https://www.gutenberg.org/ebooks/{book_id}"
        metadata = fetch(landing)
        lower = metadata.lower()
        assert re.search(rb"Public domain in the USA", metadata, re.I), book_id
        assert title.casefold().encode() in lower, book_id
        assert surname.casefold().encode() in lower and str(death_year).encode() in metadata, book_id

        edition_url = f"https://www.gutenberg.org/cache/epub/{book_id}/pg{book_id}.txt"
        raw = fetch(edition_url)
        text = raw.decode("utf-8-sig").replace("\r\n", "\n")
        start = re.search(r"(?im)^\*\*\* START OF (?:THIS|THE) PROJECT GUTENBERG EBOOK.*\*\*\*\s*$", text)
        end = re.search(r"(?im)^\*\*\* END OF (?:THIS|THE) PROJECT GUTENBERG EBOOK.*\*\*\*\s*$", text)
        assert start and end and start.end() < end.start(), book_id
        body = text[start.end():end.start()].strip()
        assert len(words(body)) > 8000, book_id

        # Segment complete prose paragraphs into bounded passage candidates.
        paragraphs = re.split(r"\n\s*\n", body)
        buffer = []
        buffered_words = 0
        first_row = len(rows)

        def emit():
            nonlocal buffer, buffered_words
            passage = "\n\n".join(buffer).strip()
            buffer = []
            buffered_words = 0
            tokens = words(passage)
            if not 65 <= len(tokens) <= 240:
                return
            if len(re.findall(r"[.!?](?:[\"']|\s|$)", passage)) < 2:
                return
            normalized = hashlib.sha256(" ".join(tokens).encode()).hexdigest()
            if normalized in seen:
                return
            seen.add(normalized)
            rows.append({
                "id": len(rows) + 1,
                "source_book": book_id,
                "source_author": surname,
                "original_publication_year": publication_year,
                "author_death_year": death_year,
                "text": passage,
                "normalized_sha256": normalized,
                "text_sha256": hashlib.sha256(passage.encode()).hexdigest(),
            })

        for paragraph in paragraphs:
            paragraph = paragraph.strip()
            size = len(words(paragraph))
            if size < 12 or size > 240 or not re.search(r"[.!?]", paragraph):
                if buffer:
                    emit()
                continue
            if buffered_words + size > 220:
                emit()
            buffer.append(paragraph)
            buffered_words += size
            if buffered_words >= 120:
                emit()
        if buffer:
            emit()

        raw_name = f"pg{book_id}.txt"
        metadata_name = f"pg{book_id}-metadata.html"
        (out / raw_name).write_bytes(raw)
        (out / metadata_name).write_bytes(metadata)
        sources.append({
            "id": book_id,
            "title": title,
            "author": surname,
            "original_publication_year": publication_year,
            "author_death_year": death_year,
            "edition_url": edition_url,
            "metadata_url": landing,
            "rights_status": "Project Gutenberg metadata says public domain in the USA only; independent Canadian, territorial, edition, and historical review remains required",
            "source_sha256": digest(out / raw_name),
            "metadata_sha256": digest(out / metadata_name),
            "candidate_passages": len(rows) - first_row,
        })

    assert len(rows) >= PANEL_SIZE
    with (work / "candidate.bin").open("wb") as stream:
        for row in rows:
            write(stream, row["id"], [vocab.setdefault(token, len(vocab) + 1) for token in words(row["text"])])

    total = 0
    comparison_counts = {}
    with (work / "source.bin").open("wb") as stream:
        for split in ("valid", "train"):
            source = acquire(split, work)
            unique = set()
            count = 0
            for index, part in segments(source):
                if not part.strip() or (split == "train" and index == 569570):
                    continue
                tokens = words(part.decode("utf-8"))
                if not tokens:
                    continue
                normalized = hashlib.sha256(" ".join(tokens).encode()).digest()
                if normalized in unique:
                    continue
                unique.add(normalized)
                total += 1
                count += 1
                write(stream, total, [vocab.get(token, 0) for token in tokens])
            expected = {"valid": 27630, "train": 2717493}[split]
            assert count == expected, (split, count, expected)
            comparison_counts[split] = count
        assert total == 2745123, total

        # Preserve the already-known quarantine and prior model-evaluation records.
        quarantined = [json.loads(line) for line in (old / "candidate.jsonl").open(encoding="utf-8")]
        for row in quarantined:
            total += 1
            write(stream, total, [vocab.get(token, 0) for token in words(row["text"])])
        comparison_counts["prior_quarantine"] = len(quarantined)

        for row in nano50_passages:
            tokens = words(row["text"])
            if tokens:
                total += 1
                write(stream, total, [vocab.get(token, 0) for token in tokens])
        comparison_counts["nano50_candidate_passages"] = len(nano50_passages)

        for relative in ("foundation45/quality-output", "foundation47/route-output", "foundation48/nano-rehearsal-output"):
            directory = root / relative
            for line in (directory / "SHA256SUMS").read_text().splitlines():
                expected, name = line.split("  ", 1)
                assert pathlib.Path(name).name == name and digest(directory / name) == expected
            benchmark = json.loads((directory / "benchmark.json").read_text())
            count = 0
            for item in cases(benchmark):
                tokens = words(item)
                if tokens:
                    total += 1
                    count += 1
                    write(stream, total, [vocab.get(token, 0) for token in tokens])
            comparison_counts[relative] = count

        # Add the missing residual documents and every prior blind rehearsal prompt/output.
        quality = root / "foundation45/quality-output"
        rehearsal = root / "foundation48/nano-rehearsal-output"
        residual = [json.loads(line) for line in (quality / "remaining-official.jsonl").open(encoding="utf-8")]
        blind = json.loads((rehearsal / "blind-review.json").read_text())
        assert len(residual) == 705 and len(blind) == 100 and all(len(item["outputs"]) == 3 for item in blind)
        sets = {
            "residual_documents": [row["text"] for row in residual],
            "rehearsal_prompts": [row["prompt"] for row in blind],
            "rehearsal_completions": [output["completion"] for row in blind for output in row["outputs"]],
            "rehearsal_prompt_completion": [row["prompt"] + "\n" + output["completion"] for row in blind for output in row["outputs"]],
        }
        for name, texts in sets.items():
            count = 0
            for item in texts:
                tokens = words(item)
                if tokens:
                    total += 1
                    count += 1
                    write(stream, total, [vocab.get(token, 0) for token in tokens])
            comparison_counts[name] = count

        prompt_count = 0
        for item in nano50_prompts:
            tokens = words(item["prompt"])
            if tokens:
                total += 1
                prompt_count += 1
                write(stream, total, [vocab.get(token, 0) for token in tokens])
        comparison_counts["nano50_generation_prompts"] = prompt_count
        comparison_counts["nano50_narrative_triplets_source_covered_by_passages"] = 256

    cpp = (ROOT / "foundation25/diverse31.cpp").read_text()
    cpp = cpp.replace("../foundation13/audit.cpp", str(ROOT / "foundation13/audit.cpp"))
    cpp = cpp.replace("if(n!=2745123)", f"if(n!={total})")
    source = work / "audit.cpp"
    source.write_text(cpp)
    executable = work / "audit"
    subprocess.run(["g++", "-std=c++17", "-O3", "-Wall", "-Wextra", "-Werror", str(source), "-o", str(executable)], check=True)
    subprocess.run([str(executable), str(work / "candidate.bin"), str(work / "source.bin"), str(out / "rejected.txt")], check=True)

    rejected = {int(value) for value in (out / "rejected.txt").read_text().splitlines()}
    assert rejected <= {row["id"] for row in rows}
    eligible = [row for row in rows if row["id"] not in rejected]
    chosen = select_round_robin(eligible)
    (out / "candidate-panel.jsonl").write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in chosen),
        encoding="utf-8",
    )

    per_book = {str(book): sum(row["source_book"] == book for row in chosen) for book, *_ in SPECS}
    report = {
        "scope": "fresh multi-author passage candidates; 512 passages from ten distinct works and authors; no model scoring, training, or final-evaluation admission",
        "sources": sources,
        "initial_passages": len(rows),
        "screened_passages": len(eligible),
        "rejected_passages": len(rejected),
        "selected_passages": len(chosen),
        "independent_source_works": len(sources),
        "independent_authors": len({item[2] for item in SPECS}),
        "selected_per_book": per_book,
        "comparison_counts": comparison_counts,
        "total_comparison_records": total,
        "exact_passage_words": 32,
        "near_duplicate_jaccard": 0.8,
        "shingle_words": 5,
        "candidate_rights_note": "Every edition must be reviewed separately. Project Gutenberg's public-domain label is USA-only; this manifest is not legal clearance.",
        "historical_clearance_complete": False,
        "independent_review": "pending",
        "training_admission": 0,
        "final_evaluation_admission": 0,
        "scores_computed": False,
        "actual_updates": 0,
        "promotion": "blocked",
    }
    (out / "manifest.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    (out / "SHA256SUMS").write_text(
        "".join(f"{digest(path)}  {path.name}\n" for path in sorted(out.iterdir())),
        encoding="utf-8",
    )
    print("NANO52_PANEL_RESULT", json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
