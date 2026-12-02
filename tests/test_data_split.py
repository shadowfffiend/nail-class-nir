"""Проверки независимости и повторяемости разбиения."""

from collections import Counter, defaultdict

from nail_nir.data import create_split, read_csv, write_csv


def test_split_keeps_all_variants_of_a_source_together(tmp_path):
    rows = []
    for label in ("alpha", "beta", "gamma"):
        for source_number in range(12):
            source = f"{label}-{source_number}"
            for variant in range(3):
                original_split = "validation" if variant == 0 else "train"
                rows.append(
                    {
                        "path": f"{original_split}/{label}/{source}.{variant}.jpg",
                        "label": label,
                        "source_id": source,
                    }
                )
    manifest = tmp_path / "images.csv"
    write_csv(manifest, ("path", "label", "source_id"), rows)

    first = tmp_path / "first"
    second = tmp_path / "second"
    create_split(manifest, first, seed=42)
    create_split(manifest, second, seed=42)
    assert (first / "split.csv").read_bytes() == (second / "split.csv").read_bytes()

    selected = read_csv(first / "split.csv")
    source_splits = defaultdict(set)
    counts = Counter()
    for row in selected:
        source_splits[row["source_id"]].add(row["split"])
        counts[(row["source_id"], row["split"])] += 1
    assert all(len(splits) == 1 for splits in source_splits.values())
    assert all(
        count == (3 if split == "train" else 1) for (_, split), count in counts.items()
    )
    assert {row["label"] for row in selected if row["split"] == "test"} == {
        "alpha",
        "beta",
        "gamma",
    }
