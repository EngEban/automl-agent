"""Gate 2: CSV group manifest end-to-end (parser -> API schema -> split)."""
import hashlib

import pytest

from app.core.group_manifest import parse_group_manifest_csv
from app.schemas.image_classification import ImageSplitConfig, ImageTrainingConfig
from app.services.image_preprocessing import ManifestImage, split_images


def items(groups=12, per=3):
    out = []
    for g in range(groups):
        for i in range(per):
            name = f"cls{g % 2}/img_{g}_{i}.png"
            out.append(ManifestImage(
                name, f"cls{g % 2}", hashlib.sha256(name.encode()).hexdigest()))
    return out


def rows(its):
    return [(i.relative_path, f"g{i.relative_path.split('_')[1]}") for i in its]


def csv_text(its, delim=",", newline="\n"):
    return newline.join(
        [f"filename{delim}group_id"]
        + [f"{n}{delim}{g}" for n, g in rows(its)]) + newline


def groups_of(result, its):
    mapping = dict(rows(its))
    return {s: {mapping[i.relative_path] for i in v}
            for s, v in result.splits.items()}


def test_comma_semicolon_equivalent_through_api_schema_and_split():
    its = items()
    results = []
    for delim in (",", ";"):
        # Same contract the training route validates (runs.py).
        config = ImageTrainingConfig.model_validate({
            "splits": {"strategy": "group", "group_by": "explicit",
                       "group_manifest_csv": csv_text(its, delim)}})
        assert config.splits.group_manifest_csv is None  # canonicalised
        assert config.splits.group_manifest == dict(rows(its))
        results.append(split_images(its, config.splits))
    assert results[0].assignment_fingerprint == results[1].assignment_fingerprint
    g = groups_of(results[0], its)
    assert not (g["train"] & g["val"])
    assert not (g["train"] & g["test"])
    assert not (g["val"] & g["test"])
    assert sum(len(v) for v in results[0].splits.values()) == len(its)
    assert "g1" not in str(results[0].provenance())


def test_parser_normalization_cases():
    assert parse_group_manifest_csv(
        "\ufefffilename,group_id\r\n\r\n a.png , p1 \r\nb.png,p2\r\n"
    ) == {"a.png": "p1", "b.png": "p2"}
    assert parse_group_manifest_csv(
        'filename;group_id\n"a,b;c.png";"p;1"\nصورة.png;مجموعة١\n'
    ) == {"a,b;c.png": "p;1", "صورة.png": "مجموعة١"}
    assert parse_group_manifest_csv(
        "FILENAME,GROUP_ID\na.png,p1\n") == {"a.png": "p1"}


@pytest.mark.parametrize("bad", [
    "filename,filename,group_id\na.png,x,p1\n",      # duplicate header
    "group_id,filename\np1,a.png\n",                  # wrong header order
    'filename,group_id\n"a.png,p1\n',                 # invalid quoting
    "filename,group_id\na.png,\n",                    # empty group
    "filename,group_id\n,p1\n",                       # empty filename
    "filename,group_id\n../secret.png,p1\n",          # traversal
    "filename,group_id\n/etc/passwd,p1\n",            # absolute
    "filename,group_id\ncls\\a.png,p1\n",             # backslash
    "filename,group_id\nC:/a.png,p1\n",               # drive path
    "filename,group_id\na.png," + "x" * 201 + "\n",   # group too long
])
def test_parser_rejections(bad):
    with pytest.raises(ValueError):
        parse_group_manifest_csv(bad)


def test_schema_rejects_csv_without_explicit_and_conflicts():
    with pytest.raises(Exception):
        ImageSplitConfig(group_manifest_csv="filename,group_id\na.png,p1\n")
    with pytest.raises(Exception):
        ImageSplitConfig(
            strategy="group", group_by="explicit",
            group_manifest={"a.png": "p1"},
            group_manifest_csv="filename,group_id\na.png,p2\n")


def test_ambiguous_basename_and_conflicting_keys_rejected():
    its = [ManifestImage(f"cls{c}/same.png", f"cls{c}",
                         hashlib.sha256(str(c).encode()).hexdigest())
           for c in range(2)] + items(groups=6, per=2)
    manifest = dict(rows(items(groups=6, per=2)))
    manifest["same.png"] = "gX"
    with pytest.raises(ValueError, match="disambiguate"):
        split_images(its, ImageSplitConfig(
            strategy="group", group_by="explicit", group_manifest=manifest))
    its = items()
    manifest = dict(rows(its))
    manifest[its[0].relative_path.split("/")[1]] = "other"
    with pytest.raises(ValueError, match="conflicting"):
        split_images(its, ImageSplitConfig(
            strategy="group", group_by="explicit", group_manifest=manifest))


def test_determinism_seeds_and_too_few_groups():
    its = items()
    cfg = lambda seed: ImageSplitConfig(  # noqa: E731
        strategy="group", group_by="explicit", seed=seed,
        group_manifest=dict(rows(its)))
    assert (split_images(its, cfg(7)).assignment_fingerprint
            == split_images(its, cfg(7)).assignment_fingerprint)
    for seed in (1, 2, 3):
        g = groups_of(split_images(its, cfg(seed)), its)
        assert not (g["train"] & g["val"] or g["train"] & g["test"]
                    or g["val"] & g["test"])
    few = items(groups=2, per=4)
    with pytest.raises(ValueError):
        split_images(few, ImageSplitConfig(
            strategy="group", group_by="explicit",
            group_manifest=dict(rows(few))))


def test_non_manifest_workflow_still_works():
    result = split_images(items(), ImageSplitConfig())
    assert sum(len(v) for v in result.splits.values()) == 36
