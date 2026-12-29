import hashlib
import pytest
from app.schemas.image_classification import ImageSplitConfig
from app.services.image_preprocessing import (
    ManifestImage,
    parse_group_manifest_csv,
    split_images,
)


def items(groups=9, per=4):
    out = []
    for g in range(groups):
        for i in range(per):
            name = f"cls{g % 2}/img_{g}_{i}.png"
            out.append(
                ManifestImage(
                    name, f"cls{g % 2}", hashlib.sha256(name.encode()).hexdigest()
                )
            )
    return out


def manifest(its):
    return {i.relative_path: f"patient_{i.relative_path.split('_')[1]}" for i in its}


def test_explicit_no_overlap_deterministic():
    its = items()
    cfg = ImageSplitConfig(
        strategy="group", group_by="explicit", group_manifest=manifest(its)
    )
    a = split_images(its, cfg)
    b = split_images(its, cfg)
    seen = {}
    for split, group in a.splits.items():
        for i in group:
            gid = manifest(its)[i.relative_path]
            assert seen.setdefault(gid, split) == split
    assert a.assignment_fingerprint == b.assignment_fingerprint
    assert "patient_" not in str(a.provenance())


def test_missing_and_unknown_and_csv_conflicts():
    its = items()
    m = manifest(its)
    del m[its[0].relative_path]
    with pytest.raises(ValueError):
        split_images(
            its,
            ImageSplitConfig(strategy="group", group_by="explicit", group_manifest=m),
        )
    m = manifest(its)
    m["nope.png"] = "x"
    with pytest.raises(ValueError):
        split_images(
            its,
            ImageSplitConfig(strategy="group", group_by="explicit", group_manifest=m),
        )
    with pytest.raises(ValueError):
        parse_group_manifest_csv("filename,group_id\na.png,p1\na.png,p2\n")
    with pytest.raises(ValueError):
        parse_group_manifest_csv("bad\na,p\n")
    assert parse_group_manifest_csv("filename,group_id\na.png,p1\n") == {"a.png": "p1"}


def test_manifest_requires_explicit():
    with pytest.raises(Exception):
        ImageSplitConfig(group_manifest={"a.png": "p"})
    with pytest.raises(Exception):
        ImageSplitConfig(strategy="group", group_by="explicit")


def test_semicolon_manifest_variants():
    assert parse_group_manifest_csv("filename;group_id\na.png;p1\nb.png;p2\n") == {
        "a.png": "p1",
        "b.png": "p2",
    }
    assert parse_group_manifest_csv("\ufefffilename;group_id\na.png;p1\n") == {
        "a.png": "p1"
    }
    assert parse_group_manifest_csv("\ufefffilename,group_id\na.png,p1\n") == {
        "a.png": "p1"
    }
    assert parse_group_manifest_csv('filename;group_id\n"a;b.png";p1\n') == {
        "a;b.png": "p1"
    }
    assert parse_group_manifest_csv('filename,group_id\n"a,b.png",p1\n') == {
        "a,b.png": "p1"
    }
    assert parse_group_manifest_csv(" filename ; group_id \n a.png ; p1 \n") == {
        "a.png": "p1"
    }


def test_semicolon_manifest_rejections():
    for bad in [
        "filename;group_id\na.png;p1\na.png;p2\n",  # duplicate/conflict
        "filename;other\na.png;p1\n",  # missing column
        "filename|group_id\na.png|p1\n",  # invalid delimiter
        "filename,group_id;extra\na.png,p1;x\n",  # ambiguous header
        "filename;group_id\na.png\n",  # malformed row
        "filename;group_id\na.png;p1;extra\n",  # extra field
        "",  # empty
    ]:
        with pytest.raises(ValueError):
            parse_group_manifest_csv(bad)


def test_semicolon_manifest_split_no_overlap():
    its = items()
    text = (
        "filename;group_id\n"
        + "\n".join(f"{i.relative_path};{manifest(its)[i.relative_path]}" for i in its)
        + "\n"
    )
    cfg = ImageSplitConfig(
        strategy="group",
        group_by="explicit",
        group_manifest=parse_group_manifest_csv(text),
    )
    a = split_images(its, cfg)
    b = split_images(its, cfg)
    seen = {}
    for split, group in a.splits.items():
        for i in group:
            gid = manifest(its)[i.relative_path]
            assert seen.setdefault(gid, split) == split
    assert a.assignment_fingerprint == b.assignment_fingerprint
