import hashlib
from app.schemas.image_classification import ImageSplitConfig
from app.services.image_preprocessing import ManifestImage, split_images

def test_group_split_never_splits_a_prefix_group():
    items=[]
    for cls in ("cats","dogs"):
        for g in range(6):
            for i in range(3):
                path=f"{cls}/patient{g}-{i}.png"
                items.append(ManifestImage(path,cls,hashlib.sha256(path.encode()).hexdigest()))
    result=split_images(items,ImageSplitConfig(strategy="group",group_by="filename_prefix"))
    seen={}
    for split,group in result.splits.items():
        for item in group:
            key=item.relative_path.split("-")[0]
            assert seen.setdefault(key,split)==split
