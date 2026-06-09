from industrial_defect_detection.data.mvtec import MVTecDataset, validate_mvtec_root


def test_dataset_splits_are_disjoint_and_masks_are_loaded(tiny_mvtec):
    train = MVTecDataset(tiny_mvtec, "widget", "train", image_size=32, seed=7)
    validation = MVTecDataset(tiny_mvtec, "widget", "validation", image_size=32, seed=7)
    test = MVTecDataset(tiny_mvtec, "widget", "test", image_size=32)

    train_paths = {record.image_path for record in train.records}
    validation_paths = {record.image_path for record in validation.records}
    assert train_paths.isdisjoint(validation_paths)
    assert len(train) + len(validation) == 8
    assert sum(int(test[index]["label"]) for index in range(len(test))) == 2
    anomalous = next(test[index] for index in range(len(test)) if test[index]["label"] == 1)
    assert anomalous["mask"].sum() > 0


def test_validate_mvtec_root(tiny_mvtec):
    summary = validate_mvtec_root(tiny_mvtec)
    assert summary["widget"] == {
        "train_good": 8,
        "test_good": 2,
        "test_anomalous": 2,
        "masks": 2,
    }
