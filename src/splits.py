SPLITS = {
    "train": [
        "w01", "w02", "w03", "w04", "w06",
        "w07", "w08", "w16", "w17", "w18"
    ],
    "val": ["w14", "w15", "w19"],
    "test": ["w09", "w10", "w11"],
    "unseen_test": ["w00", "w05", "w12", "w13", "w20"]
}


def split_dataset(dataset):
    return {
        name: [
            sample for sample in dataset
            if sample["session"] in sessions
        ]
        for name, sessions in SPLITS.items()
    }
