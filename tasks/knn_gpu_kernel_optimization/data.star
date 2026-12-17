"""SIFT-128 and GIST-960 of ANN-Benchmarks."""

_COMMIT = "https://huggingface.co/datasets/FrontierCS2/FrontierCS-2-assets/resolve/ec31a694bcf459ab00dc075674df734d81fab56e/ann-benchmarks/"

DATA_ASSETS = [{
    "path": "/data",
    "files": [
        {"path": path, "url": _COMMIT + name, "size": size, "sha256": "sha256:" + sha256}
        for path, name, size, sha256 in [
            ("gist.hdf5", "gist-960-euclidean.hdf5", 3844648288, "8e95831936bfdbfa0a56086942e2cf98cd703517c67f985914183eb4cdbf026a"),
            ("sift.hdf5", "sift-128-euclidean.hdf5", 525128288, "dd6f0a6ed6b7ebb8934680f861a33ed01ff33991eaee4fd60914d854a0ca5984"),
        ]
    ],
}]
