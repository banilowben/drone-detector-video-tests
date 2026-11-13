# Pretrained checkpoints

The collection contains six RGB drone detectors with actual released weights.
`src/drone_models/registry.json` is the source of truth for IDs, immutable source
revisions, filenames, hashes, sizes, class mapping and provenance.

Weights are stored as assets of the private GitHub release `pretrained-models-v1`,
and cached locally in `models/weights/`. They are intentionally excluded from Git
history. `SHA256SUMS` covers the exact bytes, including the 114 MB YOLO11x model.

From the repository root:

```sh
python -m drone_models list
python -m drone_models fetch --all
python -m drone_models verify --all
```

Install the project first as described in the root README. The fetch command uses
the public, pinned upstream files so it works without a GitHub token. Alternatively,
download the release assets into this directory and run `verify --all`.

Source and license details are in [SOURCES.md](SOURCES.md). Publisher-listed weight
licenses, dataset terms, and the inference library's license are separate records.
