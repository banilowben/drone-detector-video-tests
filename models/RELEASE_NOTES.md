# Pretrained drone detectors v1

Six RGB drone-detection checkpoints, copied byte-for-byte from the immutable
Hugging Face source revisions recorded in `registry.json`.

Download the `.pt` assets into `models/weights/` and run
`python -m drone_models verify --all`, or use `fetch --all` to obtain the exact
same bytes directly from the pinned public sources.

`SHA256SUMS` lists SHA-256 digests. `SOURCES.md` records attribution,
publisher-listed licenses, training sources, limitations and class mappings.
Third-party weights keep their original licensing terms. IRIS is noncommercial.

This release collects interchangeable pretrained models. It does not rank their
accuracy or claim validation on home-security footage.
