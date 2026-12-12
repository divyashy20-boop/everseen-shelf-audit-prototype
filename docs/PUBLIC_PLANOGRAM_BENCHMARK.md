# Public independent planogram intake — 5 October 2026

The project now has two independently published expected layouts and their original labelled shelf annotations. A strict importer, executable comparison, bounded public-archive acquisition, and offline verification are implemented. Matching shelf/reference photographs have **not** been acquired in this phase; these results do not measure detector, SKU, placement, stockout, or temporal accuracy on physical shelves.

## Results and scope

| Case | Expected graph facings | Original annotation rows | Count shortfall / surplus | Horizontal adjacency chains |
|---|---:|---:|---:|---:|
| `s2_9` | 21 | 21 | 0 / 0 | 8 |
| `s4_46` | 15 | 15 | 0 / 0 | 2 |

Every SKU's aggregate count matches in these examples. This says nothing about whether its position matches. Graph chains are adjacency relationships, not automatically calibrated physical rows. No image pixels, product identities predicted by a model, or physical clock are involved in the count comparison. Zero operational events were emitted.

Eight additional injected software checks use the imported expected rules with explicitly artificial geometry: baseline, one removed facing, swapped groups, and one unknown identity for each case. They exercise the existing audit core's quantity/order/hold behavior; they do not provide independently labelled physical compliance outcomes. Temporal validation and durable lifecycle remain supported by prior separate experiments, not measured here.

Final suite: **238/238 tests PASS**, no skips, in `runs/gp180-tests-v3.log`. Eighteen new tests cover graph schemas, malformed/cyclic/nonreciprocal edges, reference paths, dimensions, counts versus groups, annotation parsing and overlap warnings, range/status/body/source/quota checks, real 7z early stopping and CRC mismatch, and unsafe extraction targets.

Final offline report `runs/gp180-verification-v3.json`: PASS; 16 final bundle files, 27 source-provenance files, five extracted members re-decoded from saved archive byte ranges, separately computed per-SKU counts and pixel boxes, and eight controlled issue expectations. This is byte/provenance/software verification, not field accuracy.

Historical preservation check `runs/gp180-history-verification-v3.json`: all336 indexed files across prior public-data, partial-zone, controlled-planogram and dashboard evidence remain unchanged. The earlier partial-zone index contains73 historical/final files; the count is for the complete stored index.

## Public sources

- [Tonioni and Di Stefano's planogram publication](https://alessiotonioni.github.io/publication/planogram) links the original annotation archive. HTTP and HTTPS probes timed out. This is an observed access failure, not evidence that the dataset no longer exists.
- [Author's DIHE page](https://alessiotonioni.github.io/publication/DIHE) links the public Grocery products archive through Google Drive. Its embedded README identifies George and Floerkemeier, *Recognizing Products: A Per-Exemplar Multi-Label Image Classification Approach*, ECCV 2014.
- [Published corrected GP180 graphs](https://gist.github.com/laitalaj/09778eab24c0d16b8447d6ca3360c7b2) are pinned at gist revision `17da23ec98bf75249f1337bfef4e9b9681527b15`. Expected layouts are supplied independently; they were not generated from the acquired test boxes.
- [cvpce implementation](https://github.com/laitalaj/cvpce) is pinned at `7509e7d7783039f39a88edc6e411333bcf6fb2af`. Saved source is schema/reference material; it was not imported or executed. Its MIT license applies to that code and does not grant rights to the dataset.
- [py7zr documentation](https://py7zr.readthedocs.io/en/latest/api.html) supports seekable archive sources and extraction writer factories. The extraction workaround is explicitly tied to the locally inspected `py7zr==1.1.3` implementation.

The acquired dataset README explicitly restricts use to academic research and prohibits commercial use; images belong to their respective copyright owners. Keep this benchmark separate from data used for a commercial deployment. Gist redistribution terms are not established by the cvpce code license.

## Acquisition and source checks

`runs/gp180-source-v1` contains source pages, pinned graph/schema files, archive header/tail ranges, and an index of 15,261 archive members. Metadata download was 89,953 bytes; indexing fetched 158,542 archive bytes. The original archive is 1,745,513,262 bytes, with one solid compressed block.

`runs/gp180-annotations-v3` is the successful annotation acquisition. It fetched 1,731,406 bytes for five files: `bb/s2_9.csv`, `bb/s4_46.csv`, `planos/s2_9.json`, `planos/s4_46.json`, and `README.txt`. This transfer figure is for the successful attempt; earlier unsuccessful attempts downloaded additional data and are retained in `gp180-annotations-v1` and `-v2`.

The first attempt exhausted the 8MiB quota because the decoder read ahead roughly 1MiB per tiny skipped archive member. Passing `SevenZipFile(blocksize=1024)` alone still failed: in version 1.1.3 that value is not forwarded to the folder decoder. The final adapter explicitly sets the pinned folder decoder's read-ahead to 1,024 bytes, verifies selected metadata and each file's size/CRC, and stops as soon as all selected annotations close successfully. A synthetic solid archive test verifies that later image bytes are not decompressed for this operation. Upgrading py7zr requires revisiting this adapter; it refuses other versions.

HTTP input requires exact `206` and matching `Content-Range`, checks response length and stable archive length, enforces a byte quota before requests, and uses an ETag if provided. Drive provided no ETag here. Saved ranges and extracted files have SHA256 records, and five members replay exactly offline. The whole archive has neither been downloaded nor SHA256-verified; range hashes and member CRCs cannot establish whole-archive authenticity.

## Input interpretation and unresolved annotation quality

Original graphs use `oggetti`/`grafo`; objects include placeholder `name` and the author's absolute `X:/.../Training//` reference prefix. The importer recognizes this exact schema, strips that specific prefix as data, validates canonical relative `Food/*.jpg` references, and namespaces identities as `gp180:`. Author file paths are never opened on this machine. The corrected gist uses `objects`/`graph` and relative paths.

The original `s2_9` graph fails edge validation; the corrected version passes. The original `s4_46` passes horizontal-edge consistency, which is not a claim that all vertical/diagonal geometry is valid. Both originals remain byte-preserved.

The original `bb/*.csv` files have an unquoted product path followed by four corner pairs, with trailing commas. They are not the five-column xyxy format used by some downstream exports. Parsing requires exactly rectangular, ordered corners and retains signed pixel coordinates. `s2_9` row1 has x=-113; rows16/17 overlap at IoU0.8161 with the same SKU. Counts preserve both rows, flag the overlap and boundary condition, and do not silently clip or deduplicate. Image dimensions and annotation completeness cannot be established from these files alone.

Relative graph dimensions do not supply camera ROIs. The importer exports quantities and collapsed SKU-group chains, but never automatically turns them into production zones. RPC gallery identities remain separate; the existing RPC-adapted retrieval benchmark cannot establish GP SKU accuracy.

## Files and reproduction

Implementation: `shelf_audit/public_planogram.py`, `experiments/public_retail/{range_file,fetch_gp180,fetch_gp180_annotations,run_gp180,verify_gp180}.py`. Optional dependency group `public-benchmarks` pins py7zr1.1.3 and requests2.32+. The full environment already has them.

Run from `ps1` using fresh output names to preserve evidence:

```powershell
.\.venv-gpu\Scripts\python.exe -m experiments.public_retail.run_gp180 --output runs/gp180-benchmark-v4
.\.venv-gpu\Scripts\python.exe -m experiments.public_retail.verify_gp180 --bundle runs/gp180-benchmark-v4 --output runs/gp180-verification-v4.json
.\.venv-gpu\Scripts\python.exe -m unittest discover -s tests -v
```

The first two commands are offline and use the saved original inputs. To repeat network acquisition, choose a fresh `--output` for each fetch script; successful annotation inputs are `runs/gp180-annotations-v3`. The default historical output names intentionally refuse overwrite.

Final benchmark: `runs/gp180-benchmark-v3`, including per-case original boxes, imported rules, acquisition readiness, controlled issue records, 12 code/test/config snapshots, provenance and evidence index. Earlier benchmark v1/v2 are diagnostic checkpoints, not the final result. Current dashboard bundle is unchanged and does not yet display these research records.

Phase-level hash inventory: `runs/gp180-phase-evidence-index.json`, including final source bytes, bundle, verification and test records, current documentation and retained failed acquisition ranges. Failed-attempt hashes document diagnostic files; they do not turn those attempts into successful acquisition.

## Next work

1. Acquire the two matching shelf images and nine unique reference photographs listed with archive member names, sizes and CRCs in the final case records. They occur late in the solid stream; independent tiny range extraction cannot access them without decoding preceding data. Use a deliberate larger-budget or alternate author-linked mirror acquisition with checksums and resumable storage.
2. Review original photos/boxes, establish image dimensions and label completeness, and explicitly resolve the flagged clipped/overlapping tea annotations. Preserve raw truth and separate any review corrections.
3. Build an independently calibrated row/zone mapping and a GP-specific reference gallery. Keep ideal planogram input independent from observed product boxes and avoid deriving expected quantities from test labels.
4. Freeze recognition policy on separate calibration data, then run actual detector/SKU/layout evaluation on held-out matching photos. Two mostly count-compliant examples are insufficient for order/stockout claims: obtain labelled noncompliance and removal/restock sequences.
5. Add verified public-image evidence to the dashboard only with clear source and uncertainty labels. Inventory/POS linkage, field alert precision and production rights remain separate acceptance gates.

Internal demo target remains 8–9 October, submission date18 October as provided by the user. Official PS1 brief is still unavailable; these dates do not establish official scoring/submission requirements. No new cloud training, measured neural inference, external notification or operational task was introduced in this phase.
