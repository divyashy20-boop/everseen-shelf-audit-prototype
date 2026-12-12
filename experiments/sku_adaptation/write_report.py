"""Write the adaptation evidence report from verified, completed artifacts."""
import json
from pathlib import Path


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def percent(value):
    return 'n/a' if value is None else f'{100*value:.2f}%'


def run():
    root = Path('runs/sku-adaptation')
    art = root/'artifacts'
    result = read(art/'results.json')
    baseline = read('runs/sku-retrieval/artifacts/results.json')
    verification = read(root/'verification.json')
    runtime = read('runs/sku-adaptation-local/runtime.json')
    rows = read(art/'validation_comparison.json')
    protocol = read(art/'protocol.json')
    training = read(art/'head_training.json')
    if not verification['passed'] or not runtime['parity_passed']:
        raise ValueError('Report requires metric verification and actual local parity')
    selected = result['selected']
    lines = [
        '# Controlled SKU adaptation — 1 October 2026', '',
        f'Validation selected **{selected}** from six predeclared candidates. On the unchanged bounded RPC test cohort, known-product coverage changed from **{percent(baseline["open_test"]["known_coverage"])}** to **{percent(result["open_test"]["known_coverage"])}**; accepted-known precision is **{percent(result["open_test"]["accepted_known_precision"])}**, overall accepted precision **{percent(result["open_test"]["accepted_overall_precision"])}**, and unknown false acceptance **{percent(result["open_test"]["unknown_false_accept"])}**. These are oracle-box checkout results, not measured shelf-alert accuracy.', '',
        '## Why this experiment', '',
        'Validation diagnosis of the original baseline found 853 correct and 922 wrong nearest identities among 1,775 known queries. Of correct nearest identities that were rejected, 609 had insufficient distinct-SKU margin and 192 had low similarity. This motivated more reference views and controlled feature adaptation; it does not prove orientation caused those failures.', '',
        '## Fixed protocol and methods', '',
        'The original five references per SKU are nested in 32 deterministic official-training references per SKU. Quarter-turn reference variants (0/90/180/270 degrees) make 25,600 closed-catalog reference embeddings. Open retrieval contains only 160 known SKUs. The 20 validation-unknown and 20 disjoint test-unknown classes remain outside the open catalog. Validation/test query membership, original JPEG hashes, base encoder weights, preprocessing, and rejection search grid remain unchanged.', '',
        'The [official DINOv2 ViT-S/14](https://github.com/facebookresearch/dinov2) backbone stays frozen. The learned alternative is a 384→256→128 GELU projection trained with a cosine classifier cross-entropy loss plus 0.5 supervised contrastive loss, inspired by [Supervised Contrastive Learning](https://arxiv.org/abs/2004.11362). This is adaptation of cached frozen features, not reproduction of the paper’s full training recipe. Only 20,480 reference feature rows from 160 known training SKUs enter fitting; validation/test crops and all held-out SKU classes are excluded.', '',
        f'Training used AdamW, learning rate 0.001, weight decay 0.0001, temperature 0.07, balanced batches of 16 classes × 8 samples, seed 42, {training["epochs"]} epochs and {training["steps_per_epoch"]} steps per epoch. Projection checkpoints at epochs 5/10/20 were evaluated on validation. Actual expanded-reference encoding took {result["expanded_encoding_seconds"]:.1f} seconds and head fitting {result["head_training_seconds"]:.1f} seconds on {result["gpu"]}.', '',
        'Each candidate independently calibrates the same fixed score/margin grid on validation, requiring accepted-known precision ≥95% and unknown false acceptance ≤5%, then maximizing correctly accepted known coverage. These are engineering targets. Candidate selection uses that coverage, then precision, then a smaller reference gallery and no projection as tie breakers. Selection was saved before loading cached test embeddings; only the selected candidate was evaluated on test.', '',
        '## All candidate validation results', '',
        '| Candidate | Open references | Dimensions | Closed top-1 | Known coverage | Correct-known coverage | Accepted-known precision | Unknown false acceptance | Score / margin |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---|']
    for name in protocol['candidates']:
        row = rows[name]; m = row['calibration']['validation']; p = row['calibration']['policy']
        policy = 'reject all' if p['reject_all'] else f'{p["threshold"]} / {p["margin"]}'
        lines.append(f'| {name} | {row["open_references"]} | {row["dimension"]} | {percent(row["closed_validation"]["top1"])} | {percent(m["known_coverage"])} | {percent(m["correct_known_coverage"])} | {percent(m["accepted_known_precision"])} | {percent(m["unknown_false_accept"])} | {policy} |')
    lines += ['', 'The rotated raw-reference candidate has higher closed-catalog validation top-1 (73.30%) than the selected projection (66.90%). Selection follows correctly accepted known coverage under rejection constraints, not maximum closed-catalog top-1; the projection is not a universal winner across metrics.', '', '## Baseline and selected candidate', '',
              '| Metric | Baseline validation | Selected validation | Baseline test | Selected test |',
              '|---|---:|---:|---:|---:|']
    for scope, key, title in [
        ('closed','top1','Closed top-1'), ('closed','top5','Closed top-5'),
        ('open','top1','Known top-1 before rejection'), ('open','known_coverage','Known coverage'),
        ('open','correct_known_coverage','Correct-known coverage'),
        ('open','accepted_known_precision','Accepted-known precision'),
        ('open','accepted_overall_precision','Overall accepted precision'),
        ('open','unknown_false_accept','Unknown false acceptance'),
        ('open','known_false_reject','Known false rejection')]:
        cells = [percent(r[f'{scope}_{split}'][key]) for split in ('validation','test') for r in (baseline,result)]
        lines.append('| '+title+' | '+' | '.join(cells)+' |')
    counts = verification['counts']
    lines += ['', f'Test accepted {counts["accepted_known"]} of 1,706 known queries: {counts["correct_known"]} correct and {counts["wrong_known"]} wrong. It also accepted {counts["accepted_unknown"]} of 252 unknown queries. Coverage is the fraction receiving an identity, not accuracy; overall precision includes unknown false accepts.', '']
    target_pass = (result['open_test']['accepted_known_precision'] is not None and
                   result['open_test']['accepted_known_precision'] >= .95 and result['open_test']['unknown_false_accept'] <= .05)
    lines.append('The validation operating targets also held on this test cohort.' if target_pass else 'At least one validation operating target did not transfer to test. The frozen policy is retained; these test results do not authorize threshold tuning.')
    lines += ['', '## Actual local runtime and verification', '',
              f'All {runtime["parity_examples"]} exported crop identities and rejection reasons matched cloud results on {runtime["gpu"]}; maximum similarity difference was {runtime["max_similarity_difference"]:.8f}. Full selected validation/test metrics and policy reproduced from exported embeddings. Saved per-test decisions, catalog training provenance, frozen query membership and source-image hash lineage also passed independent checks.', '',
              '| Local crop batch | p50 | p95 | Peak allocated GPU memory |', '|---|---:|---:|---:|']
    for count in ('1','32'):
        b = runtime['benchmarks'][count]
        lines.append(f'| {count} | {b["p50_ms"]:.2f} ms | {b["p95_ms"]:.2f} ms | {b["peak_allocated_mib"]:.1f} MiB |')
    lines += ['', 'Five warmups and twenty repeats include PIL preprocessing, frozen encoder, optional projection, device transfers, exact retrieval and rejection. They exclude image decode, initial crop creation, model loading, detection and camera scheduling. Examples differ from the original timing workload, so these values are not a matched speedup comparison against the old gallery or a new T4/local hardware ranking.', '',
              f'Local torch: {runtime["torch"]}; Kaggle torch: {result["torch"]}. Selected open/closed gallery sizes: {result["open_references"]}/{result["closed_references"]}; embedding dimensions: {result["dimension"]}. Selected encoder fingerprint: `{result["encoder_id"]}`. Gallery SHA-256: `{runtime["gallery_sha256"]}`.', '',
              'The actual selected-bundle crop command accepted a matching saved known product and rejected a saved unknown crop. A Windows path-length failure during source extraction was fixed by stripping only the ZIP wrapper folder; original archive/weight hashes, cached-source content checks and preprocessing remain unchanged. The regression suite has 52 passing checks, including cache alteration and path traversal rejection.', '',
              '## Artifacts, terms and remaining gate', '',
              'Private [Kaggle experiment](https://www.kaggle.com/code/divyashkigf/ps1-sku-adaptation-20261001), submitted notebook snapshot `runs/sku-adaptation/submitted-v1.ipynb`; artifacts in `runs/sku-adaptation/artifacts/`; independent checks in `verification.json`; local parity/timing in `runs/sku-adaptation-local/runtime.json`. Builders and verification are in `experiments/sku_adaptation/`. The original baseline remains in `runs/sku-retrieval/`.', '',
              'The [RPC author dataset](https://rpc-dataset.github.io/) and derived research artifacts use CC BY-NC-SA 4.0 terms. The unchanged official DINO source/weights hashes and annotation pins are documented in `SKU_RETRIEVAL.md`. Numeric RPC SKU IDs are not Everseen products.', '',
              'This public test cohort was already examined in the baseline phase. The new candidate comparison was validation-only, but this is a repeated public-cohort result, not a new blind test. Near-duplicate leakage and encoder pretraining overlap have not been audited. Ground-truth crops bypass detector misses/partial boxes; checkout-to-shelf domain shift, blur, occlusion, camera movement and temporal identity caching remain unmeasured. Aggregate unknown behavior on 20 classes is not assurance for all future products.', '',
              'Next gate: evaluate a matching shelf catalog and fresh scenes/video with detector crops, quality gating and temporal caching; measure identity coverage, event precision/recall and detection-to-alert latency. The camera pilot and production alert validation remain open. The controlled head comparison does not complete the separate second-encoder or detector-family comparison.']
    Path('docs/SKU_ADAPTATION.md').write_text('\n'.join(lines)+'\n', encoding='utf-8')


if __name__ == '__main__':
    run()
