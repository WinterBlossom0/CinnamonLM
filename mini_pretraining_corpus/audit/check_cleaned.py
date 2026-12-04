"""Reconcile the installed shards and ledger against the earlier raw audit."""
from collections import Counter
import hashlib
import itertools
import json
from pathlib import Path
import sqlite3
import resource

import pyarrow.parquet as pq

from clean_corpus import (
    BOILERPLATE_ID, CODE_ENCODING_EXCEPTIONS, ORIGINAL_PAIRS, SPLITS, WORD,
    batches, normalize, require, sha256, shards, source_family,
)


def main():
    root = Path(__file__).resolve().parent.parent
    work = Path(__file__).parent
    cleaning = root / 'cleaning'
    summary = json.loads((cleaning / 'summary.json').read_text())
    ledger = pq.read_table(cleaning / 'changes.parquet').to_pylist()
    by_id = {c['document_id']: c for c in ledger}
    require(len(ledger) == len(by_id), 'Ledger contains duplicate IDs')
    expected_actions = Counter(c['action'] for c in ledger)
    require(expected_actions == {'removed': summary['unique_removed'],
                                 'changed': summary['unique_changed']},
            'Summary does not match ledger')
    require(sha256(cleaning / 'changes.parquet') == summary['ledger_sha256'],
            'Final ledger digest mismatch')
    checked = Counter()
    actions_found = set()
    protected = set()
    with sqlite3.connect(f'file:{work / "records.sqlite"}?mode=ro', uri=True) as db:
        original = db.execute('SELECT split,id,source,raw,words,meta FROM docs ORDER BY rowid')
        def output_rows(paths):
            for path in paths:
                for batch in batches(root / path):
                    yield from batch

        output = {s: output_rows([p for p in shards(root) if p.startswith(s + '/')])
                  for s in SPLITS}
        for split, original_id, source, raw, words_before, metadata in original:
            event = by_id.get(original_id)
            checked[split, 'words_before'] += words_before
            checked[split, 'documents_before'] += 1
            if event:
                actions_found.add(original_id)
                require(event['words_before'] == words_before, f'Word mismatch in ledger {original_id}')
                require(event['split'] == split, f'Split mismatch in ledger {original_id}')
                require(event['source_family'] == source, f'Source mismatch in ledger {original_id}')
                if event['action'] == 'removed':
                    checked[split, 'removed'] += 1
                    if split == 'validation':
                        require(original_id == BOILERPLATE_ID, 'Unexpected validation deletion')
                    continue
            row = next(output[split])
            require(row['document_id'] == original_id, f'Publication order mismatch {original_id}')
            require(row['metadata_json'] == metadata, f'Provenance differs {original_id}')
            require(source_family(row['source_id']) == source, f'Source differs {original_id}')
            raw_after = hashlib.sha256(row['text'].encode()).digest()
            if event:
                require(event['action'] == 'changed' and raw_after != raw,
                        f'Unexpected text hash for changed document {original_id}')
                word_count = len(WORD.findall(normalize(row['text'])))
                require(word_count == event['words_after'], f'Repaired word count mismatch {original_id}')
                checked[split, 'changed'] += 1
            else:
                require(raw_after == raw, f'Unlogged text change {original_id}')
                word_count = words_before
                if original_id in CODE_ENCODING_EXCEPTIONS:
                    protected.add(original_id)
            checked[split, 'documents_after'] += 1
            checked[split, 'words_after'] += word_count

        for split in SPLITS:
            require(next(output[split], None) is None, f'Additional rows in {split}')
            for key in ('documents_before', 'documents_after', 'words_before', 'words_after', 'changed', 'removed'):
                require(checked[split, key] == summary['split_totals'][split].get(key, 0),
                        f'Summary mismatch {split} {key}')
    require(actions_found == by_id.keys(), 'Ledger includes records absent from original audit')
    require(all(by_id[id]['action'] == 'removed' for id in ORIGINAL_PAIRS),
            'An original training overlap survived')
    for shard in summary['shards']:
        require(sha256(root / shard['path']) == shard['sha256'],
                f'Final shard checksum mismatch {shard["path"]}')
    audit = summary['post_clean_overlap_audit']
    require(sum(x['documents_scanned'] for x in audit) ==
            sum(checked[s, 'documents_after'] for s in ('train', 'anneal')),
            'Overlap audit did not cover all retained training rows')
    result = {
        'verified': {s: {k: v for (sp, k), v in checked.items() if sp == s} for s in SPLITS},
        'ledger_rows': len(ledger),
        'protected_code_ids_with_original_text': sorted(protected),
        'protected_code_removed_for_other_reasons': sorted(CODE_ENCODING_EXCEPTIONS.keys() - protected),
        'training_validation_pairs_final': sum(len(a['flagged_pairs']) for a in audit),
        'peak_rss_mib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
    }
    (work / 'cleaned_independent_verification.json').write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
