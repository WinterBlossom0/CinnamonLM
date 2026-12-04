"""Clean the original Minimal EN Corpus 2B v2 Parquet release in place.

Run with Python containing pyarrow, ftfy 6.3.1, and xxhash. g++ is needed to
compile the original overlap detector. The script can be copied to a freshly
downloaded release's cleaning/ directory and run once with --root and --work.
"""
import argparse
from collections import Counter, defaultdict
import ctypes
import hashlib
import itertools
import json
import os
from pathlib import Path
import re
import resource
import stat
import struct
import subprocess
import sys
import tempfile
import unicodedata

import ftfy
import pyarrow as pa
import pyarrow.parquet as pq
import xxhash

SPLITS = ('validation', 'train', 'anneal')
TRANSFORM_REVISION = 2
COLUMNS = ['document_id', 'source_id', 'text', 'metadata_json']
WORD = re.compile(r'\w+')
SPACE = re.compile(r'\s+')
PHONE = '<PHONE>'
PHONE_RE = re.compile(re.escape(PHONE))
FTFY_CONFIG = ftfy.TextFixerConfig(explain=False, replace_lossy_sequences=False)
RESIDUAL = re.compile(r'[\ufffd\x80-\x9f]|Ã[Â\ufffd]|â€(?=\s|$)|ï¿(?=\s|$)')
BOILERPLATE_ID = 'dclm-baseline:af12024df166ccc4169a2b1e45aa62798690d9c2de85964a31476e69df12b586'
BOILERPLATE_REASON = 'Forum terms of use and a login link only (phpBB template); accounts for 143 original overlap pairs.'

# Context rules operate on each placeholder independently so a contact footer
# cannot mask a corrupted equation or citation elsewhere on the same page.
LEFT_CONTACT = re.compile(
    r'(?i)\b(?:tel(?:ephone|ephone number)?\.?|ph\.?|fax|hotline|help[ -]?line|'
    r'phone(?: number)?|mobile(?: number)?|cell(?: phone)?|tty|tdd|voicemail|'
    r'toll[ -]free|switchboard|dial(?:ing)?|call(?:ing)?|contact(?:ing)?|'
    r'customer (?:service|support)|reservations|text(?:ing)? (?:us|me|at)|'
    r'sms|whatsapp|voice|press inquiries|coordinator at|information cent(?:er|re))'
    r'\b[\s(\[\w.,;:&/–—+-]{0,65}$'
)
RIGHT_CONTACT = re.compile(
    r'(?i)^[\s\])]*[,;:–—-]?\s*(?:'
    r'\(?toll[ -]free\b|\(?ext(?:ension)?\.?\s*\d|'
    r'\(?phone\b|\(?fax\b|\(?tty\b|or\s+(?:e-?mail|visit|call|speak|text)\b|'
    r'for\s+(?:an appointment|reservations|more information|assistance)\b|'
    r'or\s+(?:go to\s+)?(?:www\.|https?://)|\(?googlevoice\b|x\s+\d{2,5}\b)'
)
CONTACT_FIELD = re.compile(
    r'(?i)(?:phone\w*|\w*phone|tel|fax|displayNumber|fix_number|mobile\w*)'
    r'["\x27]?\s*[:=]\s*["\x27]*\s*\+?(?:\d{1,3}[- .])?\(?\s*$'
)
IDENTIFIER = re.compile(
    r'(?i)(?:10\.\d{4,9}/[^\s<>]{0,80}|orcid\.org/[^\s<>]{0,40}|'
    r'\b(?:ISBN(?:-1[03])?|ISSN|DOI|ORCID|DFARS|PMID|CAS(?: No\.)?|'
    r'ZIP(?: code)?|postal code|EIN|Tax ID|accession|serial number|'
    r'patent(?: no\.)?|part number|stock no\.?|SNI|NFPA|ISO|'
    r'IEC|P/N|IEEE|eISBN)\s*[:#=]?\s*)$'
)
NUMERIC_LEFT = re.compile(
    r'(?:\d[.,:/−–—]|\b0[xXbB]|\d[eE][-+]|'
    r'(?:\d[\s.,;|]+){2,}|(?:^|\s)[$€£¥]|'
    r'\d\s*[=+×÷*/^−–<>]\s*|'
    r'(?i:\b(?:from|between|in|year[s]?)\s+\d{3,4}\s+(?:and|to|through)\s+))$'
)
NUMERIC_RIGHT = re.compile(
    r'^(?:[.,:/−–—][+-]?\d|%|\s*[=+×÷*/^<>−]\s*[\d(]|'
    r'\s+[+-]?(?:\d+[\s.,;|]+){1,}\d|'
    r'(?i:\s*(?:km|cm|mm|kg|mg|ghz|mhz|ms|hz|amps?|volts?|'
    r'percent|million|billion|samples|bytes|pixels|units|dollars)\b)|'
    r'(?i:\s+(?:and|to|through)\s+(?:1[5-9]\d\d|20\d\d)\b))'
)
MATH_CONTEXT = re.compile(
    r'(?i)\b(?:binary|decimal|hexadecimal|checksum|bits?|'
    r'coordinates?|coefficient|calculate|calculation|matrix|'
    r'divisors|fibonacci|table\s+\d|standard deviation|'
    r'(?=input\s*:|output\s*:)(?:input|output))\b'
)
ADDRESS = re.compile(
    r'(?i)(?:\b[A-Z]{2}\s+\d{5}(?:-\d{4})?\b|\bstreet\b|\bavenue\b|'
    r'\baddress\b|\bp\.?\s*o\.?\s+box\b|\bcontact\s+us\b|\bget in touch\b)'
)
CONTACT_SITE = re.compile(
    r'(?i)(?:checkphonenumber|phone\-number[s]?/|/reverse-phone|/phone-lookup|/area-codes/)'
)
NUMERIC_SITE = re.compile(
    r'(?i)(?:metanumbers\.com|numbersaplenty\.com|oeis\.org|/oeis/|so[cn]r.*(?:data|model)|'
    r'/matlabcentral/cody/|/standards/CCSS\.Math/|/numerology/|/number-theory/)'
)
NUMERIC_FRAGMENT = re.compile(r'\d+|<PHONE>')
# Citation punctuation and code literals that represent numeric data.
NUMERIC_TABLE_LINE = re.compile(r'^[\s\d<PHONE>.,;%|:+−\-()[\]{}*/&^=]+$')


def classify_phone_context(left, right, line, url):
    if not line:
        return 'ambiguous'
    # Identifier evidence takes priority over an unrelated contact word nearby.
    if IDENTIFIER.search(left[-100:]):
        return 'numeric_identifier'
    if CONTACT_FIELD.search(left[-64:]) or re.search(r'(?i)\btel:\+?$', left):
        return 'contact'
    if CONTACT_SITE.search(url):
        return 'contact'
    before, after = left.rsplit('\n', 1)[-1], right.split('\n', 1)[0]
    if re.search(r'(?i)\b(?:phone|dial-up|pager|telephone|toll[ -]free|'
                 r'area code|telstra)\s+numbers?\b', line):
        return 'contact'
    if re.search(r'(?i)\b\d{4}\s*\([\d, –-]+\)\s*$', before):
        return 'numeric_identifier'
    if re.search(r'(?i)\b(?:fix_number|phone\w*|mobile\w*|fax)\b', right[:34]):
        return 'contact'
    if LEFT_CONTACT.search(left[-75:]) or RIGHT_CONTACT.search(right[:68]):
        return 'contact'
    if re.search(r'(?:\+\d{1,3}[ (.-]*\d{0,4}[ ).-]*|\b1-)$', before) and not MATH_CONTEXT.search(line):
        return 'contact'
    if re.search(r'(?i)\b(?:e-?mail|mailto)\b|<EMAIL>|\[email.protected\]', line):
        if not re.search(r'\b(?:DOI|ORCID|DFARS)\b', left, re.I):
            return 'contact'
    if ADDRESS.search(left[-85:]) and not re.search(r'[.,:/]$', left):
        return 'contact'
    # A dot or separator next to surviving numeric data, data arrays and
    # equations, years, numeric units, and rows with multiple numeric fields.
    if NUMERIC_LEFT.search(before) or NUMERIC_RIGHT.search(after):
        return 'numeric_value'
    if re.search(r'(?i)(?:\b\d{4}[.,]\s+(?:\d|\w+\s+\d)|'
                 r'\b\d+\s*\(\d+\)|\b(?:citation|volume|figure|vol|pp|fig)\.?\s*\d+)\s*$', before):
        return 'numeric_value'
    if re.search(r'^\s+\d{2,}(?:\s|[),.])', after) and (
            re.search(r'\d|[=\[|]', before) or MATH_CONTEXT.search(left + right)):
        return 'numeric_value'
    if re.search(r'^-\d{2,}(?:-\d{2,}){2,}\b', after) and MATH_CONTEXT.search(left + right):
        return 'numeric_value'
    if NUMERIC_TABLE_LINE.fullmatch(line) and len(NUMERIC_FRAGMENT.findall(line)) >= 2:
        return 'numeric_value'
    if NUMERIC_SITE.search(url) or MATH_CONTEXT.search(left + ' ' + right):
        return 'numeric_value'
    if re.search(r'(?i)(?:\b(?:years?|pages?|vol\.?|pp\.|no\.|range|born|died|'
                 r'model|dimensions?|temperature|longitude|latitude|CMDL_MS_IGNORE_WARNING)\b\s*[:=(]?\s*|'
                 r'[,;]\s*\d+\s*[-–]\s*)$', left):
        return 'numeric_value'
    return 'ambiguous'


def phone_evidence(text, url):
    matches = []
    for marker in PHONE_RE.finditer(text):
        left = text[max(0, marker.start()-110):marker.start()]
        right = text[marker.end():marker.end()+110]
        line = left.rsplit('\n', 1)[-1] + PHONE + right.split('\n', 1)[0]
        label = classify_phone_context(left, right, line, url)
        matches.append((label, left, right))
    return matches


def normalize(text):
    return SPACE.sub(' ', unicodedata.normalize('NFKC', text).casefold()).strip()


def source_family(source):
    return source.split('/', 1)[0]


def url_of(metadata):
    return metadata.get('url') or metadata.get('meta', {}).get('url') or ''


def url_key(url):
    # Match the original audit, now uniformly including Wikimedia URLs.
    return re.sub(r'^https?://(?:www\.)?', '', url.strip().lower()).split('#', 1)[0].rstrip('/')


def repair_encoding(text):
    # fix_encoding does not run ftfy's general quote, width, normalization,
    # line ending, or HTML entity fixers. ASCII never needs encoding repair.
    return text if text.isascii() else ftfy.fix_encoding(text, FTFY_CONFIG)


def damage(text):
    if text.isascii():
        return 0
    return len(RESIDUAL.findall(text))


START_MARK = re.compile(r'(?im)^\ufeff?[ \t]*\*{3,}[ \t]*START[ \t]+OF[ \t]+(?:TH(?:IS|E)[ \t]+)?PROJECT[ \t]+GUTENBERG\b')
END_MARK = re.compile(
    r'(?im)^[ \t]*(?:\*{3,}[ \t]*END(?:[ \t]*\*|[ \t]*$|[ \t]+(?:\d[ \t]+\[OF|'
    r'OF[ \t]+(?:TH(?:IS|E)[ \t]+)?PROJECT[ \t]+GUTENBERG\b|A WORD FROM PROJECT GUTENBERG))|'
    r'END[ \t]+OF[ \t]+(?:TH(?:IS|E)[ \t]+)?PROJECT[ \t]+GUTENBERG\b|'
    r'END OF THE[ \t]+\*{3,}[ \t]*END OF THIS PROJECT GUTENBERG\b)'
)
BROKEN_START = re.compile(r'\*{3,}[ \t]*\r?\n(?:[ \t]*\r?\n)+')
LICENSE_START = re.compile(
    r'(?im)^[ \t]*(?:\*+[ \t]*START[ :]+FULL[ \t]+LICENSE|'
    r'THE FULL PROJECT GUTENBERG LICENSE|'
    r'Section 1\. General Terms of Use and Redistributing Project Gutenberg|'
    r'\*+[ \t]+This file should be named\b)'
)
HEADER_FIELD = re.compile(
    r'(?im)^(?:Release Date|Posting Date|First Posted|Last Updated|'
    r'Language|Character set encoding|Produced by|\[Most recently updated):?\s*'
)

# Confirmed boundaries for damaged sentinels, keyed by Gutenberg catalogue ID.
BOOK_START_OVERRIDES = {
    '44673-8': 'JULY 20, 1895.\n',
    '8718-8': 'NEW YORK, SEPTEMBER 8, 1883\n',
    '18345-8': '[Illustration]',
    '38393-8': '1  Frontispiece: THE CITY OF SANTANDER',
    '22671-8': 'PUNCH, OR THE LONDON CHARIVARI\n',
    '42821-8': '{581}',
    '43253-8': 'PUNCH, OR THE LONDON CHARIVARI.\n',
    '39583-8': 'PUNCH, OR THE LONDON CHARIVARI.\n',
    '42791-8': '176.]\nSATURDAY',
    '35236-8': 'Characters following a carat',
    '16124-8': 'Entered according to Act of Congress',
    '13443-8': '[Illustration]',
    '36537-8': 'PUNCH, OR THE LONDON CHARIVARI.\n',
    '36187-8': '    PUNCH, OR THE LONDON CHARIVARI.\n',
    '16192-8': '[Illustration: THE GREAT ROUND',
    '44597-8': '64. PUBLISHED BY HARPER',
    '22698-8': 'PUNCH, OR THE LONDON CHARIVARI\n',
    '49886-8': 'NOV 8, 1881  106. PUBLISHED',
    '42488-8': '                         THE EXPOSITOR',
    '38261-8': '62.\nJANUARY 13, 1872.',
    '54468-8': '121. PUBLISHED BY HARPER',
    '30849-8': '       THE WORKS OF\n',
    # A damaged START line was joined to the beginning of body material.
    '45845-8': '  Russian Cousin\n',
    '31977-8': '   The\n  Fourth Massachusetts',
    '53831-0': '  italic\ntext is surrounded',
    '33874-8': ' WILD BEES, WASPS AND ANTS\n',
    '45964-8': ' DAY AND NIGHT STORIES\n',
    '36286-8': 'NATURAL HISTORY OF THE\n',
    '39179-8': "The author's use of accents was retained",
    '52762-0': '32.      SATURDAY, JANUARY 5, 1878.',
    '53387-0': 'Note: Bold text is surrounded',
    '60168-0': '                                MRS. AMES\n',
    '51780-0': '                                THE OLIVE\n',
    '40031-8': '[Illustration: HORSELYDOWN FAIR',
    '38997-8': 'Obvious typographical errors have been corrected.',
    '43366-8': 'On page 168, "Cocao"',
    '47455-8': '   The Fiction Factory\n',
    '50631-8': '                                ON WHEELS\n',
    '61536-0': '                       PERIODS OF EUROPEAN HISTORY',
}
BOOK_END_OVERRIDES = {
    '52762-0': "ER'S JOURNAL ***",
    '11611-8': ' THE MIRROR OF LITERATURE ***',
    '43266-8': ' LOST IN THE WILDS OF BRAZIL***',
    '65837-0': ' ON THE BORDERLAND***',
}


def book_bounds(text, book_id):
    start = START_MARK.search(text, 0, min(8000, len(text)))
    end = END_MARK.search(text, len(text)//2)
    legacy_end = LICENSE_START.search(text, len(text)//2) if end is None else None
    start_label, end_label = 'start_marker', 'end_marker'
    if start:
        tail = text[start.end():start.end()+480]
        closing = re.match(r'[^\n*]*(?:\n[ A-Z0-9,.:;()!?’\x27_&-]+)?\*{3,}', tail)
        if closing:
            first = start.end() + closing.end()
            if text.startswith('\r\n', first):
                first += 2
            elif text.startswith('\n', first):
                first += 1
        else:
            first = text.find('\n', start.end()) + 1
            start_label = 'truncated_start_marker'
    else:
        trailer = BROKEN_START.search(text, 0, min(1000, len(text)))
        if trailer and HEADER_FIELD.search(text, 0, trailer.start()):
            first = text.find('\n', trailer.start()) + 1
            start_label = 'damaged_start_marker_tail'
        else:
            first = 0
            start_label = 'missing_start_marker'
    if end:
        last = end.start()
    elif legacy_end:
        last = legacy_end.start()
        end_label = 'footer_marker'
    else:
        last = len(text)
        end_label = 'missing_end_marker'
    if book_id in BOOK_START_OVERRIDES:
        cue = BOOK_START_OVERRIDES[book_id]
        first = text.index(cue, 0, 8000)
        start_label = 'reviewed_damaged_start'
    if book_id in BOOK_END_OVERRIDES:
        cue = BOOK_END_OVERRIDES[book_id]
        last = text.index(cue, len(text)//2)
        end_label = 'reviewed_damaged_end'
    if not first < last:
        raise ValueError(f'Invalid Gutenberg boundaries for {book_id}')
    return first, last, start_label, end_label


def sha256(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def shards(root):
    for split in SPLITS:
        for path in sorted((root / split).glob('*.parquet')):
            yield path.relative_to(root).as_posix()


def batches(path, columns=None):
    reader = pq.ParquetFile(path)
    try:
        for index, batch in enumerate(reader.iter_batches(
                batch_size=256, use_threads=False, columns=columns)):
            yield batch.to_pylist()
            if index % 128 == 127:
                pa.default_memory_pool().release_unused()
    finally:
        reader.close()


def json_write(path, value):
    tmp = path.with_name('.' + path.name + '.tmp')
    try:
        tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def exact_book_slice(text, metadata):
    book_id = str(metadata['id'])
    start, end, start_label, end_label = book_bounds(text, book_id)
    return text[start:end], {'book_id': book_id, 'start_offset': start,
                            'end_offset': end, 'start_boundary': start_label,
                            'end_boundary': end_label}


def shingles(tokens):
    return {xxhash.xxh64_intdigest(' '.join(tokens[i:i+5]))
            for i in range(len(tokens)-4)}


class Overlap:
    def __init__(self, lib_path, validation_path):
        self.lib = ctypes.CDLL(str(lib_path))
        self.lib.add_validation.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ctypes.c_int]
        ptr = ctypes.POINTER(ctypes.c_int)
        self.lib.query.argtypes = [ctypes.c_char_p, ctypes.c_size_t, ptr, ptr, ctypes.c_int, ptr]
        self.records = []
        self.exact = defaultdict(list)
        for batch in batches(validation_path, ['document_id', 'text']):
            for row in batch:
                text = normalize(row['text'])
                encoded = text.encode()
                self.lib.add_validation(encoded, len(encoded), len(self.records))
                self.exact[hashlib.sha256(encoded).digest()].append(row['document_id'])
                self.records.append((row['document_id'], shingles(WORD.findall(text))))
        self.ids = (ctypes.c_int * len(self.records))()
        self.counts = (ctypes.c_int * len(self.records))()
        self.total = ctypes.c_int()
        self.candidates = 0

    def matches(self, encoded, tokens=None):
        exact = self.exact.get(hashlib.sha256(encoded).digest(), [])
        size = self.lib.query(encoded, len(encoded), self.ids, self.counts,
                              len(self.records), ctypes.byref(self.total))
        self.candidates += size
        hits = []
        if size:
            train = shingles(tokens if tokens is not None else WORD.findall(encoded.decode()))
            for k in range(size):
                document_id, val = self.records[self.ids[k]]
                common = len(train & val)
                union = len(train) + len(val) - common
                jac = common / union if union else 0
                training_containment = common / len(train) if train else 0
                validation_containment = common / len(val) if val else 0
                if jac >= .5 or (common >= 50 and max(training_containment, validation_containment) >= .5):
                    hits.append({'validation': document_id, 'jaccard5': jac,
                                 'training_containment5': training_containment,
                                 'validation_containment5': validation_containment,
                                 'shared_5grams': common, 'anchor_hits': self.counts[k]})
        return exact, sorted(hits, key=lambda x: x['validation'])


def fingerprint_row(digest, row):
    for column in COLUMNS:
        data = row[column].encode()
        digest.update(struct.pack('>Q', len(data)))
        digest.update(data)


def verify_pending(original, temporary, ledger, expected_count, expected_content):
    """Run in a fresh process before the parent calls os.replace."""
    original_schema = pq.read_schema(original)
    result = pq.ParquetFile(temporary)
    require(result.schema_arrow.equals(original_schema, check_metadata=True),
            'Temporary shard has different schema')
    require(result.schema_arrow.names == COLUMNS, 'Unexpected schema columns')
    require(result.metadata.num_rows == expected_count, 'Wrong temporary footer row count')
    removed = {r['document_id'] for r in ledger if r['action'] == 'removed'}
    original_kept = (
        row for batch in batches(original, ['document_id', 'source_id', 'metadata_json'])
        for row in batch if row['document_id'] not in removed
    )
    output_rows = (row for batch in batches(temporary) for row in batch)
    digest = hashlib.sha256()
    count = 0
    for before, after in itertools.zip_longest(original_kept, output_rows):
        require(before is not None and after is not None, 'Incorrect number of retained records')
        require(all(after[key] == value for key, value in before.items()),
                'Retained row order, source, or provenance differs')
        require(isinstance(after['text'], str) and bool(after['text'].strip()), 'Empty output text')
        fingerprint_row(digest, after)
        count += 1
    require(count == expected_count, 'Temporary decoded row count differs')
    require(digest.hexdigest() == expected_content, 'Temporary content digest differs')
    return {'sha256': sha256(temporary), 'rows_checked': count,
            'peak_rss_mib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024}


def snippet(text, offset, radius=50):
    return text[max(0, offset-radius):offset+radius]


def transform(row, split, validation_urls, overlap, before_normalized):
    text = row['text']
    meta = json.loads(row['metadata_json'])
    url = url_of(meta)
    document_id = row['document_id']
    source = source_family(row['source_id'])
    reasons, detail = [], {}
    if split == 'validation' and document_id == BOILERPLATE_ID:
        return None, ['validation_boilerplate'], {'explanation': BOILERPLATE_REASON}
    if split != 'validation':
        if document_id in ORIGINAL_PAIRS:
            reasons.append('original_audit_overlap')
            detail['matched_validation_ids'] = ORIGINAL_PAIRS[document_id]
        if url and url_key(url) in validation_urls:
            reasons.append('shared_validation_url')
            detail['normalized_url'] = url_key(url)
            detail['url_validation_ids'] = validation_urls[url_key(url)]
        if reasons:
            return None, reasons, detail

    if source == 'project-gutenberg':
        cleaned, bounds = exact_book_slice(text, meta)
        if cleaned != text:
            reasons.append('gutenberg_boilerplate')
            detail['gutenberg'] = bounds
    elif document_id in CODE_ENCODING_EXCEPTIONS:
        cleaned = text
        detail['encoding_edit_rejected'] = CODE_ENCODING_EXCEPTIONS[document_id]
    else:
        cleaned = repair_encoding(text)
        if cleaned != text:
            reasons.append('ftfy_encoding')
            position = next((i for i, (a, b) in enumerate(zip(text, cleaned)) if a != b),
                            min(len(text), len(cleaned)))
            detail['encoding_example'] = {'before': snippet(text, position),
                                          'after': snippet(cleaned, position)}
    require(bool(cleaned.strip()), f'Transform emptied document {document_id}')
    count = 0 if document_id in INTENTIONAL_CODE_FIXTURES else damage(cleaned)
    if count:
        detail['residual_markers'] = count
    if split != 'validation' and count >= 5 and count * 1000 >= len(cleaned):
        detail['residual_characters'] = len(cleaned)
        offset = RESIDUAL.search(cleaned).start()
        detail['damage_example'] = snippet(cleaned, offset)
        return None, reasons + ['residual_encoding_damage'], detail

    if PHONE in cleaned and split != 'validation':
        evidence = phone_evidence(cleaned, url)
        labels = Counter(label for label, _, _ in evidence)
        detail['phone_context_counts'] = dict(labels)
        for label, left, right in evidence:
            if label.startswith('numeric_'):
                detail['phone_example'] = left[-45:] + PHONE + right[:45]
                return None, reasons + ['numeric_phone_redaction'], detail
    if overlap is not None:
        normalized = before_normalized if cleaned == text else normalize(cleaned)
        exact, matches = overlap.matches(normalized.encode())
        if matches or exact:
            detail.update(post_transform_pairs=matches, post_transform_exact=exact)
            return None, reasons + ['post_transform_overlap'], detail
    return cleaned, reasons, detail


LEDGER_SCHEMA = pa.schema([
    pa.field('document_id', pa.string(), nullable=False),
    pa.field('split', pa.string(), nullable=False),
    pa.field('source_id', pa.string(), nullable=False),
    pa.field('source_family', pa.string(), nullable=False),
    pa.field('shard', pa.string(), nullable=False),
    pa.field('original_row', pa.int64(), nullable=False),
    pa.field('action', pa.string(), nullable=False),
    pa.field('reason', pa.string(), nullable=False),
    pa.field('reasons', pa.list_(pa.string()), nullable=False),
    pa.field('words_before', pa.int64(), nullable=False),
    pa.field('words_after', pa.int64(), nullable=False),
    pa.field('details_json', pa.large_string(), nullable=False),
])


def state_path(work, relative):
    return work / (relative.replace('/', '__') + '.json')


def rewrite_shard(root, work, relative, lib_path, url_path):
    path = root / relative
    journal = state_path(work, relative)
    split = relative.split('/')[0]
    validation_urls = json.loads(url_path.read_text()) if split != 'validation' else {}
    overlap = Overlap(lib_path, root / 'validation/shard-00000.parquet') if split != 'validation' else None
    schema = pq.read_schema(path)
    require(schema.names == COLUMNS, 'Unexpected input schema')
    expected = pq.ParquetFile(path).metadata.num_rows
    columns = defaultdict(Counter)
    ledger = []
    examples = {}
    order_digest = hashlib.sha256()
    retained = []
    original_index = 0
    fd, name = tempfile.mkstemp(prefix='.cleaning-', suffix='.tmp', dir=path.parent)
    temporary = Path(name)
    os.close(fd)
    try:
        with pq.ParquetWriter(temporary, schema, compression='zstd') as target:
            for batch in batches(path):
                for row in batch:
                    source = source_family(row['source_id'])
                    stats = columns[source]
                    before = row['text']
                    before_normalized = normalize(before)
                    before_count = len(WORD.findall(before_normalized))
                    stats.update(documents_before=1, words_before=before_count)
                    if PHONE in before:
                        stats['phone_documents_before'] += 1
                    cleaned, reasons, detail = transform(row, split, validation_urls, overlap, before_normalized)
                    if 'encoding_edit_rejected' in detail:
                        stats['ftfy_edits_rejected_after_review'] += 1
                    if cleaned is None:
                        action = 'removed'
                        after_count = 0
                    else:
                        action = 'changed' if cleaned != before else 'unchanged'
                        after_count = before_count if action == 'unchanged' else len(WORD.findall(normalize(cleaned)))
                        stats.update(documents_after=1, words_after=after_count)
                        if PHONE in cleaned:
                            stats['phone_documents_after'] += 1
                            if 'ambiguous' in detail.get('phone_context_counts', {}):
                                stats['phone_documents_after_with_ambiguous_context'] += 1
                        if 'residual_markers' in detail:
                            stats['documents_after_with_residual_markers'] += 1
                        row['text'] = cleaned
                        fingerprint_row(order_digest, row)
                        retained.append(row)
                    if source == 'project-gutenberg' and 'gutenberg' in detail:
                        g = detail['gutenberg']
                        stats[g['start_boundary']] += 1
                        stats[g['end_boundary']] += 1
                    stats[action] += 1
                    if action != 'unchanged':
                        stats.update(reasons)
                        ledger.append(dict(
                            document_id=row['document_id'], split=split, source_id=row['source_id'],
                            source_family=source, shard=relative, original_row=original_index,
                            action=action, reason=reasons[-1], reasons=reasons,
                            words_before=before_count, words_after=after_count,
                            details_json=json.dumps(detail, ensure_ascii=False, sort_keys=True),
                        ))
                        for reason in reasons:
                            key = source + '/' + reason
                            if key not in examples:
                                if reason == 'gutenberg_boilerplate':
                                    bounds = detail['gutenberg']
                                    cut = bounds['start_offset']
                                    example = {'before': before[max(0, cut-70):cut+70],
                                               'after': cleaned[:70] if cleaned else None}
                                elif reason == 'ftfy_encoding':
                                    example = detail['encoding_example']
                                else:
                                    fragment = detail.get('phone_example') or detail.get('damage_example')
                                    example = {'before': fragment, 'after': None} if fragment else {}
                                examples[key] = dict(document_id=row['document_id'], **example)
                    original_index += 1
                    if len(retained) >= 2048:
                        target.write_table(pa.Table.from_pylist(retained, schema=schema))
                        retained.clear()
                if original_index // 100000 != (original_index-len(batch)) // 100000:
                    print(relative, 'processed', original_index, 'MiB',
                          round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024), flush=True)
            if retained:
                target.write_table(pa.Table.from_pylist(retained, schema=schema))

        require(original_index == expected, 'Input scan row count differs from footer')
        removed = sum(s['removed'] for s in columns.values())
        output_count = expected - removed
        require(output_count == sum(s['documents_after'] for s in columns.values()),
                'Output count does not reconcile')
        with temporary.open('rb') as handle:
            os.fsync(handle.fileno())
        os.chmod(temporary, stat.S_IMODE(path.stat().st_mode))
        prepared = {'relative': relative, 'before_sha256': sha256(path),
                    'transform_revision': TRANSFORM_REVISION,
                    'temporary': str(temporary), 'documents_before': expected,
                    'documents_after': output_count, 'content_sha256': order_digest.hexdigest(),
                    'by_source': columns, 'ledger': ledger, 'examples': examples}
        json_write(journal, prepared)
        checked = subprocess.check_output([
            sys.executable, '-B', str(Path(__file__).resolve()), '--verify-shard',
            str(root), str(journal),
        ], text=True)
        prepared['verification'] = json.loads(checked)
        prepared['peak_rss_mib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
        json_write(journal, prepared)
        os.replace(temporary, path)
        dir_fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(dir_fd)
        finally:
            os.close(dir_fd)
        print(relative, 'replaced and verified', output_count, flush=True)
    finally:
        temporary.unlink(missing_ok=True)


def audit_shard(root, relative, lib_path, url_path, output):
    path = root / relative
    overlap = Overlap(lib_path, root / 'validation/shard-00000.parquet')
    validation_urls = json.loads(url_path.read_text())
    hits, exact, duplicate_urls = [], [], []
    total = 0
    for batch in batches(path):
        for row in batch:
            document_id = row['document_id']
            text = normalize(row['text']).encode()
            exact_ids, near_pairs = overlap.matches(text)
            hits.extend(dict(pair, training=document_id, shard=relative) for pair in near_pairs)
            exact.extend(dict(validation=id, training=document_id) for id in exact_ids)
            url = url_key(url_of(json.loads(row['metadata_json'])))
            if url and url in validation_urls:
                duplicate_urls.append({'url': url, 'training': document_id,
                                       'validation': validation_urls[url]})
            total += 1
    json_write(output, {'shard': relative, 'documents_scanned': total,
                        'candidate_pairs': overlap.candidates, 'flagged_pairs': hits,
                        'normalized_exact_matches': exact, 'shared_urls': duplicate_urls,
                        'peak_rss_mib': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024})
    print(relative, 'post-clean scan', total, 'near pairs', len(hits), flush=True)


def run_worker(*args):
    env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
               PYTHONDONTWRITEBYTECODE='1')
    subprocess.run([sys.executable, '-B', str(Path(__file__).resolve()), *map(str, args)],
                   check=True, env=env)


def merge_records(root, work, states, verified_originals, audit):
    cleaning = root / 'cleaning'
    by_split = {}
    by_step = defaultdict(lambda: defaultdict(Counter))
    changes = []
    cleaned_shards = []
    examples = {}
    for record in states:
        relative = record['relative']
        split = relative.split('/')[0]
        for source, counts in record['by_source'].items():
            by_split.setdefault(split, {}).setdefault(source, Counter()).update(counts)
        for row in record['ledger']:
            changes.append(row)
            for reason in row['reasons']:
                by_step[reason][split][row['source_family']] += 1
        examples.update(record['examples'])
        if split == 'validation':
            if 'project-gutenberg/gutenberg_boilerplate' in record['examples']:
                examples['validation/gutenberg_boilerplate'] = record['examples']['project-gutenberg/gutenberg_boilerplate']
        cleaned_shards.append({
            'path': relative, 'sha256_before': record['before_sha256'],
            'sha256': record['verification']['sha256'],
            'documents_before': record['documents_before'],
            'documents_after': record['documents_after'],
            'separate_process_rows_verified': record['verification']['rows_checked'],
            'rewrite_peak_rss_mib': record['peak_rss_mib'],
            'verifier_peak_rss_mib': record['verification']['peak_rss_mib'],
        })
    require(len({row['document_id'] for row in changes}) == len(changes),
            'Duplicate document in cleaning ledger')
    totals = {}
    for split, sources in by_split.items():
        totals[split] = Counter()
        for counts in sources.values():
            totals[split].update(counts)
        require(totals[split]['documents_before'] == totals[split]['documents_after'] + totals[split]['removed'],
                'Split row counts do not reconcile')
    ledger_path = cleaning / 'changes.parquet'
    temp_path = cleaning / '.changes.parquet.tmp'
    try:
        pq.write_table(pa.Table.from_pylist(changes, schema=LEDGER_SCHEMA), temp_path,
                       compression='zstd')
        actual = pq.read_table(temp_path)
        require(actual.schema.equals(LEDGER_SCHEMA), 'Ledger schema differs')
        require(actual.num_rows == len(changes) and actual.to_pylist() == changes,
                'Ledger round trip differs')
        os.replace(temp_path, ledger_path)
    finally:
        temp_path.unlink(missing_ok=True)
    summary = {
        'original_checksum_manifest': 'manifests/files.sha256',
        'original_checksums_verified': verified_originals,
        'scope': 'Released train, anneal and validation text Parquet shards',
        'word_definition': 'Unicode \\w+ after NFKC, casefolding, and whitespace collapse',
        'ftfy': ftfy.__version__,
        'pyarrow': pa.__version__,
        'rejected_ftfy_edits': CODE_ENCODING_EXCEPTIONS,
        'rules': {
            'ftfy_encoding': 'ftfy.fix_encoding with replace_lossy_sequences=False; Gutenberg interiors excluded',
            'residual_encoding_damage': 'At least five selected residual encoding markers and at least one match per 1000 characters; train/anneal only',
            'residual_pattern': RESIDUAL.pattern,
            'numeric_phone_redaction': 'Remove train/anneal documents with evidence of a non-contact numeric redaction in the remaining text; ambiguous contexts retained',
            'gutenberg_boilerplate': 'Preserve exact slices between standard, damaged or legacy Gutenberg boundaries',
            'original_audit_overlap': '162 original pairs less 143 for the validation-only terms-of-use exception',
            'validation_boilerplate': BOILERPLATE_REASON,
            'shared_validation_url': 'Lowercase, remove HTTP(S) and www., drop fragments and trailing slashes; use original validation URLs',
            'post_transform_overlap': 'Remove newly retrieved near-copy or exact pairs before writing',
        },
        'split_totals': totals, 'by_split_and_source': by_split,
        'counts_by_step_split_source': by_step,
        'unique_removed': sum(row['action'] == 'removed' for row in changes),
        'unique_changed': sum(row['action'] == 'changed' for row in changes),
        'examples': examples, 'shards': cleaned_shards,
        'ledger_sha256': sha256(ledger_path), 'post_clean_overlap_audit': audit,
    }
    json_write(cleaning / 'summary.json', summary)
    return summary


def main(root, work, jobs):
    from concurrent.futures import ThreadPoolExecutor
    require(ftfy.__version__ == '6.3.1', 'ftfy 6.3.1 is required')
    work = work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    root = root.resolve()
    cleaning = root / 'cleaning'
    cleaning.mkdir(exist_ok=True)

    originals = {}
    for line in (root / 'manifests/files.sha256').read_text().splitlines():
        digest, relative = line.split(maxsplit=1)
        originals[relative] = digest
    paths = list(shards(root))
    expected = {p for p in originals if p.endswith('.parquet') and p.split('/')[0] in SPLITS}
    require(set(paths) == expected, 'Unexpected shard inventory')
    verified_originals = []
    pending = []
    for relative, digest in originals.items():
        path = root / relative
        if not path.is_file():
            continue
        actual = sha256(path)
        if actual == digest:
            verified_originals.append(relative)
            if relative in expected:
                pending.append(relative)
        else:
            journal = state_path(work, relative)
            require(relative in expected and journal.is_file(), f'Original checksum differs for {relative}')
            state = json.loads(journal.read_text())
            require(state.get('before_sha256') == digest and state.get('verification', {}).get('sha256') == actual,
                    f'Shard differs from release and verified cleaning state: {relative}')
            verified_originals.append(relative)
    print('Checksum preflight passed for all shards', flush=True)

    url_path = work / 'original_validation_urls.json'
    validation = 'validation/shard-00000.parquet'
    if validation in pending:
        validation_urls = defaultdict(list)
        for batch in batches(root / validation, ['document_id', 'metadata_json']):
            for row in batch:
                key = url_key(url_of(json.loads(row['metadata_json'])))
                if key:
                    validation_urls[key].append(row['document_id'])
        json_write(url_path, validation_urls)
    require(url_path.is_file(), 'Validation URL inventory is required for resuming')
    library = work / 'clean_fingerprints.so'
    subprocess.run(['g++', '-O3', '-std=c++17', '-shared', '-fPIC', '-x', 'c++', '-',
                    '-o', str(library)], check=True, input=FINGERPRINT_CPP, text=True,
                   env=dict(os.environ, TMPDIR=str(work)))
    if validation in pending:
        run_worker('--rewrite-shard', root, work, validation, library, url_path)
    train_pending = [p for p in paths if p != validation and p in pending]
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        futures = [pool.submit(run_worker, '--rewrite-shard', root, work, p, library, url_path)
                   for p in train_pending]
        for f in futures:
            f.result()
    train_paths = [p for p in paths if p != validation]
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        futures = [pool.submit(run_worker, '--audit-shard', root, p, library, url_path,
                               work / ('audit-' + p.replace('/', '__') + '.json'))
                   for p in train_paths]
        for f in futures:
            f.result()
    audit = [json.loads((work / ('audit-' + p.replace('/', '__') + '.json')).read_text()) for p in train_paths]
    states = [json.loads(state_path(work, p).read_text()) for p in paths]
    for state in states:
        require(sha256(root / state['relative']) == state['verification']['sha256'],
                f'Final SHA-256 differs from verified temp shard: {state["relative"]}')
    summary = merge_records(root, work, states, verified_originals, audit)
    print(json.dumps({k: summary[k] for k in ('unique_removed', 'unique_changed', 'split_totals')}),
          flush=True)


def cli():
    if len(sys.argv) > 1:
        action, *args = sys.argv[1:]
        if action == '--verify-shard':
            root, journal = map(Path, args)
            state = json.loads(journal.read_text())
            if not state['relative'].startswith('validation/'):
                require(state.get('transform_revision') == TRANSFORM_REVISION,
                        'Discard temporary shard made before the literal code guard')
            print(json.dumps(verify_pending(root / state['relative'], Path(state['temporary']),
                                            state['ledger'], state['documents_after'],
                                            state['content_sha256'])))
            return
        if action == '--rewrite-shard':
            root, work, relative, library, urls = args
            rewrite_shard(Path(root), Path(work), relative, Path(library), Path(urls))
            return
        if action == '--audit-shard':
            root, relative, library, urls, out = args
            audit_shard(Path(root), relative, Path(library), Path(urls), Path(out))
            return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument('--work', type=Path, default=Path(__file__).resolve().parent / 'work')
    parser.add_argument('--jobs', type=int, choices=(1, 2, 3), default=3)
    options = parser.parse_args()
    main(options.root, options.work, options.jobs)


CODE_ENCODING_EXCEPTIONS = {
    "stack-edu-python:224638207ee8f85c869c8579a636c3ba00183c172a677f855846b5bbc845c59b": "Operator table contains intended multiplication and overbar symbols.",
    "stack-edu-java:74cb99169c37b37cdd40a7c54e1842a3da77d0f01d28948276819f593ba007c3": "Decoder defines literal character-set lookup tables.",
    "stack-edu-java:089a258ea92f1a073c625632e9c92c33f106af5a97ede63eb25823c8d286af2c": "ftfy partially recoded a different legacy encoding and produced mixed-script text.",
    "stack-edu-java:63b20c980facff29e739130bc8c841a0eaacd2a9b55b219d46700190e47a1a08": "ftfy partially recoded a different legacy encoding and produced mixed-script text.",
    "stack-edu-cpp:47d4e338d848e5f23662086742eab2dcf409a4eaad462e0a60a58b06ee69e3bb": "ftfy partially recoded a different legacy encoding and produced mixed-script text.",
    "stack-edu-java:8a64662d9a1d03549eff277ef0ffbc743ed5d26da4237df321c1f662f028dfd4": "ftfy partially recoded a different legacy encoding and produced mixed-script text.",
    "stack-edu-ruby:e8151a018001a80a69d5c2befa1d37dabaa369d0cc441326c945722bbcc20426": "String substitutions deliberately match the original mojibake.",
    "stack-edu-cpp:27e0f5400564a0c98df75476a0cae3af97368de233accd5cfe55801f17295df0": "ftfy partially recoded a different legacy encoding and produced mixed-script text.",
    "stack-edu-c:24d156cdb657b03240abc29a6491853e7054391c501f8b6339c8d29b7ab61b76": "ftfy partially recoded a different legacy encoding and produced mixed-script text.",
    "stack-edu-java:c1003fcd42fe75d2bab307169c510824b3199d3d96a5ea4c7bca51f19c438efa": "ftfy partially recoded a different legacy encoding and produced mixed-script text.",
    "stack-edu-cpp:6c384ed50d2ccf0f1614f58542b00b55610b0f1131cbb7dbe7ba38968d949f4d": "ftfy partially recoded a different legacy encoding and produced mixed-script text.",
    "stack-edu-cpp:211133f3554bf1be5a8d1bb7db92833b7c0cd204f50be4398baf917dd4e06417": "ftfy partially recoded a different legacy encoding and produced mixed-script text.",
    "stack-edu-php:c9492686eb260e7264256d6199abff38e5ec3900753ef963b07b267248e4185b": "Encoding test fixtures deliberately contain malformed text.",
    "stack-edu-cpp:26332157f56532bb8c7a0c0e99ad68b085741ba0c1ac3e3e2bb3edc0d79908ab": "ftfy partially recoded a different legacy encoding and produced mixed-script text.",
    "stack-edu-cpp:b83301e04a0810d32a9421f57bfcdf9faaf58cf76da31ba7d3363b99275b3ef1": "ftfy partially recoded a different legacy encoding and produced mixed-script text.",
    "stack-edu-cpp:d30a7a23b94e0c6621ce1fe7ac7fbaa8622b97537500d4865975f45dc6d7998b": "ftfy partially recoded a different legacy encoding and produced mixed-script text.",
    "stack-edu-c:9937b8810494441ec3ebdad475139c49933483be77a4de7015339bcd9d7268ba": "ftfy partially recoded a different legacy encoding and produced mixed-script text.",
    "stack-edu-java:3e0178f8732bd707cd7e16574c07df6563a822918c0999ec2a1e5d89817786cc": "ftfy partially recoded a different legacy encoding and produced mixed-script text."
}

INTENTIONAL_CODE_FIXTURES = frozenset({
    'stack-edu-python:224638207ee8f85c869c8579a636c3ba00183c172a677f855846b5bbc845c59b',
    'stack-edu-java:74cb99169c37b37cdd40a7c54e1842a3da77d0f01d28948276819f593ba007c3',
    'stack-edu-ruby:e8151a018001a80a69d5c2befa1d37dabaa369d0cc441326c945722bbcc20426',
    'stack-edu-php:c9492686eb260e7264256d6199abff38e5ec3900753ef963b07b267248e4185b',
})

# The original audit evidence is embedded for replay without audit files.
ORIGINAL_PAIRS = {
    "finemath-4plus:155871543f5e215170e0ac2b42e1b9f0ff3793afcb8b89f8764764c126634c00": [
        "finemath-4plus:2c0fb375683d98db221c9fa8912c5cb1b9338633c357d66f1f9ced7f6c75261d"
    ],
    "wikinews-en:64d721aeac423b288eb8e142f417cb967e871b33ab36a1aae4998d86def8591b": [
        "fineweb-edu:fa6d13dd446ce48fab924d53590044a9286b2b65dd8fe492717ddcff453c1f65"
    ],
    "fineweb-edu:241502b81d9f53154464273916c1a11893a290e8ad283a6a512ce656b788e41e": [
        "fineweb-edu:4850504ae547fdc4b1aca1c69ce9211b748b76bf551b8f6fef8c6cb164b5916c"
    ],
    "finemath-4plus:09fc0c5ac3841ff4367ba73edb4bb1dcab83d6a539512079916ae3acb0cca40a": [
        "finemath-4plus:fd44be0314210e8af476b873de8f3290c2eb665b1497f407c829bf67a9bf4e07"
    ],
    "finemath-4plus:98785b18f27e3a3ec0f99f99fb36d4af098ac861e79aa367d15718b50ece3119": [
        "finemath-4plus:ccaa27fa34cd15848a1fc54035403fa2f01278e76a828ad48613850a4923b037"
    ],
    "finemath-4plus:c9454eaf57fc904ae7016502be6f5c7dccef65604c4b3dd4366bde983bee0b8b": [
        "finemath-4plus:03b9c18a3f3eadf0f4df753ff05f6bc25d4429cdd64f027dd4481b666e021021"
    ],
    "fineweb-edu:01b2289a73b55ec35cd75738bc91a0d84f1da2c5f875254bb32b5c5d4bbd0044": [
        "dclm-baseline:37021881a1dd4984ac6a730d04e6f5a7d71515ddc829abce30bb3f5ffd653515"
    ],
    "fineweb-edu:6ba94ae6874ffe0ce2b63af22a66ddab78a965722e0320793888743ac12d2347": [
        "fineweb-edu:2ebb66d8f51ae22806de2e0cf138b59714da27a79598dac48ef37a7ed2b23bee"
    ],
    "finemath-4plus:6e5287b3892875a7d76845eb587141e491a93aaf2be59d078ac6b14d07c2edb7": [
        "finemath-4plus:ce8ace0adf4a0faa06dd82788a51c7e71c484d5e83a507f5a03c5861723ec353"
    ],
    "fineweb-edu:193148ef2d78bd87b29141171149788825d20d41d33af8ba0104b8f87c7ca83b": [
        "fineweb-edu:52cc00a334c836fdfacdcdbef71a61502e9a253627a59ce8618b2c5c53fa6f6e"
    ],
    "finemath-4plus:8c1e11ec6858ce2c4893f2e5fba5279b1fd535629f01861c8dc778507bc1ed4a": [
        "finemath-4plus:03b9c18a3f3eadf0f4df753ff05f6bc25d4429cdd64f027dd4481b666e021021"
    ],
    "dclm-baseline:720609df9fedc3bd96c64b22124bb497aaba3e3b0c00d808297c9f59861910b1": [
        "dclm-baseline:e2f6b8d29c19ec2c326549002a0f6ab6e36013bb53f9b9c783596ec7ac946c7d"
    ],
    "finemath-4plus:0b1fee62c64d4a41555cad8ca02c6696c619ad6411b57c1b3b75a5e6b25d988b": [
        "finemath-4plus:2c0fb375683d98db221c9fa8912c5cb1b9338633c357d66f1f9ced7f6c75261d"
    ],
    "finemath-4plus:4e901d2d8fe6eb1bf7e6c34c78634cf4dc0a62fed3ad00f1a28d8a52b07c26f0": [
        "finemath-4plus:03b9c18a3f3eadf0f4df753ff05f6bc25d4429cdd64f027dd4481b666e021021"
    ],
    "stack-edu-python:8cacd1d5ccece8cad81cfbebdbca9cd471148eb085162d5c818588518d3a3a60": [
        "stack-edu-python:849fb54072b3ade2407830e3ebf7411857ee3977fadcd75cc37fe6ba6f879c1d"
    ],
    "finemath-4plus:ced599f42ddb6763ed19ca5d7df22c2639e259420ccf2aee696c022ab49fd900": [
        "finemath-4plus:03b9c18a3f3eadf0f4df753ff05f6bc25d4429cdd64f027dd4481b666e021021"
    ],
    "fineweb-edu:37f044c2f85dbeb034a3eabb0771076f73b14f8c4860666aa7f0d8ef6a0d2445": [
        "fineweb-edu:f306b8294f69418169ce40b17aef227f503ded4620bb0a47e7778e63d3ef686a"
    ],
    "finemath-4plus:8075f739d6ed69e50f0a99e39be47416034f71cee006fa94953770b7e35c790c": [
        "finemath-4plus:ccaa27fa34cd15848a1fc54035403fa2f01278e76a828ad48613850a4923b037"
    ],
    "wikipedia-en:731b98e9ec973372fd7cfa495308f5cd5f62111d3873d383c8dc9b7c06f05ff8": [
        "fineweb-edu:63bd7cb52ec590d652c59aafbfb221bdf19e231e1bb7d46d3455c11e7f626998"
    ]
}

# Exact detector source from work/fingerprints.cpp.
FINGERPRINT_CPP = r"""
#include <algorithm>
#include <cstdint>
#include <deque>
#include <unordered_map>
#include <unordered_set>
#include <vector>
// Validation-centred winnowing: 64-byte grams, minima in 64-gram windows.
// A common normalized 127-byte span necessarily has a common fingerprint.
static uint64_t mix(uint64_t x){x^=x>>30;x*=0xbf58476d1ce4e5b9ULL;x^=x>>27;x*=0x94d049bb133111ebULL;return x^(x>>31);}
static std::vector<uint64_t> fp(const unsigned char*s,size_t n){
 std::vector<uint64_t> out;if(n<64)return out;
 uint64_t h=0,p=1;for(int i=0;i<64;i++){h=h*257+s[i]+1;if(i<63)p*=257;}
 std::deque<std::pair<uint64_t,size_t>> q;
 for(size_t i=0;i+64<=n;i++){
  if(i)h=(h-(s[i-1]+1)*p)*257+s[i+63]+1;
  uint64_t v=mix(h);while(!q.empty()&&q.back().first>=v)q.pop_back();q.emplace_back(v,i);
  while(q.front().second+64<=i)q.pop_front();
  if(i>=63&&(out.empty()||out.back()!=q.front().first))out.push_back(q.front().first);
 }
 std::sort(out.begin(),out.end());out.erase(std::unique(out.begin(),out.end()),out.end());return out;
}
static std::unordered_map<uint64_t,std::vector<int>> index_;
static std::vector<int> sizes_;
extern "C" {
int add_validation(const unsigned char*s,size_t n,int id){auto v=fp(s,n);if((int)sizes_.size()<=id)sizes_.resize(id+1);sizes_[id]=v.size();for(auto h:v)index_[h].push_back(id);return v.size();}
int query(const unsigned char*s,size_t n,int*ids,int*counts,int cap,int*total){
 auto v=fp(s,n);*total=v.size();std::unordered_map<int,int> hits;
 for(auto h:v){auto it=index_.find(h);if(it==index_.end())continue;for(auto id:it->second)hits[id]++;}
 int k=0;for(auto p:hits)if(p.second>=3&&k<cap){ids[k]=p.first;counts[k]=p.second;k++;}return k;
}
size_t index_size(){return index_.size();}
}
"""

if __name__ == "__main__":
    cli()
