#!/usr/bin/env python3
"""Build balanced decision-model train/validation JSONL from pinned Hugging Face data."""

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
from hashlib import sha256
from itertools import groupby
import json
from pathlib import Path
import random
import re
import shutil
import sys
import tempfile
import time
import unicodedata
from urllib.parse import quote
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class Source:
    repo: str
    revision: str
    license: str
    train: str
    validation: str | None
    columns: tuple = ()

    @property
    def url(self):
        return f'https://huggingface.co/datasets/{self.repo}'


SOURCES = {
    'boolq': Source('google/boolq', '35b264d03638db9f4ce671b711558bf7ff0f80d5', 'cc-by-sa-3.0',
                    'data/train-00000-of-00001.parquet', 'data/validation-00000-of-00001.parquet',
                    ('passage', 'question', 'answer')),
    'squad': Source('rajpurkar/squad_v2', '3ffb306f725f7d2ce8394bc1873b24868140c412', 'cc-by-sa-4.0',
                    'squad_v2/train-00000-of-00001.parquet', 'squad_v2/validation-00000-of-00001.parquet',
                    ('id', 'context', 'question', 'answers')),
    'bitext': Source('bitext/Bitext-customer-support-llm-chatbot-training-dataset',
                     '430d1a89bd93bd1fa23c16f29dd53e73f0087443', 'cdla-sharing-1.0',
                     'Bitext_Sample_Customer_Support_Training_Dataset_27K_responses-v11.csv', None),
    'goemotions': Source('google-research-datasets/go_emotions', 'add492243ff905527e67aeb8b80c082af02207c3', 'apache-2.0',
                        'simplified/train-00000-of-00001.parquet', 'simplified/validation-00000-of-00001.parquet',
                        ('id', 'text', 'labels')),
    'sst5': Source('SetFit/sst5', 'e51bdcd8cd3a30da231967c1a249ba59361279a3', 'not-declared',
                   'train.jsonl', 'dev.jsonl'),
}
DEFAULT_SOURCES = ('boolq', 'squad', 'bitext', 'goemotions')
ROUTES = {
    'billing': 'Billing, payments, invoices, fees, or refunds',
    'account': 'Account access, account settings, or subscriptions to the newsletter',
    'orders': 'Order placement, changes, cancellation, or order tracking',
    'shipping': 'Shipping methods, delivery, or delivery addresses',
    'support': 'Contacting support or submitting feedback',
}
ROUTE_BY_CATEGORY = {
    'CANCELLATION_FEE': 'billing', 'INVOICE': 'billing', 'PAYMENT': 'billing', 'REFUND': 'billing',
    'ACCOUNT': 'account', 'NEWSLETTER': 'account', 'ORDER': 'orders',
    'DELIVERY': 'shipping', 'SHIPPING': 'shipping', 'CONTACT': 'support', 'FEEDBACK': 'support',
}


def clean(text):
    return ' '.join(text.split())


def state_key(text):
    return clean(unicodedata.normalize('NFKC', text)).casefold()


def label_key(text):
    tokens = re.findall(r'[^\W_]+', unicodedata.normalize('NFKC', text).lower())
    if len(tokens) > 1 and tokens[0] in ('a', 'an', 'the'):
        tokens = tokens[1:]
    return ' '.join(tokens)


def download(source, filename, args):
    path = args.cache_dir / source.repo / source.revision / filename
    if path.is_file() and path.stat().st_size:
        return path
    if args.offline:
        raise ValueError(f'not cached: {source.repo}/{filename}; run once without --offline')
    path.parent.mkdir(parents=True, exist_ok=True)
    url = f'{source.url}/resolve/{source.revision}/{quote(filename)}'
    print(f'Downloading {source.repo}/{filename}', file=sys.stderr, flush=True)
    for attempt in range(3):
        partial = None
        try:
            with tempfile.NamedTemporaryFile(dir=path.parent, suffix='.part', delete=False) as tmp:
                partial = Path(tmp.name)
                with urlopen(url, timeout=60) as response:
                    shutil.copyfileobj(response, tmp)
                    size = tmp.tell()
                    length = response.headers.get('Content-Length')
                    if not size or (length is not None and size != int(length)):
                        raise OSError('incomplete dataset download')
            partial.replace(path)
            return path
        except OSError:
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)
        finally:
            if partial is not None:
                partial.unlink(missing_ok=True)


def read_rows(path, columns):
    if path.suffix == '.parquet':
        from pyarrow.parquet import ParquetFile

        with ParquetFile(path) as file:
            for batch in file.iter_batches(batch_size=2048, columns=columns):
                yield from batch.to_pylist()
    else:
        with path.open(encoding='utf-8-sig', newline='') as file:
            if path.suffix == '.csv':
                yield from csv.DictReader(file)
            else:
                for line in file:
                    if line.strip():
                        yield json.loads(line)


def decision(state, instructions, kind, expected, method, criteria=None, source_id=None):
    row = {'state': clean(state), 'type': kind, 'instructions': clean(instructions), 'expected': expected}
    if criteria is not None:
        row['criteria'] = criteria
    return row, method, source_id


def convert_boolq(rows):
    for row in rows:
        if type(row['answer']) is bool:
            question = row['question'].rstrip(' ?.')
            if question:
                yield decision(row['passage'], question[0].upper() + question[1:] + '?',
                               'noul', row['answer'], 'original_boolean')


def convert_squad(rows, rng, max_chars):
    # The published shards keep questions for a passage together.
    for context, records in groupby(rows, key=lambda row: row['context']):
        if not context or len(clean(context)) > max_chars:
            continue
        records = list(records)
        pool = {}
        for row in records:
            for span in row['answers']['text']:
                value = clean(span)
                key = label_key(value)
                if key and len(value) <= 120:
                    pool.setdefault(key, value)
        if len(pool) < 2:
            continue
        for row in records:
            answers = row['answers']['text']
            gold = next((clean(answer) for answer in answers
                         if len(clean(answer)) <= 120 and label_key(answer) in pool), None)
            if answers and gold is None:
                continue
            aliases = [label_key(answer) for answer in answers if label_key(answer)]
            distractors = [value for key, value in pool.items() if not any(
                f' {alias} ' in f' {key} ' or f' {key} ' in f' {alias} ' for alias in aliases
            )]
            rng.shuffle(distractors)
            options = distractors[:3 if gold is not None else 4]
            if gold is not None:
                options.append(gold)
            if len(options) < 2:
                continue
            rng.shuffle(options)
            criteria = dict(zip('abcd', options))
            expected = next((key for key, text in criteria.items() if text == gold), None)
            yield decision(context, row['question'], 'choice', expected,
                           'span_with_same_passage_distractors' if gold is not None else 'annotated_unanswerable',
                           criteria, row['id'])


def convert_bitext(rows, split, seed):
    intents = defaultdict(set)
    for row in rows:
        route = ROUTE_BY_CATEGORY.get(row['category'])
        if route:
            intents[route].add(row['intent'])
    held_out = set()
    for route, group in sorted(intents.items()):
        order = sorted(group, key=lambda intent: sha256(f'{seed}:{route}:{intent}'.encode()).digest())
        if len(order) > 1:
            held_out.update(order[:max(1, round(len(order) * 0.2))])
    for row in rows:
        route = ROUTE_BY_CATEGORY.get(row['category'])
        if route and ((row['intent'] in held_out) == (split == 'validation')):
            yield decision(row['instruction'], 'Which support team should handle this request?',
                           'choice', route, 'category_to_routing_group', ROUTES, row['intent'])


def convert_goemotions(rows):
    # Google's simplified ClassLabel IDs: anger=2, annoyance=3, neutral=27.
    levels = {27: 0, 3: 1, 2: 2}
    for row in rows:
        labels = row['labels']
        if len(labels) == 1 and labels[0] in levels:
            yield decision(row['text'], 'Which label best describes anger expressed in this message?',
                           'score', levels[labels[0]], 'single_emotion_to_anger_rubric',
                           ['Neutral', 'Annoyance', 'Anger'], row['id'])


def convert_sst5(rows):
    for row in rows:
        if type(row['label']) is int and 0 <= row['label'] <= 4:
            yield decision(row['text'], 'How positive is this review?', 'score', row['label'],
                           'original_five_level_sentiment',
                           ['Very negative', 'Negative', 'Neutral', 'Positive', 'Very positive'])


def stratified_sample(rows, name, limit, blocked, max_chars, rng):
    # Reservoir sampling keeps memory bounded while scanning the original splits.
    groups = defaultdict(list)
    seen_per_group = Counter()
    for row, method, source_id in rows:
        key = state_key(row['state'])
        if not key or key in blocked or len(row['state']) > max_chars or not 1 <= len(row['instructions']) <= 250:
            continue
        expected = row['expected']
        stratum = method if name == 'squad' else json.dumps(expected)
        pool = groups[stratum]
        seen_per_group[stratum] += 1
        item = key, row, method, source_id
        if len(pool) < limit:
            pool.append(item)
        else:
            index = rng.randrange(seen_per_group[stratum])
            if index < limit:
                pool[index] = item

    for pool in groups.values():
        rng.shuffle(pool)
    order = sorted(groups)
    if name == 'squad' and len(order) == 2:
        order = ['span_with_same_passage_distractors'] * 3 + ['annotated_unanswerable']
    selected = []
    while order and len(selected) < limit:
        made_progress = False
        for stratum in order:
            pool = groups[stratum]
            while pool and pool[-1][0] in blocked:
                pool.pop()
            if not pool:
                continue
            item = pool.pop()
            blocked.add(item[0])
            selected.append(item[1:])
            made_progress = True
            if len(selected) == limit:
                break
        if not made_progress:
            break
    return selected


def build_split(split, names, files, blocked, args):
    result = []
    stats = {}
    limit = args.train_per_source if split == 'train' else args.validation_per_source
    for name in names:
        source = SOURCES[name]
        path = files[name, split]
        rng = random.Random(f'{args.seed}:{name}:{split}')
        rows = read_rows(path, source.columns)
        if name == 'squad':
            converted = convert_squad(rows, rng, args.max_state_chars)
        elif name == 'bitext':
            converted = convert_bitext(list(rows), split, args.seed)
        else:
            converted = {'boolq': convert_boolq, 'goemotions': convert_goemotions, 'sst5': convert_sst5}[name](rows)
        items = stratified_sample(converted, name, limit, blocked, args.max_state_chars, rng)
        print(f'{name:10} {split:10} {len(items):4}/{limit} selected', file=sys.stderr)
        if not items:
            raise ValueError(f'no usable {split} examples from {name}; check filters and source data')
        stats[name] = dict(Counter(json.dumps(row['expected']) for row, _, _ in items))
        input_split = 'train' if name == 'bitext' else ('dev' if name == 'sst5' and split == 'validation' else split)
        for row, method, source_id in items:
            row['source'] = {
                'dataset': source.repo, 'revision': source.revision, 'license': source.license,
                'split': input_split, 'label_source': method,
            }
            if source_id is not None:
                row['source']['id' if name != 'bitext' else 'intent'] = source_id
            result.append(row)
    random.Random(f'{args.seed}:{split}').shuffle(result)
    return result, stats


def excluded_states(path):
    if not path.is_file():
        raise ValueError(f'holdout file not found: {path}')
    with path.open(encoding='utf-8') as file:
        return {state_key(state if isinstance(state, str) else json.dumps(state, ensure_ascii=False, separators=(',', ':')))
                for line in file if line.strip() for state in [json.loads(line)['state']]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out-dir', type=Path, default=ROOT / 'dataset')
    parser.add_argument('--cache-dir', type=Path, default=ROOT / '.dataset-cache')
    parser.add_argument('--sources', nargs='+', choices=SOURCES, default=DEFAULT_SOURCES,
                        help='defaults to boolq squad bitext goemotions; sst5 has no declared license')
    parser.add_argument('--train-per-source', type=int, default=100)
    parser.add_argument('--validation-per-source', type=int, default=20)
    parser.add_argument('--max-state-chars', type=int, default=1000, help='skip longer passages instead of cutting evidence')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--exclude', type=Path, default=ROOT / 'data' / 'cases.jsonl', help='JSONL holdout whose states must not appear in output')
    parser.add_argument('--offline', action='store_true', help='read pinned files from the local cache only')
    parser.add_argument('--overwrite', action='store_true', help='allow replacing previous prepared splits')
    args = parser.parse_args()
    if min(args.train_per_source, args.validation_per_source) < 1 or not 1 <= args.max_state_chars <= 4000:
        parser.error('split limits must be positive and --max-state-chars must be 1–4000')
    names = tuple(dict.fromkeys(args.sources))
    outputs = [args.out_dir / name for name in ('train.jsonl', 'validation.jsonl', 'sources.json')]
    if not args.overwrite and any(path.exists() for path in outputs):
        parser.error(f'{args.out_dir} already has prepared data; use --overwrite or choose a new --out-dir')
    if 'sst5' in names:
        print('SST-5: the SetFit mirror declares no license; verify the upstream terms before use.', file=sys.stderr)
    if any(SOURCES[name].train.endswith('.parquet') for name in names):
        try:
            import pyarrow.parquet  # noqa: F401
        except ImportError:
            parser.error('Install Parquet support: python -m pip install -r requirements/dataset.txt')
    blocked = excluded_states(args.exclude)
    files = {}
    for name in names:
        source = SOURCES[name]
        files[name, 'train'] = download(source, source.train, args)
        files[name, 'validation'] = download(source, source.validation, args) if source.validation else files[name, 'train']
    # Reserve validation contexts first, including across sources. Sample only one row per state.
    validation, val_counts = build_split('validation', names, files, blocked, args)
    training, train_counts = build_split('train', names, files, blocked, args)
    meta = {
        'seed': args.seed, 'max_state_chars': args.max_state_chars,
        'excluded_holdout': str(args.exclude),
        'train': train_counts, 'validation': val_counts,
        'sources': {name: {'url': SOURCES[name].url, 'revision': SOURCES[name].revision, 'license': SOURCES[name].license}
                    for name in names},
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.prepare-', dir=args.out_dir) as temp:
        for data, target in zip((training, validation, meta), outputs):
            pending = Path(temp) / target.name
            with pending.open('w', encoding='utf-8') as file:
                if isinstance(data, list):
                    for row in data:
                        file.write(json.dumps(row, ensure_ascii=False) + '\n')
                else:
                    file.write(json.dumps(data, ensure_ascii=False, indent=2) + '\n')
            pending.replace(target)
    print(f'Wrote {len(training)} training and {len(validation)} validation rows to {args.out_dir}')


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, KeyError) as error:
        sys.exit(f'Dataset preparation failed: {error}')
