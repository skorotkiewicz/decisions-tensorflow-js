#!/usr/bin/env python3
"""Fit a decision head on the local MobileBERT QnA encoder and export a Bun model."""

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]


def read_jsonl(path):
    rows = []
    for number, line in enumerate(path.read_text(encoding='utf-8').splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
            if not isinstance(row, dict) or not {'state', 'type', 'instructions', 'expected'} <= row.keys():
                raise ValueError('expected state, type, instructions, and expected fields')
            rows.append(row)
        except ValueError as error:
            raise ValueError(f'{path}:{number}: {error}') from error
    if not rows:
        raise ValueError(f'{path}: no training examples')
    return rows


def state_keys(rows):
    return {row['state'].strip() if isinstance(row['state'], str) else
            json.dumps(row['state'], sort_keys=True, ensure_ascii=False) for row in rows}


def encode(rows, base, np):
    result = subprocess.run(
        ['bun', 'run', '--no-install', str(ROOT / 'scripts' / 'extract-decision-features.ts'), str(base)],
        input=''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows),
        text=True, stdout=subprocess.PIPE, check=True, cwd=ROOT,
    )
    features = []
    for line in result.stdout.splitlines():
        row = json.loads(line)
        keys = row['keys']
        matrix = np.array(row['features'], dtype=np.float64)
        if matrix.ndim != 2 or matrix.shape != (len(keys), 1024) or not np.isfinite(matrix).all():
            raise ValueError('invalid feature vectors from the local encoder')
        gold = keys.index(row['target']) if row['target'] is not None else None
        target = np.full(len(keys), 1 / len(keys) if gold is None else 0.0)
        if gold is not None:
            target[gold] = 1.0
        features.append((matrix, target, gold))
    if len(features) != len(rows):
        raise ValueError('encoder did not return one feature group per example')
    return features


def probabilities(np, matrix, weights):
    logits = matrix @ weights
    exp = np.exp(logits - logits.max())
    return exp / exp.sum()


def fit(np, examples, steps, learning_rate):
    # Full-batch listwise softmax; examples with expected:null teach abstention.
    weights = np.zeros(examples[0][0].shape[1])
    for _ in range(steps):
        gradient = np.zeros_like(weights)
        for matrix, target, _ in examples:
            gradient += matrix.T @ (probabilities(np, matrix, weights) - target)
        weights -= learning_rate * (gradient / len(examples) + 0.001 * weights)
    return weights


def evaluate(np, examples, weights, margin):
    selected = 0
    selected_correct = 0
    correct_abstentions = 0
    argmax_correct = 0
    labeled = 0
    gaps = []
    for matrix, _, gold in examples:
        prob = probabilities(np, matrix, weights)
        first = int(np.argmax(prob))
        gap = float(prob[first] - np.partition(prob, -2)[-2])
        gaps.append(gap)
        if gold is not None:
            labeled += 1
            argmax_correct += first == gold
        if gap >= margin:
            selected += 1
            selected_correct += first == gold
        else:
            correct_abstentions += gold is None
    return {
        'correct': selected_correct + correct_abstentions,
        'selected': selected,
        'examples': len(examples),
        'selected_correct': selected_correct,
        'correct_abstentions': correct_abstentions,
        'argmax_correct': argmax_correct,
        'labeled': labeled,
        'mean_margin': round(sum(gaps) / len(gaps), 4) if gaps else 0,
    }


def export(base, output, head):
    # Stage a self-contained bundle before making it visible to the server.
    output.parent.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((base / 'model.json').read_text(encoding='utf-8'))
    files = {'model.json', 'processed_vocab.json'}
    for group in manifest['weightsManifest']:
        for name in group['paths']:
            path = Path(name)
            if path.is_absolute() or '..' in path.parts or path.suffix != '.bin':
                raise ValueError(f'invalid encoder shard path: {name}')
            files.add(name)
    with tempfile.TemporaryDirectory(prefix='.decision-export-', dir=output.parent) as temp:
        staging = Path(temp) / 'bundle'
        staging.mkdir()
        for name in files:
            target = staging / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(base / name, target)
        (staging / 'decision-head.json').write_text(
            json.dumps(head, allow_nan=False, separators=(',', ':')) + '\n', encoding='utf-8',
        )
        if output.exists():
            raise ValueError(f'{output} already exists; choose a different --output')
        staging.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train', type=Path, required=True, help='JSONL labeled examples (not the regression suite)')
    parser.add_argument('--validation', type=Path, help='optional held-out JSONL for accuracy and coverage')
    parser.add_argument('--base', type=Path, default=ROOT / 'model', help='local downloaded TF.js QnA model')
    parser.add_argument('--output', type=Path, default=ROOT / 'model-finetuned')
    parser.add_argument('--steps', type=int, default=400, help='full-batch gradient steps (default: 400)')
    parser.add_argument('--learning-rate', type=float, default=0.25)
    parser.add_argument('--min-margin', type=float, default=0.12, help='minimum probability gap to choose an answer')
    args = parser.parse_args()
    if args.steps < 1 or not 0 < args.learning_rate <= 1 or not 0 < args.min_margin < 1:
        parser.error('steps must be positive, learning rate in (0,1], and min-margin in (0,1)')
    base, output = args.base.resolve(), args.output.resolve()
    if output.exists():
        parser.error(f'{output} already exists; choose a different --output')
    if shutil.which('bun') is None:
        parser.error('bun is required to run the local encoder')
    try:
        import numpy as np
    except ImportError:
        parser.error('NumPy is required: python -m pip install -r requirements/training.txt')

    training = read_jsonl(args.train)
    validation = read_jsonl(args.validation) if args.validation else []
    if state_keys(training) & state_keys(validation):
        raise ValueError('training and validation share identical states; split by state instead of by question')
    print(f'Encoding {len(training)} training examples with the frozen local MobileBERT graph', flush=True)
    data = encode(training, base, np)
    if all(gold is None for _, _, gold in data):
        raise ValueError('training needs at least one labeled, non-abstention example')
    weights = fit(np, data, args.steps, args.learning_rate)
    training_metrics = evaluate(np, data, weights, args.min_margin)
    print(f'Training metrics (not a generalization test): {training_metrics}', flush=True)
    validation_metrics = None
    if validation:
        validation_metrics = evaluate(np, encode(validation, base, np), weights, args.min_margin)
        print(f'Held-out metrics: {validation_metrics}', flush=True)
        if validation_metrics['labeled'] and not validation_metrics['selected']:
            print('Warning: the model abstained on every validation example at this margin. '
                  'Compare argmax_correct with labeled before changing the margin.', file=sys.stderr, flush=True)
    export(base, output, {
        'format': 'mobilebert-decision-head-v1',
        'weights': weights.tolist(),
        'min_margin': args.min_margin,
        'training': training_metrics,
        'validation': validation_metrics,
    })
    print(f'Exported offline model to {output}')


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        print(f'Training failed: {error}', file=sys.stderr)
        sys.exit(1)
