#!/usr/bin/env python3
"""Fit a decision head on the local MobileBERT QnA encoder and export a Bun model."""

import argparse
from collections import defaultdict
import gzip
from hashlib import sha256
from itertools import groupby
import json
import math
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


def encoder_files(base):
    manifest = json.loads((base / 'model.json').read_text(encoding='utf-8'))
    files = {'model.json', 'processed_vocab.json'}
    for group in manifest['weightsManifest']:
        for name in group['paths']:
            path = Path(name)
            if path.is_absolute() or '..' in path.parts or path.suffix != '.bin':
                raise ValueError(f'invalid encoder shard path: {name}')
            files.add(name)
    return sorted(files)


def encoder_fingerprint(base):
    # Invalidate on any weights, tokenizer, or preprocessing code change.
    paths = [base / name for name in encoder_files(base)]
    paths += [ROOT / name for name in (
        'src/decision-encoder.ts', 'src/local-qna.ts', 'src/decisions.ts',
        'scripts/extract-decision-features.ts', 'bun.lock',
    )]
    digest = sha256(b'decision-features-v1')
    for path in paths:
        with path.open('rb') as file:
            digest.update(sha256_file(file))
    return digest.digest()


def sha256_file(file):
    digest = sha256()
    for block in iter(lambda: file.read(1024 * 1024), b''):
        digest.update(block)
    return digest.digest()


def encode(rows, base, np, *, cache=None, fingerprint=None, progress=False, split='examples'):
    from tqdm import tqdm

    def collect(lines, title, copy=None):
        features = []
        for line in tqdm(lines, total=len(rows), desc=title, unit='row', disable=not progress):
            row = json.loads(line)
            keys = row['keys']
            matrix = np.array(row['features'], dtype=np.float64)
            if matrix.shape != (len(keys), 1024) or len(keys) < 2 or not np.isfinite(matrix).all():
                raise ValueError('invalid feature vectors from the local encoder')
            gold = keys.index(row['target']) if row['target'] is not None else None
            target = np.full(len(keys), 1 / len(keys) if gold is None else 0.0)
            if gold is not None:
                target[gold] = 1.0
            features.append((matrix, target, gold))
            if copy is not None:
                copy.write(line)
        if len(features) != len(rows):
            raise ValueError(f'expected {len(rows)} encoded rows, got {len(features)}')
        return features

    text = ''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in rows)
    cached = None
    if cache is not None:
        cache.mkdir(parents=True, exist_ok=True)
        key = sha256((fingerprint or encoder_fingerprint(base)) + text.encode('utf-8')).hexdigest()
        cached = cache / f'{key}.jsonl.gz'
        if cached.is_file():
            try:
                with gzip.open(cached, 'rt', encoding='utf-8') as file:
                    features = collect(file, f'Loading cached {split}')
                print(f'Loaded {len(features)} cached {split} rows', flush=True)
                return features
            except (OSError, EOFError, ValueError, KeyError) as error:
                print(f'Rebuilding unreadable {split} feature cache: {error}', file=sys.stderr, flush=True)

    with tempfile.TemporaryFile(mode='w+', encoding='utf-8') as input_file:
        input_file.write(text)
        input_file.seek(0)
        command = ['bun', 'run', '--no-install', str(ROOT / 'scripts' / 'extract-decision-features.ts'), str(base)]
        with subprocess.Popen(command, stdin=input_file, stdout=subprocess.PIPE, text=True, encoding='utf-8', cwd=ROOT) as job:
            pending = None
            try:
                if cached is None:
                    features = collect(job.stdout, f'Encoding {split}')
                else:
                    with tempfile.NamedTemporaryFile(dir=cache, suffix='.part', delete=False) as temp:
                        pending = Path(temp.name)
                    with gzip.open(pending, 'wt', encoding='utf-8', compresslevel=1) as file:
                        features = collect(job.stdout, f'Encoding {split}', file)
                if job.wait():
                    raise subprocess.CalledProcessError(job.returncode, command)
                if pending is not None:
                    pending.replace(cached)
                return features
            finally:
                if job.poll() is None:
                    job.kill()
                if pending is not None:
                    pending.unlink(missing_ok=True)


def probabilities(np, matrix, weights):
    logits = matrix @ weights
    exp = np.exp(logits - logits.max())
    return exp / exp.sum()


def select_device(requested):
    if requested == 'cpu':
        return 'cpu', None
    try:
        import torch

        device = 'cuda:0' if requested in ('auto', 'cuda') else requested
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA is unavailable in this PyTorch installation')
        if int(device.split(':')[1]) >= torch.cuda.device_count():
            raise RuntimeError(f'{device} does not name a visible GPU')
        # Probe the driver and whether this build has kernels for the GPU.
        torch.ones((2, 2), device=device).mv(torch.ones(2, device=device)).sum().item()
        return device, torch
    except (ImportError, OSError, RuntimeError) as error:
        if requested == 'auto':
            print(f'CUDA unavailable ({error}); using CPU.', file=sys.stderr, flush=True)
            return 'cpu', None
        raise ValueError(f'{requested} unavailable: {error}. Install a CUDA-enabled PyTorch build that '
                         'supports your GPU, or use --device cpu.') from error


def cuda_gradient(np, torch, device, examples):
    # Group equal-size criteria so the full-batch CUDA update needs no padding.
    buckets = defaultdict(list)
    for matrix, target, _ in examples:
        buckets[len(target)].append((matrix, target))
    batches = []
    for bucket in buckets.values():
        for start in range(0, len(bucket), 128):
            matrices, targets = zip(*bucket[start:start + 128])
            batches.append((torch.from_numpy(np.stack(matrices).astype(np.float32)),
                            torch.from_numpy(np.stack(targets).astype(np.float32))))

    def gradient(weights):
        result = torch.zeros_like(weights)
        for matrix, target in batches:
            matrix, target = matrix.to(device), target.to(device)
            error = (matrix @ weights).softmax(dim=-1) - target
            result += matrix.flatten(0, 1).T.mv(error.flatten())
        return result
    return gradient


def checkpoint_score(np, validation, weights):
    correct = 0
    loss = 0.0
    for matrix, target, gold in validation:
        prob = probabilities(np, matrix, weights)
        correct += gold is not None and int(np.argmax(prob)) == gold
        loss -= float(target @ np.log(prob.clip(1e-12)))
    return correct, -loss / len(validation)


def fit(np, examples, steps, learning_rate, *, validation=(), eval_every=25, patience=8,
        device='cpu', torch=None, progress=False):
    from tqdm import tqdm

    width = examples[0][0].shape[1]
    if torch is None:
        weights = np.zeros(width)

        def gradient(w):
            result = np.zeros_like(w)
            for matrix, target, _ in examples:
                result += matrix.T @ (probabilities(np, matrix, w) - target)
            return result

        def snapshot(w):
            return w.copy()
    else:
        weights = torch.zeros(width, device=device)
        gradient = cuda_gradient(np, torch, device, examples)

        def snapshot(w):
            return w.detach().cpu().numpy().copy()

    best_key = None
    best = None
    best_step = 0
    stale = 0
    with tqdm(range(1, steps + 1), desc=f'Fitting head ({device})', unit='step', disable=not progress) as bar:
        for step in bar:
            weights -= learning_rate * (gradient(weights) / len(examples) + 0.001 * weights)
            if validation and (step % eval_every == 0 or step == steps):
                candidate = snapshot(weights)
                key = checkpoint_score(np, validation, candidate)
                if best_key is None or key > best_key:
                    best_key, best, best_step, stale = key, candidate, step, 0
                else:
                    stale += 1
                bar.set_postfix(val_correct=key[0], best_step=best_step)
                if patience and stale >= patience:
                    break
    return (best, best_step) if best is not None else (snapshot(weights), steps)


def tune_margin(np, examples, weights):
    # Maximize validation decisions that match gold (including expected abstentions).
    # On a tie prefer more correct answers, then fewer incorrect selections.
    floor = 0.001
    ranked = []
    correct = sum(gold is None for _, _, gold in examples)
    for matrix, _, gold in examples:
        prob = probabilities(np, matrix, weights)
        first = int(np.argmax(prob))
        gap = float(prob[first] - np.partition(prob, -2)[-2])
        if gap >= floor:
            ranked.append((gap, int(first == gold), int(gold is None)))
    ranked.sort(reverse=True)
    best_margin = (1 + ranked[0][0]) / 2 if ranked else floor
    best = (correct, 0, 0) if best_margin < 1 else (-1, 0, 0)
    selected = 0
    selected_correct = 0
    groups = [(gap, list(group)) for gap, group in groupby(ranked, key=lambda row: row[0])]
    for i, (gap, group) in enumerate(groups):
        selected_correct += sum(hit for _, hit, _ in group)
        correct += sum(hit - abstention for _, hit, abstention in group)
        selected += len(group)
        if (metric := (correct, selected_correct, -selected)) > best:
            next_gap = groups[i + 1][0] if i + 1 < len(groups) else floor
            best = metric
            best_margin = (gap + next_gap) / 2
    return min(best_margin, math.nextafter(1, 0))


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
    files = encoder_files(base)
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
    parser.add_argument('--device', default='cpu', help='head fitting device: cpu, auto, cuda, or cuda:N (encoder stays on WASM/CPU)')
    parser.add_argument('--no-progress', action='store_true', help='disable tqdm progress bars')
    parser.add_argument('--feature-cache', type=Path, default=ROOT / '.feature-cache')
    parser.add_argument('--no-feature-cache', action='store_true', help='disable reading and writing the feature cache')
    parser.add_argument('--eval-every', type=int, default=25, help='validate every N fitting steps')
    parser.add_argument('--patience', type=int, default=8, help='stop after N non-improving validation checks (0 disables)')
    parser.add_argument('--tune-margin', action='store_true', help='choose the abstention gap on --validation')
    args = parser.parse_args()
    if args.steps < 1 or not 0 < args.learning_rate <= 1 or not 0 < args.min_margin < 1:
        parser.error('steps must be positive, learning rate in (0,1], and min-margin in (0,1)')
    if args.device not in ('cpu', 'auto', 'cuda') and not (args.device.startswith('cuda:') and args.device[5:].isascii() and args.device[5:].isdecimal()):
        parser.error('--device must be cpu, auto, cuda, or cuda:N')
    if args.eval_every < 1 or args.patience < 0:
        parser.error('--eval-every must be positive and --patience must be nonnegative')
    if args.tune_margin and not args.validation:
        parser.error('--tune-margin requires --validation')
    base, output = args.base.resolve(), args.output.resolve()
    if output.exists():
        parser.error(f'{output} already exists; choose a different --output')
    if shutil.which('bun') is None:
        parser.error('bun is required to run the local encoder')
    try:
        import numpy as np
        import tqdm  # noqa: F401
    except ImportError:
        parser.error('Install training dependencies: python -m pip install -r requirements/training.txt')
    device, torch = select_device(args.device)

    training = read_jsonl(args.train)
    validation = read_jsonl(args.validation) if args.validation else []
    if state_keys(training) & state_keys(validation):
        raise ValueError('training and validation share identical states; split by state instead of by question')
    print(f'Fitting device: {device}; frozen encoder: WASM/CPU', flush=True)
    cache = None if args.no_feature_cache else args.feature_cache
    fingerprint = encoder_fingerprint(base) if cache is not None else None
    encode_options = {'cache': cache, 'fingerprint': fingerprint, 'progress': not args.no_progress}
    data = encode(training, base, np, split='training', **encode_options)
    if all(gold is None for _, _, gold in data):
        raise ValueError('training needs at least one labeled, non-abstention example')
    val_data = encode(validation, base, np, split='validation', **encode_options) if validation else []
    weights, best_step = fit(np, data, args.steps, args.learning_rate, validation=val_data,
                             eval_every=args.eval_every, patience=args.patience, device=device,
                             torch=torch, progress=not args.no_progress)
    if val_data:
        print(f'Selected checkpoint at step {best_step} using validation top-1 accuracy and log loss', flush=True)
    margin = tune_margin(np, val_data, weights) if args.tune_margin else args.min_margin
    if args.tune_margin:
        print(f'Validation-selected abstention margin: {margin:.6f}', flush=True)
    training_metrics = evaluate(np, data, weights, margin)
    print(f'Training metrics (not a generalization test): {training_metrics}', flush=True)
    validation_metrics = None
    if val_data:
        validation_metrics = evaluate(np, val_data, weights, margin)
        print(f'Validation metrics: {validation_metrics}', flush=True)
        if validation_metrics['labeled'] and not validation_metrics['selected']:
            print('Warning: the model abstained on every validation example at this margin. '
                  'Compare argmax_correct with labeled before changing the margin.', file=sys.stderr, flush=True)
    export(base, output, {
        'format': 'mobilebert-decision-head-v1',
        'weights': weights.tolist(),
        'min_margin': margin,
        'fitting_device': device,
        'fitting_steps': best_step,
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
