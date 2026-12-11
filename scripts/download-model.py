#!/usr/bin/env python3
"""Download the TensorFlow.js QnA model and keep interrupted transfers."""

import argparse
import http.client
import json
from pathlib import Path
import re
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen


# The legacy TF Hub route redirects to this Kaggle model variation.
KAGGLE = 'https://www.kaggle.com/api/v1/models/tensorflow/mobilebert/tfJs/mobilebert/1/download'
TFHUB = 'https://tfhub.dev/tensorflow/tfjs-model/mobilebert/1'
DEFAULT_OUTPUT = Path(__file__).resolve().parents[1] / 'model'


class UnexpectedPage(ValueError):
    pass


def manifest_paths(path):
    with path.open(encoding='utf-8') as file:
        manifest = json.load(file)
    groups = manifest.get('weightsManifest') if isinstance(manifest, dict) else None
    if not isinstance(groups, list) or not groups:
        raise ValueError(f'{path.name}: missing weightsManifest')
    paths = []
    for group in groups:
        entries = group.get('paths') if isinstance(group, dict) else None
        if not isinstance(entries, list) or not entries:
            raise ValueError(f'{path.name}: missing weight shard paths')
        for name in entries:
            if not isinstance(name, str) or not re.fullmatch(
                r'[\w-][\w.-]*(?:/[\w-][\w.-]*)*\.bin', name
            ):
                raise ValueError(f'{path.name}: invalid weight shard path: {name!r}')
            paths.append(name)
    return list(dict.fromkeys(paths))


def validate_vocab(path):
    with path.open(encoding='utf-8') as file:
        vocab = json.load(file)
    if not isinstance(vocab, list) or not vocab or not all(isinstance(t, str) for t in vocab):
        raise ValueError(f'{path.name}: expected a JSON list of tokenizer tokens')


def transfer(url, partial, offset, timeout):
    headers = {'Accept-Encoding': 'identity'}
    if offset:
        headers['Range'] = f'bytes={offset}-'
    try:
        response = urlopen(Request(url, headers=headers), timeout=timeout)
    except HTTPError as error:
        with error:
            if error.code == 416 and offset:
                match = re.fullmatch(r'bytes \*/(\d+)', error.headers.get('Content-Range', ''))
                if match and offset == int(match[1]):
                    # The prior run got all the bytes but did not rename the file.
                    return
                partial.unlink()
                raise OSError('saved byte range no longer fits; restarting') from error
            raise

    with response:
        if response.headers.get_content_type() in ('text/html', 'application/xhtml+xml'):
            raise UnexpectedPage('server returned a web page instead of a model file')
        if response.headers.get('Content-Encoding', 'identity').lower() != 'identity':
            raise ValueError('server returned an encoded response; expected raw model bytes')

        if response.status == 206:
            match = re.fullmatch(r'bytes (\d+)-(\d+)/(\d+)',
                                 response.headers.get('Content-Range', ''))
            if not match:
                raise ValueError('invalid Content-Range in resume response')
            start, end, total = map(int, match.groups())
            if not offset or start != offset or not start <= end < total:
                raise ValueError('server returned the wrong byte range; partial file left unchanged')
            expected_end = end + 1
            mode = 'ab'
        elif response.status == 200:
            # Some servers ignore Range. Replace the partial rather than appending.
            if offset:
                print('  Server ignored the range request; restarting this file.', flush=True)
            length = response.headers.get('Content-Length')
            total = expected_end = int(length) if length is not None else None
            mode = 'wb'
        else:
            raise ValueError(f'unexpected HTTP status {response.status}')

        with partial.open(mode) as file:
            # Save what has arrived without waiting for a full block.
            for chunk in iter(lambda: response.read1(64 * 1024), b''):
                file.write(chunk)
        size = partial.stat().st_size
        if expected_end is not None and size > expected_end:
            partial.unlink()
            raise OSError('server sent more bytes than advertised; restarting')
        if total is not None and size != total:
            raise OSError(f'incomplete transfer ({size:,} of {total:,} bytes)')
        if not size:
            raise OSError('empty response')


def download(base, name, output, attempts, timeout, validate=None):
    target = output / name
    if target.is_file():
        print(f'{name}: already downloaded', flush=True)
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + '.part')
    url = f'{base}/{quote(name)}' + ('?tfjs-format=file' if base == TFHUB else '')

    for attempt in range(1, attempts + 1):
        offset = partial.stat().st_size if partial.exists() else 0
        action = f'resuming at byte {offset:,}' if offset else 'downloading'
        print(f'{name}: {action} ({attempt}/{attempts})', flush=True)
        try:
            transfer(url, partial, offset, timeout)
        except HTTPError as error:
            if error.code not in (408, 429) and not 500 <= error.code < 600:
                raise
            failure = error
        except (URLError, OSError, http.client.HTTPException) as error:
            failure = error
        else:
            if validate:
                try:
                    validate(partial)
                except ValueError:
                    partial.unlink()
                    raise
            partial.replace(target)
            print(f'{name}: saved {target.stat().st_size:,} bytes', flush=True)
            return

        if attempt == attempts:
            raise OSError(f'{name}: {failure}. Rerun to resume.') from failure
        delay = min(2 ** min(attempt - 1, 5), 30)
        print(f'  {failure}; retrying in {delay}s', file=sys.stderr, flush=True)
        time.sleep(delay)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEFAULT_OUTPUT,
                        help='destination directory (default: model/ at the repository root)')
    parser.add_argument('--base-url',
                        help='use a specific HTTP(S) mirror instead of Kaggle with TF Hub fallback')
    parser.add_argument('--attempts', type=int, default=5, help='attempts per file (default: 5)')
    parser.add_argument('--timeout', type=int, default=30,
                        help='network inactivity timeout in seconds (default: 30)')
    args = parser.parse_args()
    base = args.base_url.rstrip('/') if args.base_url is not None else KAGGLE
    if not base.startswith(('http://', 'https://')):
        parser.error('--base-url must start with http:// or https://')
    if args.attempts < 1 or args.timeout < 1:
        parser.error('--attempts and --timeout must be positive')

    def fetch(name, validate=None):
        try:
            download(base, name, args.output, args.attempts, args.timeout, validate)
        except (HTTPError, UnexpectedPage) as error:
            unavailable = isinstance(error, UnexpectedPage) or error.code in (401, 403, 404, 410)
            if args.base_url is not None or not unavailable:
                raise
            print(f'  Kaggle could not serve {name} ({error}); trying the legacy TF Hub URL.',
                  file=sys.stderr, flush=True)
            download(TFHUB, name, args.output, args.attempts, args.timeout, validate)

    try:
        fetch('model.json', manifest_paths)
        shards = manifest_paths(args.output / 'model.json')
        fetch('processed_vocab.json', validate_vocab)
        for name in shards:
            fetch(name)
    except KeyboardInterrupt:
        print('\nInterrupted. Rerun the same command to resume.', file=sys.stderr)
        return 130
    except (OSError, ValueError) as error:
        print(f'Download failed: {error}', file=sys.stderr)
        return 1
    print(f'Model and vocabulary are ready in {args.output.resolve()}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
