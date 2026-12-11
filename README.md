# TensorFlow.js QnA

Download the MobileBERT model used by `@tensorflow-models/qna` with Python 3
(no extra Python packages required):

```sh
python3 download-model.py
```

This saves `model.json`, the weight shards listed in its manifest, and
`processed_vocab.json` in `model/`. If a transfer fails or you stop it with
Ctrl+C, rerun the same command. Completed files are skipped, and `.part` files
resume from their saved byte offset when the server supports HTTP range requests.
A slow connection is fine as long as data keeps arriving; to allow longer pauses
or more attempts, use `--timeout 90 --attempts 10`.

Use `--output DIR` to save elsewhere or `--base-url URL` to download the same
files from an HTTP mirror. Start with a clean output directory when changing to
an incompatible model or mirror.

## Run offline with Bun

After installing dependencies (`bun install`) and downloading the model once,
run the TypeScript demo:

```sh
bun run index.ts
```

No local HTTP server or internet connection is needed at runtime. The demo reads
`model.json` and its weight shards through `file://` URLs and redirects QnA's
hard-coded tokenizer request to `model/processed_vocab.json`.
The CPU backend can take a while to warm up on the first load.
