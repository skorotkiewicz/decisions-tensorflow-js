import { fileURLToPath } from 'node:url';
import '@tensorflow/tfjs-backend-cpu';
import * as tf from '@tensorflow/tfjs-core';
import qna from '@tensorflow-models/qna';

export type Backend = 'cpu' | 'wasm';

export async function initBackend(backend: Backend) {
  if (backend === 'wasm') {
    const { setWasmPaths } = await import('@tensorflow/tfjs-backend-wasm');
    const dist = new URL('./dist/', import.meta.resolve('@tensorflow/tfjs-backend-wasm/package.json'));
    setWasmPaths(fileURLToPath(dist));
    // Use the local SIMD binary without depending on Emscripten worker support in Bun.
    tf.env().set('WASM_HAS_MULTITHREAD_SUPPORT', false);
  }
  if (!(await tf.setBackend(backend))) throw new Error(`Could not initialize TensorFlow.js ${backend}`);
}

export async function withLocalVocab<T>(vocabUrl: URL, load: () => Promise<T>): Promise<T> {
  // QnA 1.0.2 accepts a model URL but hard-codes the tokenizer URL.
  const upstreamVocab =
    'https://tfhub.dev/tensorflow/tfjs-model/mobilebert/1/processed_vocab.json?tfjs-format=file';
  const originalFetch = globalThis.fetch;
  globalThis.fetch = Object.assign(
    async (input: Parameters<typeof fetch>[0], init?: Parameters<typeof fetch>[1]) => {
      const url = input instanceof Request ? input.url : String(input);
      if (url === upstreamVocab) return originalFetch(vocabUrl, init);
      if (url.startsWith('file:')) return originalFetch(input, init);
      throw new Error(`Unexpected network request while loading offline QnA: ${url}`);
    },
    originalFetch,
  );
  try {
    return await load();
  } finally {
    globalThis.fetch = originalFetch;
  }
}

export async function loadLocalModel(backend: Backend = 'cpu') {
  const modelUrl = new URL('../model/model.json', import.meta.url);
  const vocabUrl = new URL('../model/processed_vocab.json', import.meta.url);
  if (!(await Bun.file(modelUrl).exists()) || !(await Bun.file(vocabUrl).exists())) {
    throw new Error('Local QnA files are missing. Run python3 scripts/download-model.py first.');
  }
  await initBackend(backend);
  return withLocalVocab(vocabUrl, () => qna.load({ modelUrl: modelUrl.href }));
}
