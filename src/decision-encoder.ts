import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';
import { loadTokenizer, CLS_INDEX, SEP_INDEX } from '@tensorflow-models/qna/dist/bert_tokenizer.js';
import { loadGraphModel } from '@tensorflow/tfjs-converter';
import * as tf from '@tensorflow/tfjs-core';
import type { Question } from './decisions.ts';
import { initBackend, withLocalVocab, type Backend } from './local-qna.ts';

// Format v1 and its head are tied to the pinned MobileBERT QnA graph's encoder.
const SEQUENCE_LENGTH = 384;
const ENCODER_LAYER = 'bert/encoder/layer_23/output/bottleneck/FakeLayerNorm/add';
const HIDDEN_SIZE = 512;
export const FEATURE_SIZE = HIDDEN_SIZE * 2;

export function getCandidates(question: Question): [key: string, label: string][] {
  const candidates: [string, string][] = question.type === 'noul'
    ? [['false', 'No'], ['true', 'Yes']]
    : question.type === 'choice'
      ? Object.entries(question.criteria)
      : question.criteria.map((label, index) => [String(index), label]);
  // Removing caller-dependent candidate order gives the extractor a stable layout.
  return candidates.sort(([, a], [, b]) => a < b ? -1 : a > b ? 1 : 0);
}

export async function loadDecisionEncoder(directory: string, backend: Backend = 'wasm') {
  const modelUrl = pathToFileURL(resolve(directory, 'model.json'));
  const vocabUrl = pathToFileURL(resolve(directory, 'processed_vocab.json'));
  if (!(await Bun.file(modelUrl).exists()) || !(await Bun.file(vocabUrl).exists())) {
    throw new Error(`Missing encoder files in ${directory}. Run python3 scripts/download-model.py for the base encoder.`);
  }
  await initBackend(backend);
  const tokenizer = await withLocalVocab(vocabUrl, loadTokenizer);
  const graph = await loadGraphModel(modelUrl.href);
  function encode(state: string, question: Question) {
    const candidates = getCandidates(question);
    const ids = [CLS_INDEX, ...tokenizer.tokenize(question.instructions).slice(0, 64), SEP_INDEX];
    const maxLabelTokens = Math.min(20, Math.floor(160 / candidates.length) - 1);
    const spans = candidates.map(([, label]) => {
      const start = ids.length;
      ids.push(...tokenizer.tokenize(label).slice(0, maxLabelTokens));
      const end = ids.length;
      ids.push(SEP_INDEX);
      // A wholly unknown label still has a separator token to pool over.
      return [start, Math.max(start + 1, end)] as const;
    });
    const stateStart = ids.length;
    ids.push(...tokenizer.tokenize(state).slice(0, SEQUENCE_LENGTH - stateStart - 1));
    const stateEnd = Math.max(stateStart + 1, ids.length);
    ids.push(SEP_INDEX);
    const used = ids.length;
    while (ids.length < SEQUENCE_LENGTH) ids.push(0);
    const mask = ids.map((_, index) => Number(index < used));
    const segments = ids.map((_, index) => Number(index >= stateStart && index < used));
    const hidden = tf.tidy(() => graph.execute({
      input_ids: tf.tensor2d(ids, [1, SEQUENCE_LENGTH], 'int32'),
      input_mask: tf.tensor2d(mask, [1, SEQUENCE_LENGTH], 'int32'),
      segment_ids: tf.tensor2d(segments, [1, SEQUENCE_LENGTH], 'int32'),
      global_step: tf.scalar(1, 'int32'),
    }, ENCODER_LAYER) as tf.Tensor);
    try {
      if (hidden.shape.join(',') !== `1,${SEQUENCE_LENGTH},${HIDDEN_SIZE}`) {
        throw new Error(`Unexpected encoder tensor shape: ${hidden.shape}`);
      }
      const values = hidden.dataSync();
      const pool = (start: number, end: number) => {
        const pooled = Array<number>(HIDDEN_SIZE).fill(0);
        for (let token = start; token < end; token++) {
          for (let h = 0; h < HIDDEN_SIZE; h++) pooled[h]! += values[token * HIDDEN_SIZE + h]!;
        }
        const norm = Math.hypot(...pooled) || 1;
        return pooled.map(value => value / norm);
      };
      const context = pool(stateStart, stateEnd);
      return candidates.map(([key], i) => {
        const features = pool(...spans[i]!);
        return { key, features: [...features, ...features.map((f, h) => f * context[h]! * Math.sqrt(HIDDEN_SIZE))] };
      });
    } finally {
      hidden.dispose();
    }
  }
  return { encode, dispose: () => graph.dispose() };
}
