import { createInterface } from 'node:readline';
import { loadDecisionEncoder } from '../src/decision-encoder.ts';
import { MODEL_ID, parseDecisionRequest } from '../src/decisions.ts';

// Internal bridge: the trainer and the server use the very same tokenizer and encoder.
const directory = Bun.argv[2];
if (!directory) throw new Error('Expected the local base model directory.');
const encoder = await loadDecisionEncoder(directory);
try {
  let count = 0;
  for await (const line of createInterface({ input: process.stdin, crlfDelay: Infinity })) {
    if (!line.trim()) continue;
    const row = JSON.parse(line);
    const state = typeof row.state === 'object' && row.state !== null ? JSON.stringify(row.state) : row.state;
    const request = parseDecisionRequest({ model: MODEL_ID, state, questions: { item: row } });
    const features = encoder.encode(request.state, request.questions.item!);
    let target: string | null = null;
    if (row.expected !== null) {
      const valid = row.type === 'choice' ? typeof row.expected === 'string'
        : row.type === 'score' ? Number.isInteger(row.expected) : typeof row.expected === 'boolean';
      if (!valid) throw new Error(`Invalid expected value for ${row.type} in example ${count + 1}`);
      target = String(row.expected);
      if (!features.some(({ key }) => key === target)) throw new Error(`Expected label not found in example ${count + 1}`);
    }
    console.log(JSON.stringify({ features: features.map(row => row.features), keys: features.map(row => row.key), target }));
    if (++count % 5 === 0) console.error(`Encoded ${count} examples`);
  }
} finally {
  encoder.dispose();
}
