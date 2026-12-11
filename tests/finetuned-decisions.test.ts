import { expect, test } from 'bun:test';
import { getCandidates } from '../src/decision-encoder.ts';
import { decisionResult } from '../src/decisions.ts';
import { answerFromLogits } from '../src/finetuned-decisions.ts';
import { createDecisionHandler } from '../src/server.ts';

const choice = { type: 'choice', instructions: 'Pick a label', criteria: { a: 'Low', z: 'High' } } as const;
const score = { type: 'score', instructions: 'Give a rating', criteria: ['Low', 'High'] } as const;
const noul = { type: 'noul', instructions: 'Is it high?' } as const;

test('ranking preserves original choice keys and zero-based score indices', () => {
  expect(getCandidates(choice)).toEqual([['z', 'High'], ['a', 'Low']]);
  expect(answerFromLogits(choice, [['z', 1], ['a', -1]], 0.12)).toMatchObject({ choice: 'z' });
  expect(answerFromLogits({ ...score, criteria: [...score.criteria] }, [['1', -1], ['0', 1]], 0.12))
    .toMatchObject({ score: 0 });
});

test('trained noul returns yes probability or a neutral abstention', () => {
  expect(answerFromLogits(noul, [['true', -1], ['false', 1]], 0.12)).toMatchObject({
    noul: 0.1192, confidence: 0.8808, action: { act_probability: 1 },
  });
  expect(answerFromLogits(noul, [['true', 1.01], ['false', 1]], 0.12)).toMatchObject({
    noul: 0.5, confidence: 0.5, action: { act_probability: 0 },
  });
});

test('a trained decision engine uses the existing HTTP response contract', async () => {
  const handler = createDecisionHandler(input => decisionResult(input, {
    rate: answerFromLogits(noul, [['true', 1], ['false', -1]], 0.12),
  }));
  const response = await handler(new Request('http://localhost/v1/decisions', {
    method: 'POST', body: JSON.stringify({ model: 'laya', state: 'The level is high.', questions: { rate: noul } }),
  }));
  expect(response.status).toBe(200);
  expect(await response.json()).toMatchObject({ model: 'laya', answers: { rate: { type: 'noul', noul: 0.8808 } } });
});
