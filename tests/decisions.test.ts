import { expect, test } from 'bun:test';
import type { QuestionAndAnswer } from '@tensorflow-models/qna';
import type { makeDecisions } from '../src/decisions.ts';
import { createDecisionHandler } from '../src/server.ts';

async function sampleResponse(response: Response) {
  const result = await response.json() as Awaited<ReturnType<typeof makeDecisions>>;
  const { color, box } = result.answers;
  if (color?.type !== 'choice' || box?.type !== 'noul') throw new Error('Unexpected answer shape');
  return { ...result, answers: { color, box } };
}

const sample = {
  model: 'laya',
  state: 'The red ball is inside the blue box.',
  questions: {
    color: { type: 'choice', instructions: 'What color is the ball?', criteria: { r: 'Red', b: 'Blue', g: 'Green' } },
    box: { type: 'noul', instructions: 'Is the box blue?' },
  },
};

const send = (body: unknown) => new Request('http://localhost/v1/decisions', {
  method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
});
const span = (text: string, state: string, score = 20) => {
  const startIndex = state.indexOf(text);
  return { text, score, startIndex, endIndex: startIndex + text.length };
};

const noAnswers: QuestionAndAnswer = { findAnswers: async () => [] };

test('matches the decision response shape and rewrites a color yes/no question', async () => {
  const queries: string[] = [];
  const handler = createDecisionHandler({
    async findAnswers(query, state) {
      queries.push(query);
      return query === 'What color is the ball?'
        ? [span('red', state), span('red ball is inside the blue', state, 12)]
        : [span('blue', state)];
    },
  });
  const response = await handler(send(sample));
  expect(response.status).toBe(200);
  const result = await sampleResponse(response);
  expect(queries).toEqual(['What color is the ball?', 'What color is the box?']);
  expect(result.model).toBe('laya');
  expect(result.answers.color).toMatchObject({ type: 'choice', choice: 'r', action: { act_probability: 1 } });
  expect(Object.keys(result.answers.color.probabilities).sort()).toEqual(['b', 'g', 'r']);
  expect(result.answers.color.probabilities.r ?? 0).toBeGreaterThan(0.9);
  expect(result.answers.box).toMatchObject({ type: 'noul', action: { act_probability: 1 } });
  expect(result.answers.box.noul).toBeGreaterThan(0.5);
  expect(result.usage.input_tokens).toBeGreaterThan(0);
  expect(result.usage.output_tokens).toBe(0);
});

test('uses no action and a neutral score when the model finds no evidence', async () => {
  const result = await sampleResponse(await createDecisionHandler(noAnswers)(send(sample)));
  expect(result.answers.color).toMatchObject({ choice: null, confidence: 0, action: { act_probability: 0 } });
  expect(result.answers.box).toMatchObject({ noul: 0.5, action: { act_probability: 0 } });
});

test('treats a different extracted color or an explicit denial as negative evidence', async () => {
  const handler = createDecisionHandler({
    findAnswers: async (_, state) => [span(state.includes('blue') ? 'blue' : 'red', state)],
  });
  for (const state of ['The box is red.', 'The box is not blue.']) {
    const result = await sampleResponse(await handler(send({ ...sample, state })));
    expect(result.answers.box.noul).toBeLessThan(0.5);
  }
});

test('returns OpenAI-style errors and advertises the local model', async () => {
  const handler = createDecisionHandler(noAnswers);
  const list = await handler(new Request('http://localhost/v1/models'));
  expect(await list.json()).toMatchObject({ object: 'list', data: [{ id: 'laya', object: 'model' }] });
  const wrongModel = await handler(send({ ...sample, model: 'other' }));
  expect(wrongModel.status).toBe(404);
  expect(await wrongModel.json()).toMatchObject({ error: { code: 'model_not_found', param: 'model' } });
  const badQuestion = await handler(send({ ...sample, questions: { invalid: { type: 'choice', instructions: 'Color?' } } }));
  expect(badQuestion.status).toBe(400);
  expect(await badQuestion.json()).toMatchObject({ error: { type: 'invalid_request_error', param: 'questions.invalid.criteria' } });
  const malformed = await handler(new Request('http://localhost/v1/decisions', { method: 'POST', body: 'not JSON' }));
  expect(malformed.status).toBe(400);
  expect(await malformed.json()).toMatchObject({ error: { code: 'invalid_json' } });
});

test('returns a retryable error while one inference is already running', async () => {
  const entered = Promise.withResolvers<void>();
  const release = Promise.withResolvers<void>();
  const handler = createDecisionHandler({
    async findAnswers() {
      entered.resolve();
      await release.promise;
      return [];
    },
  });
  const first = handler(send(sample));
  await entered.promise;
  const second = await handler(send(sample));
  expect(second.status).toBe(429);
  expect(second.headers.get('Retry-After')).toBe('1');
  release.resolve();
  expect((await first).status).toBe(200);
});

const scoreRequest = (state: string, criteria: unknown) => send({
  model: 'laya', state,
  questions: { rating: { type: 'score', instructions: 'What rating fits?', criteria } },
});

test('score returns the zero-based index of an extracted rubric label', async () => {
  const handler = createDecisionHandler({ findAnswers: async (_, state) => [span('low', state)] });
  const response = await handler(scoreRequest('The level is low.', ['Low', 'Medium', 'High']));
  expect(response.status).toBe(200);
  expect(await response.json()).toMatchObject({ answers: { rating: {
    type: 'score', score: 0, probabilities: { '0': 0.9806, '1': 0.0097, '2': 0.0097 },
    action: { act_probability: 1 },
  } } });
});

test('score can map clear English cues to a known rubric, but abstains on mixed or unsupported evidence', async () => {
  const handler = createDecisionHandler(noAnswers);
  const sentiment = ['Negative', 'Neutral', 'Positive'];
  for (const [state, criteria, score] of [
    ['A wonderful movie.', sentiment, 2],
    ['An awful movie.', sentiment, 0],
    ['The ending was awful but the cast was wonderful.', sentiment, null],
    ['The food was not good.', sentiment, null],
    ['The food was very good.', ['Very bad', 'Bad', 'Average', 'Good', 'Very good'], 4],
    ['The report is due tomorrow.', ['No deadline', 'Distant deadline', 'Imminent deadline'], 2],
    ['An excellent movie.', ['Wood', 'Metal'], null],
  ] as const) {
    const response = await handler(scoreRequest(state, criteria));
    expect(response.status).toBe(200);
    expect(await response.json()).toMatchObject({ answers: { rating: {
      type: 'score', score, action: { act_probability: score === null ? 0 : 1 },
    } } });
  }
});

test('score validates the criteria array and rejects duplicate labels', async () => {
  const handler = createDecisionHandler(noAnswers);
  for (const [criteria, param] of [
    [{ low: 'Low', high: 'High' }, 'questions.rating.criteria'],
    [['Low'], 'questions.rating.criteria'],
    [['Low', 'low'], 'questions.rating.criteria.1'],
    [['Low', 1], 'questions.rating.criteria.1'],
  ] as const) {
    const response = await handler(scoreRequest('The level is low.', criteria));
    expect(response.status).toBe(400);
    expect(await response.json()).toMatchObject({ error: { param } });
  }
});
