import { resolve } from 'node:path';
import { FEATURE_SIZE, loadDecisionEncoder } from './decision-encoder.ts';
import { decisionResult, type DecisionAnswer, type DecisionRequest, type Question } from './decisions.ts';
import type { Backend } from './local-qna.ts';

const round = (n: number) => Number(n.toFixed(4));

type Head = { format: 'mobilebert-decision-head-v1'; weights: number[]; min_margin: number };

function isHead(value: unknown): value is Head {
  if (typeof value !== 'object' || value === null) return false;
  const head = value as Partial<Head>;
  return head.format === 'mobilebert-decision-head-v1' &&
    Array.isArray(head.weights) && head.weights.length === FEATURE_SIZE && head.weights.every(Number.isFinite) &&
    typeof head.min_margin === 'number' && head.min_margin > 0 && head.min_margin < 1;
}

export function answerFromLogits(question: Question, logits: [string, number][], minimumMargin: number): DecisionAnswer {
  if (logits.length < 2 || !logits.every(([, logit]) => Number.isFinite(logit))) {
    throw new Error('Invalid candidate logits from the decision head.');
  }
  const max = Math.max(...logits.map(([, logit]) => logit));
  const weights = logits.map(([key, logit]) => [key, Math.exp(logit - max)] as const);
  const total = weights.reduce((sum, [, weight]) => sum + weight, 0);
  const ranked = weights.map(([key, weight]) => [key, weight / total] as const).sort((a, b) => b[1] - a[1]);
  const [winner, probability] = ranked[0]!;
  const margin = probability - ranked[1]![1];
  const selected = margin >= minimumMargin;
  const action = { act_probability: selected ? 1 : 0 };
  if (question.type === 'noul') {
    const yes = ranked.find(([key]) => key === 'true')?.[1];
    if (yes === undefined) throw new Error('No yes candidate for a noul decision.');
    const confidence = selected ? round(probability) : 0.5;
    return { type: 'noul', noul: selected ? round(yes) : 0.5, confidence, answer_confidence: confidence, action };
  }
  const metrics = {
    probabilities: Object.fromEntries(ranked.map(([key, p]) => [key, round(p)])),
    confidence: selected ? round(margin) : 0,
    answer_confidence: round(probability),
    action,
  };
  return question.type === 'choice'
    ? { type: 'choice', choice: selected ? winner : null, ...metrics }
    : { type: 'score', score: selected ? Number(winner) : null, ...metrics };
}

export async function loadFinetunedDecisionModel(directory: string, backend: Backend) {
  const headFile = Bun.file(resolve(directory, 'decision-head.json'));
  if (!(await headFile.exists())) throw new Error(`Missing ${headFile.name}. Run scripts/train-decisions.py first.`);
  const head = await headFile.json();
  if (!isHead(head)) throw new Error(`Invalid trained decision head: ${headFile.name}`);
  const encoder = await loadDecisionEncoder(directory, backend);
  return (request: DecisionRequest) => {
    const answers: Record<string, DecisionAnswer> = Object.fromEntries(Object.entries(request.questions).map(([id, question]) => {
      const logits = encoder.encode(request.state, question).map(({ key, features }): [string, number] => [
        key, features.reduce((sum, f, i) => sum + f * head.weights[i]!, 0),
      ]);
      return [id, answerFromLogits(question, logits, head.min_margin)];
    }));
    return decisionResult(request, answers);
  };
}
