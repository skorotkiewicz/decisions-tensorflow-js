import type { QuestionAndAnswer } from '@tensorflow-models/qna';
import { scoreFromCues } from './score-cues.ts';

type Answer = Awaited<ReturnType<QuestionAndAnswer['findAnswers']>>[number];

export const MODEL_ID = 'laya';
const MAX_STATE_LENGTH = 4_000;
const MAX_QUESTIONS = 8;
const MAX_INSTRUCTIONS_LENGTH = 250;
const MAX_CHOICES = 20;

type ChoiceQuestion = { type: 'choice'; instructions: string; criteria: Record<string, string> };
type NoulQuestion = { type: 'noul'; instructions: string };
type ScoreQuestion = { type: 'score'; instructions: string; criteria: string[] };
export type Question = ChoiceQuestion | NoulQuestion | ScoreQuestion;
export type DecisionRequest = { state: string; questions: Record<string, Question> };

export class DecisionError extends Error {
  constructor(message: string, public param: string, public status = 400, public code = 'invalid_value') {
    super(message);
  }
}

const isRecord = (value: unknown): value is Record<string, unknown> =>
  typeof value === 'object' && value !== null && !Array.isArray(value);
const tokens = (text: string) => text.normalize('NFKC').toLowerCase().match(/[\p{L}\p{M}\p{N}]+/gu) ?? [];
const normalize = (text: string) => tokens(text).join(' ').replace(/^(?:the|an|a) /, '');
const contains = (text: string, phrase: string) => !!phrase && ` ${text} `.includes(` ${phrase} `);
const round = (n: number) => Number(n.toFixed(4));

function readText(value: unknown, param: string, maxLength: number): string {
  if (typeof value !== 'string' || !value.trim() || value.length > maxLength) {
    throw new DecisionError(`Expected a non-empty string of at most ${maxLength} characters.`, param);
  }
  return value.trim();
}

function readLabel(raw: unknown, param: string, labels: Set<string>) {
  const label = readText(raw, param, 120);
  const normalized = normalize(label);
  if (!normalized || labels.has(normalized)) {
    throw new DecisionError('Criteria labels must be distinct and contain words or numbers.', param);
  }
  labels.add(normalized);
  return label;
}

export function parseDecisionRequest(value: unknown): DecisionRequest {
  if (!isRecord(value)) throw new DecisionError('Expected a JSON object.', 'body');
  if (typeof value.model !== 'string' || !value.model.trim()) {
    throw new DecisionError('A model ID is required.', 'model');
  }
  if (value.model !== MODEL_ID) {
    throw new DecisionError(`Model '${value.model}' does not exist.`, 'model', 404, 'model_not_found');
  }
  const state = readText(value.state, 'state', MAX_STATE_LENGTH);
  const questions = value.questions;
  if (!isRecord(questions) || !Object.keys(questions).length || Object.keys(questions).length > MAX_QUESTIONS) {
    throw new DecisionError(`Expected an object with 1 to ${MAX_QUESTIONS} questions.`, 'questions');
  }
  return {
    state,
    questions: Object.fromEntries(Object.entries(questions).map(([id, raw]): [string, Question] => {
      const param = `questions.${id}`;
      if (!id.trim() || id.length > 64) throw new DecisionError('Invalid question ID.', 'questions');
      if (!isRecord(raw) || (raw.type !== 'choice' && raw.type !== 'noul' && raw.type !== 'score')) {
        throw new DecisionError('Question type must be choice, noul, or score.', `${param}.type`);
      }
      const instructions = readText(raw.instructions, `${param}.instructions`, MAX_INSTRUCTIONS_LENGTH);
      if (raw.type === 'noul') return [id, { type: 'noul', instructions }];
      const criteria = raw.criteria;
      const labels = new Set<string>();
      if (raw.type === 'score') {
        if (!Array.isArray(criteria) || criteria.length < 2 || criteria.length > MAX_CHOICES) {
          throw new DecisionError(`Expected an array with 2 to ${MAX_CHOICES} ordered score labels.`, `${param}.criteria`);
        }
        return [id, { type: 'score', instructions, criteria: criteria.map(
          (label, index) => readLabel(label, `${param}.criteria.${index}`, labels),
        ) }];
      }
      if (!isRecord(criteria) || Object.keys(criteria).length < 2 || Object.keys(criteria).length > MAX_CHOICES) {
        throw new DecisionError(`Expected an object with 2 to ${MAX_CHOICES} choice labels.`, `${param}.criteria`);
      }
      const entries = Object.entries(criteria).map(([key, label]) => {
        if (!key.trim() || key.length > 64) throw new DecisionError('Invalid choice ID.', `${param}.criteria`);
        return [key, readLabel(label, `${param}.criteria.${key}`, labels)] as const;
      });
      return [id, { type: 'choice', instructions, criteria: Object.fromEntries(entries) }];
    })),
  };
}

function matchLabel<T>(span: string, labels: [T, string][]): T | undefined {
  const text = normalize(span);
  if (!text) return undefined;
  const exact = labels.find(([, label]) => text === label);
  if (exact) return exact[0];
  const matches = labels.filter(([, label]) => contains(text, label));
  return matches.length === 1 ? matches[0]?.[0] : undefined;
}

function isNegated(state: string, answer: Answer, label: string) {
  const text = normalize(answer.text);
  const start = text.indexOf(label);
  if (start > 0 && /\b(?:not|never)(?: (?:a|an|the))? $/u.test(text.slice(0, start))) return true;
  const before = state.slice(Math.max(0, answer.startIndex - 32), answer.startIndex);
  return /(?:\bnot|\bnever|n['’]t)\s+(?:(?:a|an|the)\s+)?$/iu.test(before);
}

function rankLabels(state: string, spans: Answer[], labels: [string, string][]) {
  const best = spans.reduce((score, span) => Math.max(score, span.score), -Infinity);
  const evidence = new Map<string, number>();
  const normalized = new Map(labels);
  for (const span of spans) {
    const key = matchLabel(span.text, labels);
    if (key === undefined || isNegated(state, span, normalized.get(key)!)) continue;
    const weight = Math.exp((span.score - best) / 2);
    evidence.set(key, Math.max(evidence.get(key) ?? 0, weight));
  }
  const weights = labels.map(([key]) => [key, (evidence.get(key) ?? 0) + 0.01] as const);
  const total = weights.reduce((sum, [, weight]) => sum + weight, 0);
  const ranked = weights.map(([key, weight]) => [key, weight / total] as const)
    .sort((a, b) => b[1] - a[1]);
  const [winner, probability] = ranked[0]!;
  const margin = probability - ranked[1]![1];
  const supported = (evidence.get(winner) ?? 0) >= 0.15 && margin >= 0.05;
  return {
    winner: supported ? winner : null,
    probabilities: Object.fromEntries(ranked.map(([key, p]) => [key, round(p)])),
    confidence: supported ? round(margin) : 0,
    answer_confidence: round(probability),
    action: { act_probability: supported ? 1 : 0 },
  };
}

function choiceAnswer(state: string, spans: Answer[], criteria: Record<string, string>) {
  const labels = Object.entries(criteria).map(([key, label]): [string, string] => [key, normalize(label)]);
  const { winner, ...metrics } = rankLabels(state, spans, labels);
  return { type: 'choice' as const, choice: winner, ...metrics };
}

function scoreAnswer(state: string, spans: Answer[], criteria: string[]) {
  const labels = criteria.map((label, index): [string, string] => [String(index), normalize(label)]);
  const { winner, ...metrics } = rankLabels(state, spans, labels);
  if (winner !== null) return { type: 'score' as const, score: Number(winner), ...metrics };

  const score = scoreFromCues(labels.map(([, label]) => label), normalize(state));
  if (score === undefined) return { type: 'score' as const, score: null, ...metrics };

  // Give rule-based signals a modest, fixed weight, not a model probability.
  const answerConfidence = 0.65;
  const other = (1 - answerConfidence) / (criteria.length - 1);
  return {
    type: 'score' as const,
    score,
    probabilities: Object.fromEntries(criteria.map((_, index) => [index, round(index === score ? answerConfidence : other)])),
    confidence: round(answerConfidence - other),
    answer_confidence: answerConfidence,
    action: { act_probability: 1 },
  };
}

const colors = ['red', 'orange', 'yellow', 'green', 'blue', 'purple', 'violet', 'pink',
  'black', 'white', 'brown', 'gray', 'grey', 'teal', 'cyan', 'magenta', 'silver', 'gold'];
const colorLabels = colors.map((color): [string, string] => [color === 'grey' ? 'gray' : color, color]);
const yesNoLabels: [boolean, string][] = [[true, 'yes'], [false, 'no'], [true, 'true'], [false, 'false']];

function probeNoul(instructions: string) {
  const question = instructions.replace(/[?!.]+$/u, '').trim();
  const copula = /^(is|are|was|were)\s+(.+?)\s+(?:(not)\s+)?([\p{L}\p{M}\p{N}-]+)$/iu.exec(question);
  if (!copula) return { query: instructions, expected: undefined, isColor: false, negate: false };
  const [, verb, subject, negation, predicate] = copula;
  const word = normalize(predicate!);
  const isColor = colors.includes(word);
  return {
    query: `What${isColor ? ' color' : ''} ${verb!.toLowerCase()} ${subject}?`,
    expected: word === 'grey' ? 'gray' : word,
    isColor,
    negate: !!negation,
  };
}

function noulAnswer(state: string, spans: Answer[], probe: ReturnType<typeof probeNoul>) {
  let probability = 0.5;
  for (const span of spans) {
    let supports: boolean | undefined;
    // Without a rewrite, only an explicit yes/no span counts as evidence.
    if (probe.expected === undefined) {
      const text = normalize(span.text);
      supports = yesNoLabels.find(([, label]) => label === text)?.[0];
    } else if (probe.isColor) {
      const color = matchLabel(span.text, colorLabels);
      if (color === undefined) continue;
      const label = color === 'gray' && contains(normalize(span.text), 'grey') ? 'grey' : color;
      const denied = isNegated(state, span, label);
      if (color !== probe.expected && denied) continue;
      supports = color === probe.expected && !denied;
    } else if (contains(normalize(span.text), probe.expected)) {
      supports = !isNegated(state, span, probe.expected);
    }
    if (supports === undefined) continue;
    if (probe.negate) supports = !supports;
    // Span scores are uncalibrated. Keep the evidence away from absolute certainty.
    const strength = 0.5 + 0.45 * (1 - Math.exp(-Math.max(0, span.score - 4.4) / 10));
    probability = supports ? strength : 1 - strength;
    break;
  }
  const confidence = round(Math.max(probability, 1 - probability));
  return {
    type: 'noul' as const,
    noul: round(probability),
    confidence,
    answer_confidence: confidence,
    action: { act_probability: confidence === 0.5 ? 0 : 1 },
  };
}

export async function makeDecisions(qna: QuestionAndAnswer, request: DecisionRequest) {
  const answers = [];
  const cache = new Map<string, Answer[]>();
  for (const [id, question] of Object.entries(request.questions)) {
    const probe = question.type === 'noul' ? probeNoul(question.instructions) : undefined;
    const query = probe?.query ?? question.instructions;
    let spans = cache.get(query);
    if (!spans) {
      try {
        spans = (await qna.findAnswers(query, request.state))
          .filter(span => span.text.trim() && Number.isFinite(span.score))
          .sort((a, b) => b.score - a.score);
      } catch (error) {
        if (error instanceof Error && error.message.includes('length of question token exceeds')) {
          throw new DecisionError('The question exceeds the QnA token limit.', `questions.${id}.instructions`);
        }
        throw error;
      }
      cache.set(query, spans);
    }
    answers.push([id, question.type === 'choice'
      ? choiceAnswer(request.state, spans, question.criteria)
      : question.type === 'score'
        ? scoreAnswer(request.state, spans, question.criteria)
        : noulAnswer(request.state, spans, probe!)] as const);
  }
  return decisionResult(request, Object.fromEntries(answers));
}

export type DecisionAnswer = ReturnType<typeof choiceAnswer | typeof scoreAnswer | typeof noulAnswer>;

export function decisionResult(request: DecisionRequest, answers: Record<string, DecisionAnswer>) {
  const estimate = JSON.stringify({ state: request.state, questions: request.questions })
    .match(/[\p{L}\p{M}\p{N}]+|[^\s]/gu)?.length ?? 0;
  return {
    model: MODEL_ID,
    answers,
    usage: { input_tokens: estimate, output_tokens: 0 },
  };
}
