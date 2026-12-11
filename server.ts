import type { QuestionAndAnswer } from '@tensorflow-models/qna';
import { DecisionError, MODEL_ID, makeDecisions, parseDecisionRequest, type DecisionRequest, type decisionResult } from './decisions.ts';
import { loadFinetunedDecisionModel } from './finetuned-decisions.ts';
import { loadLocalModel } from './local-qna.ts';

const modelInfo = { id: MODEL_ID, object: 'model', created: 0, owned_by: 'local' };

function apiError(message: string, status: number, code: string, param: string | null = null) {
  const type = status === 429 ? 'rate_limit_error' : status >= 500 ? 'server_error' : 'invalid_request_error';
  return Response.json({ error: { message, type, param, code } }, {
    status,
    headers: status === 429 ? { 'Retry-After': '1' } : undefined,
  });
}

type DecisionEngine = (request: DecisionRequest) => ReturnType<typeof decisionResult> | Promise<ReturnType<typeof decisionResult>>;

export function createDecisionHandler(model: QuestionAndAnswer | DecisionEngine) {
  const decide: DecisionEngine = typeof model === 'function' ? model : input => makeDecisions(model, input);
  let busy = false;
  return async (request: Request): Promise<Response> => {
    const { pathname } = new URL(request.url);
    if (request.method === 'GET' && pathname === '/v1/models') {
      return Response.json({ object: 'list', data: [modelInfo] });
    }
    if (request.method === 'GET' && pathname.startsWith('/v1/models/')) {
      return pathname === `/v1/models/${MODEL_ID}`
        ? Response.json(modelInfo)
        : apiError('The requested model does not exist.', 404, 'model_not_found');
    }
    if (pathname !== '/v1/decisions') return apiError('Unknown endpoint.', 404, 'not_found');
    if (request.method !== 'POST') {
      const response = apiError('Use POST for /v1/decisions.', 405, 'method_not_allowed');
      response.headers.set('Allow', 'POST');
      return response;
    }
    let body: unknown;
    try {
      body = await request.json();
    } catch {
      return apiError('The request body must be valid JSON.', 400, 'invalid_json', 'body');
    }
    try {
      const input = parseDecisionRequest(body);
      if (busy) return apiError('The local model is busy. Retry shortly.', 429, 'model_busy');
      busy = true;
      try {
        return Response.json(await decide(input));
      } finally {
        busy = false;
      }
    } catch (error) {
      if (error instanceof DecisionError) return apiError(error.message, error.status, error.code, error.param);
      console.error('Decision inference failed:', error);
      return apiError('The local model failed to process the request.', 500, 'inference_failed');
    }
  };
}

if (import.meta.main) {
  const hostname = Bun.env.HOST ?? '127.0.0.1';
  const port = Number(Bun.env.PORT ?? '8001');
  const backend = Bun.env.TFJS_BACKEND ?? 'wasm';
  if (!Number.isInteger(port) || port < 1 || port > 65535) throw new Error('PORT must be between 1 and 65535.');
  if (backend !== 'wasm' && backend !== 'cpu') throw new Error('TFJS_BACKEND must be wasm or cpu.');
  const directory = Bun.env.DECISION_MODEL_DIR;
  console.log(directory ? `Loading trained decision model from ${directory} (${backend})…` : `Loading local QnA model (${backend})…`);
  const model = directory ? await loadFinetunedDecisionModel(directory, backend) : await loadLocalModel(backend);
  const server = Bun.serve({
    hostname,
    port,
    idleTimeout: 0, // A CPU inference can outlast Bun's default idle timeout.
    maxRequestBodySize: 64 * 1024,
    fetch: createDecisionHandler(model),
  });
  console.log(`Decision API listening at ${server.url}`);
}
