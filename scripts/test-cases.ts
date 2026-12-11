const DEFAULT_URL = 'http://127.0.0.1:8001/v1/decisions';
const file = Bun.argv[2] ?? new URL('../data/cases.jsonl', import.meta.url);
const endpoint = Bun.argv[3] ?? DEFAULT_URL;
const model = Bun.env.DECISION_MODEL ?? 'laya';

const isRecord = (value: unknown): value is Record<string, unknown> =>
  typeof value === 'object' && value !== null && !Array.isArray(value);

function parseCase(line: string) {
  const row: unknown = JSON.parse(line);
  if (!isRecord(row)) throw new Error('Expected a JSON object');
  const { state, type, instructions, criteria, expected } = row;
  if ((typeof state !== 'string' && !isRecord(state) && !Array.isArray(state)) ||
      typeof instructions !== 'string' || !instructions.trim()) {
    throw new Error('Expected state and non-empty instructions');
  }
  if (!((type === 'choice' && (typeof expected === 'string' || expected === null)) ||
        (type === 'noul' && (typeof expected === 'boolean' || expected === null)) ||
        (type === 'score' && (Number.isInteger(expected) || expected === null)))) {
    throw new Error('Expected choice/string, noul/boolean, or score/integer (null means abstain)');
  }
  return { state: typeof state === 'string' ? state : JSON.stringify(state), type, instructions, criteria, expected } as const;
}

async function runCase(row: ReturnType<typeof parseCase>) {
  const response = await fetch(endpoint, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      model,
      state: row.state,
      questions: { case: { type: row.type, instructions: row.instructions, criteria: row.criteria } },
    }),
    signal: AbortSignal.timeout(120_000),
  });
  const text = await response.text();
  let body: unknown;
  try { body = JSON.parse(text); } catch { /* Include the response text in an HTTP error. */ }
  if (!response.ok) {
    const error = isRecord(body) && isRecord(body.error) ? body.error : undefined;
    if (row.type === 'score' && response.status === 400 && error?.param === 'questions.case.type') {
      return { result: 'skip', detail: 'score is not supported by this endpoint', abstained: false } as const;
    }
    const message = typeof error?.message === 'string' ? error.message : text.trim().slice(0, 180);
    throw new Error(`HTTP ${response.status}${message ? `: ${message}` : ''}`);
  }
  const answer = isRecord(body) && isRecord(body.answers) ? body.answers.case : undefined;
  if (!isRecord(answer) || answer.type !== row.type) throw new Error(`Missing ${row.type} answer`);

  const actual = answer[row.type];
  let value: string | number | boolean | null;
  let detail: string;
  if (row.type === 'noul' && typeof actual === 'number' && actual >= 0 && actual <= 1) {
    value = actual === 0.5 ? null : actual > 0.5;
    detail = value === null ? `abstained (noul=${actual})` : `${value} (noul=${actual})`;
  } else if (row.type === 'choice' && (typeof actual === 'string' || actual === null)) {
    value = actual;
    detail = actual === null ? 'abstained' : JSON.stringify(actual);
  } else if (row.type === 'score' && (actual === null || (typeof actual === 'number' && Number.isInteger(actual)))) {
    value = actual;
    detail = actual === null ? 'abstained' : String(actual);
  } else {
    throw new Error(`Invalid ${row.type} answer value`);
  }
  return { result: value === row.expected ? 'pass' : 'fail', detail, abstained: value === null } as const;
}

async function main() {
  if (Bun.argv.includes('--help') || Bun.argv.includes('-h')) {
    console.log(`Usage: bun run test:cases [path/to/cases.jsonl] [endpoint]\nDefault endpoint: ${DEFAULT_URL}`);
    return 0;
  }
  const lines = (await Bun.file(file).text()).split(/\r?\n/);
  let passed = 0;
  let failed = 0;
  let skipped = 0;
  let errors = 0;
  const breakdown = {
    choice: { passed: 0, wrong: 0, unexpectedAbstentions: 0 },
    noul: { passed: 0, wrong: 0, unexpectedAbstentions: 0 },
    score: { passed: 0, wrong: 0, unexpectedAbstentions: 0 },
  };
  console.log(`Testing ${model} at ${endpoint}`);
  for (const [index, line] of lines.entries()) {
    if (!line.trim()) continue;
    const label = `line ${index + 1}`;
    try {
      const row = parseCase(line);
      const { result, detail, abstained } = await runCase(row);
      const stats = breakdown[row.type];
      if (result === 'pass') {
        passed++;
        stats.passed++;
      } else if (result === 'fail') {
        failed++;
        if (abstained) stats.unexpectedAbstentions++;
        else stats.wrong++;
      } else {
        skipped++;
      }
      const comparison = result === 'skip' ? detail : `expected ${JSON.stringify(row.expected)}, got ${detail}`;
      console.log(`${result.toUpperCase()} ${label}: ${row.instructions} — ${comparison}`);
    } catch (error) {
      errors++;
      console.error(`ERROR ${label}: ${error instanceof Error ? error.message : String(error)}`);
    }
  }
  console.log(`\n${passed} passed, ${failed} failed, ${skipped} skipped, ${errors} errors`);
  for (const [type, { passed, wrong, unexpectedAbstentions }] of Object.entries(breakdown)) {
    if (passed + wrong + unexpectedAbstentions) {
      console.log(`  ${type}: ${passed} passed, ${wrong} wrong answers, ${unexpectedAbstentions} unexpected abstentions`);
    }
  }
  return failed || errors || !(passed + skipped) ? 1 : 0;
}

try {
  process.exitCode = await main();
} catch (error) {
  console.error(error instanceof Error ? error.message : String(error));
  process.exitCode = 1;
}
