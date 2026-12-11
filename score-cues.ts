// Narrow fallbacks for English rubrics whose labels are not extractive answers.
// A rubric must match one scale in full; arbitrary criteria still use QnA spans.
const scales = [
  [
    { level: -2, labels: 'very bad|very negative|terrible|awful', cues: /awful|terrible|horrible|hated|worst|one star/u },
    { level: -1, labels: 'bad|negative|poor', cues: /bad|disappoint(?:ing|ed)|unpleasant|disliked|two stars/u },
    { level: 0, labels: 'neutral|average|mixed|okay', cues: /average|okay|three stars|nothing special/u },
    { level: 1, labels: 'good|positive', cues: /good|enjoyed|pleasant|liked|four stars/u },
    { level: 2, labels: 'excellent|very good|very positive|wonderful', cues: /excellent|wonderful|fantastic|loved|five stars|outstanding/u },
  ],
  [
    { level: 0, labels: 'calm|not angry|not frustrated', cues: /calm|not upset|not angry|not frustrated/u },
    { level: 1, labels: 'frustrated|annoyed|mildly annoyed|mildly frustrated|upset', cues: /frustrat(?:ed|ing)|annoy(?:ed|ing)|upset|losing patience/u },
    { level: 2, labels: 'very angry|extremely angry|furious|very frustrated', cues: /furious|outraged|livid|(?:very|extremely) (?:angry|frustrated)/u },
  ],
  [
    { level: 0, labels: 'no deadline|not time sensitive', cues: /no(?: firm)? deadline|no rush|whenever you can/u },
    { level: 1, labels: 'distant deadline|later deadline|low urgency', cues: /(?:due|deadline(?: is)?) (?:next (?:week|month|year)|in (?:several|a few) (?:weeks|months))/u },
    { level: 2, labels: 'imminent deadline|urgent|high urgency|time sensitive', cues: /(?:due|deadline(?: is)?) (?:today|tonight|tomorrow)|by (?:today|tonight|tomorrow)|as soon as possible|right away|asap/u },
  ],
];

export function scoreFromCues(labels: string[], state: string): number | undefined {
  for (const scale of scales) {
    const levels = labels.map(label => scale.find(band => band.labels.split('|').includes(label))?.level);
    if (levels.some(level => level === undefined) || new Set(levels).size !== labels.length) continue;

    const hits = scale.filter(({ cues }) => {
      const pattern = new RegExp(`\\b(?:${cues.source})\\b`, 'gu');
      return [...state.matchAll(pattern)].some(match => {
        const prefix = state.slice(Math.max(0, match.index - 24), match.index);
        return !/\b(?:not|never)(?: (?:very|really|particularly|a|the))? $/u.test(prefix) &&
          !(match[0] === 'good' && /\bvery $/u.test(prefix));
      });
    }).map(({ level }) => level);
    if (!hits.length || (hits.some(level => level < 0) && hits.some(level => level > 0))) return;

    const strongest = hits.reduce((a, b) => Math.abs(a) > Math.abs(b) ? a : b);
    const distances = levels.map(level => Math.abs(level! - strongest));
    const nearest = Math.min(...distances);
    const candidates = distances.flatMap((distance, index) => distance === nearest ? [index] : []);
    return candidates.length === 1 ? candidates[0] : undefined;
  }
}
