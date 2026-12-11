import '@tensorflow/tfjs-backend-cpu';
import qna from '@tensorflow-models/qna';

const passage = "Google LLC is an American multinational technology company that specializes in Internet-related services and products, which include online advertising technologies, search engine, cloud computing, software, and hardware. It is considered one of the Big Four technology companies, alongside Amazon, Apple, and Facebook. Google was founded in September 1998 by Larry Page and Sergey Brin while they were Ph.D. students at Stanford University in California. Together they own about 14 percent of its shares and control 56 percent of the stockholder voting power through supervoting stock. They incorporated Google as a California privately held company on September 4, 1998, in California. Google was then reincorporated in Delaware on October 22, 2002. An initial public offering (IPO) took place on August 19, 2004, and Google moved to its headquarters in Mountain View, California, nicknamed the Googleplex. In August 2015, Google announced plans to reorganize its various interests as a conglomerate called Alphabet Inc. Google is Alphabet's leading subsidiary and will continue to be the umbrella company for Alphabet's Internet interests. Sundar Pichai was appointed CEO of Google, replacing Larry Page who became the CEO of Alphabet."
const question = "Who is the CEO of Google?"

async function loadLocalModel() {
  const modelUrl = new URL('./model/model.json', import.meta.url);
  const vocabUrl = new URL('./model/processed_vocab.json', import.meta.url);
  if (!(await Bun.file(modelUrl).exists()) || !(await Bun.file(vocabUrl).exists())) {
    throw new Error('Local QnA files are missing. Run python3 download-model.py first.');
  }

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
    return await qna.load({ modelUrl: modelUrl.href });
  } finally {
    globalThis.fetch = originalFetch;
  }
}

console.log('Loading local QnA model (CPU warm-up can take a while)…');
const model = await loadLocalModel();
console.log('model loaded');

const answers = await model.findAnswers(question, passage);
console.log(answers);
