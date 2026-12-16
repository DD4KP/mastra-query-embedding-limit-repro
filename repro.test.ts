import { getEncoding } from 'js-tiktoken';
import { appendFileSync } from 'node:fs';
import { mkdtemp, rm } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { InMemoryStore } from '@mastra/core/storage';
import { LanceVectorStore } from '@mastra/lance';
import { expect, it } from 'vitest';
import { Memory } from '@mastra/memory';

it('keeps semantic recall query embeddings within the embedder declared input limit', async () => {
  const directory = await mkdtemp(join(tmpdir(), 'mastra-memory-query-embedder-limit-audit-'));
  let vector: LanceVectorStore | undefined;
  const maxChars = 1536;
  const embeddingBatches: number[][] = [];
  const tokenBatches: number[][] = [];
  const encoding = getEncoding('cl100k_base');

  try {
    vector = await LanceVectorStore.create(join(directory, 'vectors'), { id: 'query-embedder-limit-vector' });
    const embedder = {
      specificationVersion: 'v1' as const,
      provider: 'audit-test',
      modelId: 'query-embedder-limit-embedder',
      maxInputTokens: 512,
      maxEmbeddingsPerCall: 32,
      supportsParallelCalls: true,
      async doEmbed({ values }: { values: string[] }) {
        embeddingBatches.push(values.map(value => value.length));
        tokenBatches.push(values.map(value => encoding.encode(value).length));
        const tooLong = values.find(value => encoding.encode(value).length > 512);
        if (tooLong) {
          throw new Error(`input tokens ${encoding.encode(tooLong).length} exceeds declared maxInputTokens 512`);
        }
        return { embeddings: values.map(() => [0, 1, 0]), usage: { tokens: values.length } };
      },
    };
    const memory = new Memory({
      storage: new InMemoryStore(),
      vector,
      embedder: embedder as any,
      options: {
        semanticRecall: { scope: 'thread', topK: 2, messageRange: 0 },
        lastMessages: 0,
        generateTitle: false,
      },
    });
    const threadId = 'query-embedder-limit-thread';
    const resourceId = 'query-embedder-limit-resource';
    const storedText = 'stored fact '.repeat(600);
    const searchText = 'search term '.repeat(400);
    await memory.createThread({ threadId, resourceId });
    await memory.saveMessages({
      messages: [
        {
          id: 'query-embedder-limit-message',
          threadId,
          resourceId,
          role: 'user',
          type: 'text',
          createdAt: new Date('2026-01-01T00:00:00.000Z'),
          content: { format: 2, parts: [{ type: 'text', text: storedText }] },
        },
      ],
    });
    const storedChunks = await vector.query({
      indexName: 'memory_messages_3',
      queryVector: [0, 1, 0],
      topK: 20,
      filter: { thread_id: { $eq: threadId } },
    });
    const batchesBeforeShortQuery = embeddingBatches.length;
    const shortRecall = await memory.recall({ threadId, resourceId, vectorSearchString: 'short query' });
    const batchesAfterShortQuery = embeddingBatches.length;
    const queryError = await memory
      .recall({ threadId, resourceId, vectorSearchString: searchText })
      .then(() => null, error => (error instanceof Error ? error.message : String(error)));
    const observed = {
      declaredMaxInputTokens: 512,
      tokenizer: 'cl100k_base',
      tokenBatches,
      resolvedMessageChunkCeilingChars: maxChars,
      storedEmbeddingInputLengths: embeddingBatches.slice(0, batchesBeforeShortQuery),
      storedVectorRows: storedChunks.length,
      shortQueryEmbeddingInputLengths: embeddingBatches.slice(batchesBeforeShortQuery, batchesAfterShortQuery),
      shortQueryRecallCount: shortRecall.messages.length,
      queryEmbeddingInputLengths: embeddingBatches.slice(batchesAfterShortQuery),
      queryError,
    };
    const observationPath = process.env.MASTRA_MEMORY_RECALL_QUERY_LIMIT_OBSERVATIONS;
    if (observationPath) appendFileSync(observationPath, `${JSON.stringify(observed)}\n`);

    console.log(JSON.stringify(observed));

    expect(observed.storedEmbeddingInputLengths.flat().every(length => length <= maxChars)).toBe(true);
    expect(observed.shortQueryEmbeddingInputLengths.flat().every(length => length <= maxChars)).toBe(true);
    expect(observed.shortQueryRecallCount).toBe(1);
    expect(observed.tokenBatches.flat().every(tokens => tokens <= 512)).toBe(true);
    expect(observed.queryError).toBeNull();
  } finally {
    vector?.close();
    await rm(directory, { recursive: true, force: true });
  }
});
