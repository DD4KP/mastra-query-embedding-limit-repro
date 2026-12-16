import { defineConfig } from 'vitest/config';
export default defineConfig({ test: { include: ['repro.test.ts'], testTimeout: 60000, hookTimeout: 60000, env: {"MASTRA_MEMORY_RECALL_QUERY_LIMIT_OBSERVATIONS": "observations.jsonl"} } });
