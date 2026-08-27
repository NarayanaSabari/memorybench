export interface Config {
  supermemoryApiKey: string
  supermemoryBaseUrl: string
  mem0ApiKey: string
  zepApiKey: string
  openaiApiKey: string
  anthropicApiKey: string
  googleApiKey: string
  koraBaseUrl: string
  koraApiKey: string
  koraIngestMode: string
}

export const config: Config = {
  supermemoryApiKey: process.env.SUPERMEMORY_API_KEY || "",
  supermemoryBaseUrl: process.env.SUPERMEMORY_BASE_URL || "https://api.supermemory.ai",
  mem0ApiKey: process.env.MEM0_API_KEY || "",
  zepApiKey: process.env.ZEP_API_KEY || "",
  openaiApiKey: process.env.OPENAI_API_KEY || "",
  anthropicApiKey: process.env.ANTHROPIC_API_KEY || "",
  googleApiKey: process.env.GOOGLE_API_KEY || "",
  koraBaseUrl: process.env.KORA_BASE_URL || "http://localhost:8080",
  koraApiKey: process.env.KORA_API_KEY || "",
  // "extract" (default) mirrors how mem0 ingests: post the transcript and let
  // the server decide what to keep. "turns" stores every message verbatim,
  // which separates retrieval quality from extraction quality.
  koraIngestMode: process.env.KORA_INGEST_MODE || "extract",
}

export function getProviderConfig(provider: string): {
  apiKey: string
  baseUrl?: string
  [key: string]: unknown
} {
  switch (provider) {
    case "supermemory":
      return { apiKey: config.supermemoryApiKey, baseUrl: config.supermemoryBaseUrl }
    case "mem0":
      return { apiKey: config.mem0ApiKey }
    case "zep":
      return { apiKey: config.zepApiKey }
    case "filesystem":
      return { apiKey: config.openaiApiKey } // Filesystem uses OpenAI for memory extraction
    case "rag":
      return { apiKey: config.openaiApiKey } // RAG provider uses OpenAI for embeddings
    case "kora":
      // Kora is self-hosted, so the endpoint matters more than the key: an
      // engine started without KORA_API_KEYS accepts unauthenticated calls.
      return {
        apiKey: config.koraApiKey,
        baseUrl: config.koraBaseUrl,
        ingestMode: config.koraIngestMode,
      }
    default:
      throw new Error(`Unknown provider: ${provider}`)
  }
}

export function getJudgeConfig(judge: string): { apiKey: string; model?: string } {
  switch (judge) {
    case "openai":
      return { apiKey: config.openaiApiKey }
    case "anthropic":
      return { apiKey: config.anthropicApiKey }
    case "google":
      return { apiKey: config.googleApiKey }
    default:
      throw new Error(`Unknown judge: ${judge}`)
  }
}
