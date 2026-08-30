import { createOpenAI } from "@ai-sdk/openai"

/**
 * The OpenAI-compatible client, pointed at OpenRouter when it is configured.
 *
 * OpenRouter speaks the OpenAI wire protocol, so a base URL and a key are the
 * whole difference. This exists as one helper rather than two call sites
 * because the answering model and the judge must agree: a run answered by one
 * vendor and graded by another, because only one of the two was redirected,
 * would produce a number nothing explains.
 *
 * Falls back to OpenAI proper when OPENROUTER_API_KEY is unset, so existing
 * configurations are unaffected.
 */
export function openAICompatibleClient(apiKey: string): ReturnType<typeof createOpenAI> {
  const openrouterKey = process.env.OPENROUTER_API_KEY
  if (openrouterKey) {
    return createOpenAI({
      apiKey: openrouterKey,
      baseURL: process.env.OPENROUTER_BASE_URL || "https://openrouter.ai/api/v1",
    })
  }
  return createOpenAI({ apiKey })
}
