import type { ProviderPrompts } from "../../types/prompts"

interface KoraSearchResult {
  content?: string
  score?: number
  type?: string
  createdAt?: string
}

/**
 * Kora returns discrete memories rather than conversation chunks, so the
 * context is a flat ranked list. Passing the raw JSON through would spend
 * tokens on ids and tags the judge never uses, and MemScore counts context
 * tokens as one of its three axes, so the shape is worth keeping tight.
 *
 * The memory type is included because Kora classifies each memory as semantic,
 * episodic, or procedural, and that distinction tells the answering model
 * whether it is looking at a standing fact or a one-off event.
 */
function buildKoraContext(context: unknown[]): string {
  const lines: string[] = []

  for (const raw of context) {
    const r = raw as KoraSearchResult
    const content = r.content?.trim()
    if (!content) continue

    const type = (r.type || "").replace("MEMORY_TYPE_", "").toLowerCase()
    const date = r.createdAt ? r.createdAt.slice(0, 10) : ""
    const prefix = [type, date].filter(Boolean).join(", ")

    lines.push(prefix ? `- (${prefix}) ${content}` : `- ${content}`)
  }

  return lines.length > 0 ? lines.join("\n") : "No relevant memories found."
}

export const KORA_PROMPTS: ProviderPrompts = {
  answerPrompt: (question: string, context: unknown[], questionDate?: string) => {
    const memories = buildKoraContext(context)
    const dateLine = questionDate ? `\nToday's date: ${questionDate}` : ""

    return `You are answering a question using memories retrieved from a memory engine.

Memories (most relevant first):
${memories}
${dateLine}

Question: ${question}

Answer using only the memories above. If they do not contain the answer, say so
rather than guessing. Keep the answer short: a name, a date, or a single phrase
where the question allows it.

Answer:`
  },
}
