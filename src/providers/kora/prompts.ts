import type { ProviderPrompts } from "../../types/prompts"
import type { KoraQueryResult } from "./index"

/**
 * Render Kora's query results as readable context.
 *
 * The default prompt dumps the raw JSON response, which for Kora means the
 * answering model has to see past `decayScore`, `accessCount`, UUIDs and
 * enum names to find the sentence that matters. Kora also returns graph
 * edges alongside each hit, and those neighbours are the whole point of a
 * graph-first engine: flattening them into prose is what lets a multi-hop
 * question resolve from a single retrieved node.
 *
 * Note this only changes presentation. Retrieval has already happened, so a
 * cleaner rendering cannot invent a fact the engine failed to find.
 */
function buildKoraContext(context: unknown[]): string {
  const results = context as KoraQueryResult[]

  if (results.length === 0) {
    return "(no memories retrieved)"
  }

  const blocks = results.map((result, index) => {
    const lines: string[] = []
    const score = typeof result.score === "number" ? result.score.toFixed(3) : "n/a"

    lines.push(`[Memory ${index + 1}] (relevance ${score})`)
    lines.push(result.memory?.content ?? "")

    // Deduplicate neighbours: a node retrieved on its own merits can also be
    // the neighbour of another hit, and repeating it wastes context tokens
    // and overweights it in the model's attention.
    const seen = new Set<string>(results.map((r) => r.memory?.content).filter(Boolean) as string[])

    const related = (result.context ?? [])
      .filter((edge) => edge.targetContent && !seen.has(edge.targetContent))
      .map((edge) => {
        const relationship = (edge.relationship ?? "RELATIONSHIP_TYPE_RELATES_TO")
          .replace("RELATIONSHIP_TYPE_", "")
          .toLowerCase()
          .replace(/_/g, " ")
        return `  - (${relationship}) ${edge.targetContent}`
      })

    if (related.length > 0) {
      lines.push("Related memories:")
      lines.push(...related)
    }

    return lines.join("\n")
  })

  return blocks.join("\n\n")
}

export function buildKoraAnswerPrompt(
  question: string,
  context: unknown[],
  questionDate?: string
): string {
  return `You are a question-answering system with access to a memory graph. Answer the question using the retrieved memories below.

Question: ${question}
Question Date: ${questionDate || "Not specified"}

Retrieved memories, ranked by relevance. Each may list related memories connected to it in the graph:
${buildKoraContext(context)}

Instructions:
- Base your answer on the memories above
- Memories are written as attributed statements ("On <date>, X said that ..."); use the attribution when the question asks who said or did something
- Related memories are graph neighbours of a match, and often carry the detail the question actually asks for
- For "when" questions, answer with the absolute date. Each memory is prefixed with the date it was spoken, so resolve any relative reference ("last year", "yesterday") against that prefix rather than repeating it

Answer with the specific value asked for and nothing else:
- Do not restate the question, and do not explain your reasoning
- Give only what was asked. If asked when something happened, give the date alone; if asked what someone read, list only the titles
- Do not add related facts, however relevant they seem. Extra content makes a correct answer wrong
- If the question asks for a list, give every item you can support and no others

- When the question asks what someone would likely do, think, or prefer, reason
  from the memories and commit to an answer. These questions ("Would X ...?",
  "What would X likely ...?") expect a judgement, not a refusal
- Only answer "I don't know" when the memories contain nothing relevant to the
  question at all

Answer:`
}

export const KORA_PROMPTS: ProviderPrompts = {
  answerPrompt: buildKoraAnswerPrompt,
  // No judgePrompt: grading should not vary by provider, or the comparison
  // against Supermemory/Mem0/Zep numbers stops being like-for-like. The
  // built-in per-question-type judge prompts apply.
}
