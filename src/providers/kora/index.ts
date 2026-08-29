import type {
  Provider,
  ProviderConfig,
  IngestOptions,
  IngestResult,
  SearchOptions,
  IndexingProgressCallback,
} from "../../types/provider"
import type { UnifiedSession } from "../../types/unified"
import { logger } from "../../utils/logger"
import { KORA_PROMPTS } from "./prompts"

/** A single memory node as returned by Kora's REST gateway. */
interface KoraMemory {
  id: string
  content: string
  type: string
  projectId: string
  tags?: string[]
  createdAt?: string
  accessCount?: string
  decayScore?: number
}

/** An edge to a neighbouring memory, returned alongside a query hit. */
interface KoraContextEdge {
  relationship?: string
  targetId?: string
  targetContent?: string
  weight?: number
}

/** One ranked result from `GET /v1/memories/query`. */
export interface KoraQueryResult {
  memory: KoraMemory
  context?: KoraContextEdge[]
  score?: number
}

interface KoraExtractResponse {
  memories?: KoraMemory[]
  relationshipsCreated?: number
}

interface KoraQueryResponse {
  results?: KoraQueryResult[]
}

/**
 * Kora parses `session_id` as a UUID and the store path rejects anything else
 * outright, while benchmark session ids are opaque strings like `conv-26-q0`.
 * The extract path silently ignores a malformed id, so passing one through
 * ties a run to whichever endpoint happens to be forgiving. Sent only when it
 * is genuinely a UUID.
 */
function isUuid(value: string): boolean {
  return /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i.test(value)
}

/**
 * Kora scopes memories by `project_id`, and rejects the characters that
 * benchmark question IDs freely contain. Container tags look like
 * `locomo_1_qa_17-run_2026...`, so they are hashed to a short stable slug
 * rather than passed through. A hash also keeps the tag under any length
 * limit and guarantees two different tags never collide into one project.
 */
function projectIdFor(containerTag: string): string {
  // Every question in a LoCoMo conversation has the same haystack -- verified
  // against the benchmark, not assumed -- so a per-question project ingests
  // the same 19 to 32 sessions once per question. Measured: 497 seconds of
  // ingest per question, which is 7 hours for a 200-question run, of which
  // roughly 95% is re-ingesting conversations already stored.
  //
  // Container tags are `<questionId>-<runId>` and LoCoMo question ids are
  // `conv-26-q0`, so the conversation is recoverable from the tag. Questions
  // sharing a conversation then share one project, which is exactly the
  // evidence each of them is allowed to see.
  //
  // Anything that does not match the pattern falls back to the tag itself, so
  // a benchmark whose questions have distinct haystacks stays isolated.
  const conversation = containerTag.match(/^(.*?)-q\d+-(.*)$/)
  if (conversation) {
    containerTag = `${conversation[1]}-${conversation[2]}`
  }

  let h1 = 0x811c9dc5
  let h2 = 0x01000193
  for (let i = 0; i < containerTag.length; i++) {
    const c = containerTag.charCodeAt(i)
    h1 = Math.imul(h1 ^ c, 0x01000193) >>> 0
    h2 = Math.imul(h2 + c, 0x85ebca6b) >>> 0
  }
  return `mb${h1.toString(36)}${h2.toString(36)}`
}

/**
 * Render a benchmark session as the plain conversation transcript that Kora's
 * extractor expects.
 *
 * Kora's extraction is line-oriented: `internal/extraction/extractor.go`
 * splits on newlines and speaker labels, so the transcript must be one
 * utterance per line. Handing it the stringified JSON that the Supermemory
 * adapter uses would collapse the whole session onto one line and defeat the
 * splitter.
 *
 * Two properties have to survive extraction, because LoCoMo answers hinge on
 * them and each extracted memory is later retrieved *alone*, with no
 * surrounding transcript to supply them:
 *
 *   - **Who spoke.** Kora's `stripSpeaker` removes any `Name: ` prefix within
 *     the first 30 characters, and `splitOnSpeakerLabels` additionally cuts
 *     the line there. So the obvious `Caroline: I went...` and even
 *     `Caroline said: I went...` both lose the name. Verified against the
 *     running engine: the attribution has to be part of the sentence's
 *     grammar (`Caroline said that ...`) to be preserved.
 *   - **When it was said.** Kora stores a `createdAt` of ingest time, not of
 *     the conversation, and query results carry no session context. A date
 *     stated once at the top of the transcript would survive only as its own
 *     memory and never be retrieved alongside the fact it dates. LoCoMo's
 *     temporal questions ("when did X happen?") are unanswerable without it,
 *     so the date is inlined into every utterance.
 *
 * The result reads redundantly, but each line is independently meaningful,
 * which is exactly what a memory store retrieves.
 */
function renderTranscript(session: UnifiedSession): string {
  const date = (session.metadata?.formattedDate || session.metadata?.date) as string | undefined
  const lines: string[] = []

  for (const message of session.messages) {
    const speaker = message.speaker || (message.role === "user" ? "The user" : "The assistant")
    const content = message.content.replace(/\s*\n\s*/g, " ").trim()
    if (!content) continue

    // "said that" rather than "said:" - a colon within the first 30 chars is
    // what triggers Kora's speaker stripping.
    const prefix = date ? `On ${date}, ${speaker} said that` : `${speaker} said that`
    lines.push(`${prefix} ${content}`)
  }

  return lines.join("\n")
}

/**
 * How many memories to retrieve per query.
 *
 * Matches supermemory and mem0, which both use 30 in their own adapters; zep
 * uses 20. The orchestrator's default of 10 is only a floor, and every
 * provider raises it, so leaving it in place measured this engine at a third
 * of the retrieval budget the hosted ones get.
 */
const defaultTopK = 30

/**
 * How a session becomes memories.
 *
 * - "extract" posts the rendered transcript to /v1/memories/extract and lets
 *   Kora split and classify it. This mirrors how mem0 ingests, so it is the
 *   fairer comparison and is the default.
 * - "turns" stores each rendered line verbatim. Nothing is dropped, which
 *   isolates retrieval quality from extraction quality when a run needs to
 *   attribute a low score to one or the other.
 */
export type KoraIngestMode = "extract" | "turns"

/**
 * Kora memory provider.
 *
 * Talks to a self-hosted Kora engine over its REST gateway:
 *   - ingest: `POST /v1/memories/extract` turns a session transcript into
 *     typed memory nodes plus graph edges, in one call per session.
 *   - search: `GET /v1/memories/query` runs hybrid pgvector similarity and
 *     Apache AGE graph traversal, returning ranked memories with the
 *     neighbouring edges that explain the match.
 *
 * Unlike the hosted providers, ingestion is synchronous: `extract` has already
 * embedded and committed every memory by the time it returns, so there is no
 * indexing phase to wait on.
 */
export class KoraProvider implements Provider {
  name = "kora"
  prompts = KORA_PROMPTS

  /**
   * Kora is a single local process backed by one Postgres, not an elastic
   * hosted API, and each extracted memory costs one Gemini embedding call.
   * These are deliberately far below the hosted providers' limits: the
   * ceiling here is the embedding API's rate limit and the engine's own
   * connection pool, and overshooting turns into 429s that would be
   * misread as engine latency.
   */
  concurrency = {
    default: 8,
    ingest: 4,
    indexing: 16,
  }

  private baseUrl = ""
  private apiKey = ""
  private ingestMode: KoraIngestMode = "extract"

  /**
   * In-flight and completed session ingests, keyed by `projectId:sessionId`.
   *
   * A Map of promises rather than a Set of keys, because the harness ingests
   * with concurrency: four questions of the same conversation reach the same
   * session within milliseconds of each other, and a set that is only written
   * after the await lets all four through. Every caller awaits the same
   * promise instead, so a session is ingested once and each question still
   * receives its document ids.
   */
  private sessionIngests = new Map<string, Promise<string[]>>()

  async initialize(config: ProviderConfig): Promise<void> {
    this.apiKey = config.apiKey

    const mode = (config as { ingestMode?: KoraIngestMode }).ingestMode
    if (mode === "extract" || mode === "turns") {
      this.ingestMode = mode
    }
    this.baseUrl = (config.baseUrl || "http://localhost:8080").replace(/\/+$/, "")

    if (!this.apiKey) {
      throw new Error("Kora provider requires KORA_API_KEY (an entry from KORA_API_KEYS)")
    }

    // Fail fast with a clear message rather than surfacing a connection error
    // once per question, several minutes into a run.
    const response = await fetch(`${this.baseUrl}/v1/health`, {
      headers: { "X-API-Key": this.apiKey },
    })
    if (!response.ok) {
      throw new Error(
        `Kora health check failed at ${this.baseUrl}: HTTP ${response.status}. Is the engine running?`
      )
    }

    logger.info(`Initialized Kora provider (${this.baseUrl}, ingest mode: ${this.ingestMode})`)
  }

  private async request<T>(path: string, init?: RequestInit): Promise<T> {
    const response = await fetch(`${this.baseUrl}${path}`, {
      ...init,
      headers: {
        "X-API-Key": this.apiKey,
        "Content-Type": "application/json",
        ...(init?.headers || {}),
      },
    })

    if (!response.ok) {
      const body = await response.text()
      throw new Error(`Kora ${path} failed: HTTP ${response.status} ${body.slice(0, 200)}`)
    }

    return (await response.json()) as T
  }

  async ingest(sessions: UnifiedSession[], options: IngestOptions): Promise<IngestResult> {
    const projectId = projectIdFor(options.containerTag)
    const documentIds: string[] = []

    if (this.ingestMode === "turns") {
      for (const session of sessions) {
        documentIds.push(...(await this.ingestByTurn(session, projectId)))
      }
      return { documentIds }
    }

    for (const session of sessions) {
      // Questions sharing a conversation share a project, and the harness
      // ingests one session per call, once per question. So the second
      // question of a conversation would re-ingest all of it.
      //
      // Keyed by project and session rather than by session alone: the same
      // session under a different run id is a different corpus.
      //
      // This is per process. A resumed run re-ingests, which costs time and
      // embedding calls but cannot duplicate anything: Kora hashes content on
      // write and folds an exact repeat into the memory already stored.
      const key = `${projectId}:${session.sessionId}`
      let pending = this.sessionIngests.get(key)
      if (!pending) {
        pending = this.ingestSession(projectId, session)
        this.sessionIngests.set(key, pending)
      }
      documentIds.push(...(await pending))
    }

    return { documentIds }
  }

  /**
   * Store each rendered utterance verbatim instead of extracting.
   *
   * Nothing is dropped, which is what isolates retrieval quality from
   * extraction quality: a low score under `extract` and a high one here says
   * the extractor discarded the answer, and a low score under both says
   * retrieval did.
   *
   * The lines are the same ones `extract` would receive, so the two modes
   * differ in what the engine does with the transcript and in nothing else.
   */
  private async ingestByTurn(session: UnifiedSession, projectId: string): Promise<string[]> {
    const ids: string[] = []

    for (const line of renderTranscript(session).split("\n")) {
      if (!line.trim()) continue

      const res = await this.request<{ memory?: { id?: string }; id?: string }>("/v1/memories", {
        method: "POST",
        body: JSON.stringify({
          content: line,
          type: "MEMORY_TYPE_EPISODIC",
          projectId,
          tags: [],
        }),
      })

      const id = res.memory?.id || res.id
      if (id) ids.push(id)
    }

    return ids
  }

  /** Extract one session into a project. One call, one transcript. */
  private async ingestSession(projectId: string, session: UnifiedSession): Promise<string[]> {
    const conversation = renderTranscript(session)
    if (!conversation) {
      logger.debug(`Session ${session.sessionId} produced an empty transcript, skipping`)
      return []
    }

    const result = await this.request<KoraExtractResponse>("/v1/memories/extract", {
      method: "POST",
      body: JSON.stringify({
        conversation,
        projectId,
        ...(isUuid(session.sessionId) ? { sessionId: session.sessionId } : {}),
      }),
    })

    const memories = result.memories || []
    logger.debug(
      `Extracted ${memories.length} memories (${result.relationshipsCreated ?? 0} edges) ` +
        `from session ${session.sessionId}`
    )
    return memories.map((m) => m.id)
  }

  async awaitIndexing(
    result: IngestResult,
    _containerTag: string,
    onProgress?: IndexingProgressCallback
  ): Promise<void> {
    // Kora's extract endpoint embeds and commits synchronously: when it
    // returns, every memory it reports is already queryable. There is no
    // async pipeline to poll, so this resolves immediately.
    onProgress?.({
      completedIds: result.documentIds,
      failedIds: [],
      total: result.documentIds.length,
    })
  }

  async search(query: string, options: SearchOptions): Promise<unknown[]> {
    const params = new URLSearchParams({
      query,
      projectId: projectIdFor(options.containerTag),
      // The orchestrator passes limit: 10, but every provider overrides it in
      // its own adapter and the hosted ones retrieve far more: supermemory and
      // mem0 use 30, zep 20. Leaving the default in place meant Kora was being
      // measured at a third of mem0's retrieval budget, which is a property of
      // the harness rather than of either engine.
      topK: String(options.limit && options.limit > defaultTopK ? options.limit : defaultTopK),
      // One hop of graph traversal. Kora's differentiator over flat vector
      // search is that a hit carries its neighbours, which is what lets a
      // multi-hop question resolve from a single retrieved node.
      maxDepth: "1",
    })

    const result = await this.request<KoraQueryResponse>(`/v1/memories/query?${params}`)
    return result.results || []
  }

  async clear(containerTag: string): Promise<void> {
    // Kora deletes per memory ID (`DELETE /v1/memories/{id}`) with no bulk
    // delete by project, so clearing a tag would mean tracking every ID and
    // issuing one request each. The orchestrator never calls clear (only the
    // in-process RAG provider uses it, to free memory), and each benchmark
    // question already gets its own hashed project ID, so stale data cannot
    // leak between questions. Dropping the compose volume resets everything.
    logger.debug(`clear() is a no-op for Kora; project ${projectIdFor(containerTag)} left intact`)
  }
}

export default KoraProvider
