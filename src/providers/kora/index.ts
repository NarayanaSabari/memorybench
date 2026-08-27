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

/**
 * The conversation's own date, not the ingest date.
 *
 * Kora timestamps a memory when it is written, so a 2023 transcript ingested
 * today carries today's date and every "when did X happen" question becomes
 * unanswerable. Benchmarks that supply a session date get it folded into the
 * memory text instead, which is the only place Kora will keep it.
 */
function sessionDate(session: UnifiedSession): string {
  const meta = session.metadata || {}
  const formatted = meta.formattedDate
  if (typeof formatted === "string" && formatted.trim()) return formatted.trim()

  const iso = meta.date
  if (typeof iso === "string" && iso.trim()) return iso.slice(0, 10)

  return ""
}

/** Kora parses session_id as a UUID and rejects anything else on the store path. */
function isUuid(value: string): boolean {
  return /^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/i.test(value)
}

/** Default endpoint for a locally running Kora engine (REST gateway). */
const DEFAULT_BASE_URL = "http://localhost:8080"

/**
 * How a session becomes memories.
 *
 * - "extract" posts the raw transcript to /v1/memories/extract and lets Kora
 *   split and classify it. This mirrors how mem0 ingests (send turns, let the
 *   server decide what is worth keeping), so it is the fairer comparison.
 * - "turns" stores each message verbatim via /v1/memories. Nothing is dropped,
 *   which isolates retrieval quality from extraction quality when a run needs
 *   to attribute a low score to one or the other.
 *
 * Kora's extractor is rule-based, not LLM-backed: it classifies line by line
 * and discards greetings, filler, and anything under 10 characters. That
 * discards less signal than an LLM summariser but keeps more noise, and it
 * cannot merge facts spread across turns.
 */
export type KoraIngestMode = "extract" | "turns"

interface KoraMemory {
  id: string
  content: string
  type?: string
  projectId?: string
  tags?: string[]
  createdAt?: string
}

interface KoraQueryResult {
  memory: KoraMemory
  score: number
}

interface KoraQueryResponse {
  results?: KoraQueryResult[]
}

interface KoraExtractResponse {
  memories?: KoraMemory[]
  relationshipsCreated?: number
}

interface KoraStoreResponse {
  memory?: KoraMemory
  id?: string
}

/**
 * Kora memory provider.
 *
 * Kora is a self-hosted memory engine (PostgreSQL + Apache AGE + pgvector)
 * rather than a hosted API, so two things differ from the SaaS providers here.
 *
 * Writes are synchronous. The store and extract calls return only after the
 * embedding is computed and the row is committed, so awaitIndexing has nothing
 * to wait for.
 *
 * There is no bulk delete. The API deletes by id, so clear() enumerates the
 * project and deletes each memory. Benchmarks get isolation for free anyway by
 * mapping containerTag to project_id, which scopes every query server-side.
 */
export class KoraProvider implements Provider {
  name = "kora"
  prompts = KORA_PROMPTS
  concurrency = {
    default: 20,
    ingest: 5,
  }

  private baseUrl = DEFAULT_BASE_URL
  private apiKey = ""
  private ingestMode: KoraIngestMode = "extract"

  async initialize(config: ProviderConfig): Promise<void> {
    this.baseUrl = (config.baseUrl || DEFAULT_BASE_URL).replace(/\/+$/, "")
    this.apiKey = config.apiKey || ""

    const mode = config.ingestMode as KoraIngestMode | undefined
    if (mode === "extract" || mode === "turns") {
      this.ingestMode = mode
    }

    // Fail here rather than midway through an ingest: a wrong port or a server
    // that never came up should not look like a provider that scores zero.
    const health = await this.request<{ status?: string }>("GET", "/v1/health")
    if (health.status !== "ok") {
      throw new Error(
        `Kora health check returned ${JSON.stringify(health)} from ${this.baseUrl}. ` +
          `Start the engine and set KORA_BASE_URL if it is not on ${DEFAULT_BASE_URL}.`
      )
    }

    logger.info(
      `Initialized Kora provider at ${this.baseUrl} (ingest mode: ${this.ingestMode})`
    )
  }

  async ingest(sessions: UnifiedSession[], options: IngestOptions): Promise<IngestResult> {
    const documentIds: string[] = []

    for (const session of sessions) {
      const ids =
        this.ingestMode === "extract"
          ? await this.ingestByExtraction(session, options)
          : await this.ingestByTurn(session, options)
      documentIds.push(...ids)
    }

    return { documentIds }
  }

  /** Post the whole transcript and let Kora decide what to keep. */
  private async ingestByExtraction(
    session: UnifiedSession,
    options: IngestOptions
  ): Promise<string[]> {
    const date = sessionDate(session)
    const body = session.messages
      .map((m) => `${m.speaker || m.role}: ${m.content}`)
      .join("\n")

    if (!body.trim()) return []

    // Dated the same way as turn mode, and for the same reason: Kora records
    // when the memory was written, never when the conversation happened.
    const conversation = date ? `Conversation on ${date}\n${body}` : body

    const res = await this.request<KoraExtractResponse>("POST", "/v1/memories/extract", {
      conversation,
      project_id: options.containerTag,
      // Only sent when it is a UUID. Kora parses this field and the store path
      // rejects anything else outright; benchmark session ids are opaque
      // strings, so passing one through would tie the run to whichever
      // endpoint happens to ignore it.
      ...(isUuid(session.sessionId) ? { session_id: session.sessionId } : {}),
    })

    const ids = (res.memories || []).map((m) => m.id).filter(Boolean)
    if (ids.length === 0) {
      // Worth surfacing: the rule-based extractor drops short or greeting-only
      // turns, so a session can legitimately produce nothing at all.
      logger.debug(`Kora extracted no memories from session ${session.sessionId}`)
    }
    return ids
  }

  /** Store every message verbatim, preserving speaker and conversation date. */
  private async ingestByTurn(
    session: UnifiedSession,
    options: IngestOptions
  ): Promise<string[]> {
    const ids: string[] = []
    const date = sessionDate(session)

    for (const message of session.messages) {
      const content = message.content?.trim()
      if (!content) continue

      // The speaker prefix is deliberate. LoCoMo answers are usually facts one
      // participant stated about themselves, and an unattributed line makes
      // "Caroline is a transgender woman" indistinguishable from someone else
      // saying it about her.
      //
      // The date is prefixed for a blunter reason: Kora stores a createdAt for
      // the write, not for the conversation, so ingesting a 2023 transcript
      // today leaves every memory dated today. A large share of LoCoMo answers
      // are dates ("7 May 2023"), and without this they are unanswerable no
      // matter how good retrieval is.
      const speaker = message.speaker || message.role
      const prefix = date ? `[${date}] ${speaker}` : speaker

      const res = await this.request<KoraStoreResponse>("POST", "/v1/memories", {
        content: `${prefix}: ${content}`,
        type: "MEMORY_TYPE_EPISODIC",
        project_id: options.containerTag,
        // session_id is intentionally omitted. Kora requires a UUID here and
        // rejects the write outright, while benchmark session ids are opaque
        // strings like "conv-26-q0". The extract path silently ignores a
        // malformed id, so this asymmetry only shows up on this path.
        tags: [],
      })

      const id = res.memory?.id || res.id
      if (id) ids.push(id)
    }

    return ids
  }

  async awaitIndexing(
    result: IngestResult,
    _containerTag: string,
    onProgress?: IndexingProgressCallback
  ): Promise<void> {
    // Kora embeds and commits inside the write call, so anything that returned
    // an id is already queryable. Report completion rather than polling.
    onProgress?.({
      completedIds: result.documentIds,
      failedIds: [],
      total: result.documentIds.length,
    })
  }

  async search(query: string, options: SearchOptions): Promise<unknown[]> {
    const params = new URLSearchParams({
      query,
      projectId: options.containerTag,
      topK: String(options.limit || 10),
    })

    const res = await this.request<KoraQueryResponse>(
      "GET",
      `/v1/memories/query?${params.toString()}`
    )

    return (res.results || []).map((r) => ({
      id: r.memory.id,
      content: r.memory.content,
      score: r.score,
      type: r.memory.type,
      createdAt: r.memory.createdAt,
      tags: r.memory.tags,
    }))
  }

  async clear(containerTag: string): Promise<void> {
    // No bulk delete exists, so enumerate first. A broad query with a high
    // topK is the only way to list a project through the public API.
    try {
      const params = new URLSearchParams({
        query: "*",
        projectId: containerTag,
        topK: "1000",
      })
      const res = await this.request<KoraQueryResponse>(
        "GET",
        `/v1/memories/query?${params.toString()}`
      )

      const ids = (res.results || []).map((r) => r.memory.id)
      for (const id of ids) {
        await this.request("DELETE", `/v1/memories/${id}`)
      }

      logger.info(`Cleared ${ids.length} Kora memories for: ${containerTag}`)
    } catch (e) {
      // Non-fatal: a fresh containerTag per run already isolates data, so a
      // failed clear costs disk, not correctness.
      logger.warn(`Failed to clear Kora data for ${containerTag}: ${e}`)
    }
  }

  private async request<T = unknown>(
    method: string,
    path: string,
    body?: unknown
  ): Promise<T> {
    const headers: Record<string, string> = { "Content-Type": "application/json" }
    if (this.apiKey) headers["X-API-Key"] = this.apiKey

    const response = await fetch(`${this.baseUrl}${path}`, {
      method,
      headers,
      body: body === undefined ? undefined : JSON.stringify(body),
    })

    if (!response.ok) {
      const text = await response.text().catch(() => "")
      throw new Error(`Kora ${method} ${path} failed: ${response.status} ${text.slice(0, 300)}`)
    }

    const text = await response.text()
    return (text ? JSON.parse(text) : {}) as T
  }
}

export default KoraProvider
