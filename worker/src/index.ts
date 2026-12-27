/**
 * free-decision-router as a Cloudflare Worker.
 *
 * A Jev / Clef-compatible decision API that callers use with no key and no
 * signup. Backends, best first:
 *   - keyed native (TypeSafe / OpenRouter / AIML), only if their secret is set
 *   - Workers AI Clef via the AI binding (real Clef, billed to this account's
 *     free daily Neurons; callers still need no key)
 *   - OVHcloud's anonymous clef-flash
 *   - emulated: free key-less chat LLMs answering as JSON probabilities
 */

import bundledRegistry from "../../registry/providers.json";

// ---------------------------------------------------------------------------
// types
// ---------------------------------------------------------------------------

type QuestionType = "noul" | "choice" | "score" | "box";

interface Question {
  type: QuestionType;
  instructions: unknown;
  criteria?: Record<string, unknown> | unknown[] | null;
}

interface DecisionRequest {
  model: string;
  state: unknown;
  questions: Record<string, Question>;
  images?: string[];
  strict: boolean;
}

type Answer = Record<string, unknown>;

interface Decision {
  answers: Record<string, Answer>;
  model: string;
  provider: string;
  emulated: boolean;
  usage: Record<string, unknown>;
  via?: Record<string, string>; // custom endpoint: base_url and detected dialect
}

interface AiBinding {
  run(model: string, input: unknown): Promise<unknown>;
}

interface RateLimiter {
  limit(options: { key: string }): Promise<{ success: boolean }>;
}

export interface Env {
  AI?: AiBinding;
  RATE_LIMITER?: RateLimiter;
  CLEF_DEFAULT_MODEL?: string;
  TYPESAFE_API_KEY?: string;
  OPENROUTER_API_KEY?: string;
  AIMLAPI_KEY?: string;
  REGISTRY_URL?: string;
}

class ProviderError extends Error {
  constructor(message: string, public rateLimited = false, public unsupported = false, public status = 0) {
    super(message);
  }
}

class BadRequest extends Error {}

// ---------------------------------------------------------------------------
// request validation
// ---------------------------------------------------------------------------

const isObject = (v: unknown): v is Record<string, unknown> =>
  typeof v === "object" && v !== null && !Array.isArray(v);

function validate(body: unknown): DecisionRequest {
  if (!isObject(body)) throw new BadRequest("body must be a JSON object");
  const { model = "auto", state = null, questions, images, strict = false } = body;
  if (typeof model !== "string") throw new BadRequest("model must be a string");
  if (!isObject(questions)) throw new BadRequest("questions must be an object of named questions");
  const ids = Object.keys(questions);
  if (ids.length < 1 || ids.length > 64) throw new BadRequest("questions must have 1-64 entries");
  for (const id of ids) {
    const q = questions[id];
    if (!isObject(q)) throw new BadRequest(`questions.${id} must be an object`);
    if (!["noul", "choice", "score", "box"].includes(q.type as string))
      throw new BadRequest(`questions.${id}.type must be noul, choice, score or box`);
    if (q.instructions === undefined || q.instructions === null || q.instructions === "")
      throw new BadRequest(`questions.${id}.instructions is required`);
    const c = q.criteria;
    if (q.type === "choice" && (!isObject(c) || Object.keys(c).length < 1 || Object.keys(c).length > 255))
      throw new BadRequest(`questions.${id}: choice needs criteria, an object of 1-255 option keys`);
    if (q.type === "score" && (!Array.isArray(c) || c.length < 2 || c.length > 10))
      throw new BadRequest(`questions.${id}: score needs criteria, an array of 2-10 levels, lowest first`);
    if (q.type === "noul" && c != null && !isObject(c))
      throw new BadRequest(`questions.${id}: noul criteria must be an object like {"true": "...", "false": "..."}`);
    if (q.type === "box" && c != null) throw new BadRequest(`questions.${id}: box takes no criteria`);
  }
  if (images !== undefined && images !== null) {
    if (!Array.isArray(images) || images.length > 32 || !images.every((i) => typeof i === "string" && i.startsWith("data:image/")))
      throw new BadRequest("images must be an array of up to 32 data:image/...;base64 URLs");
  }
  if (typeof strict !== "boolean") throw new BadRequest("strict must be a boolean");
  return {
    model: model.trim() || "auto",
    state,
    questions: questions as Record<string, Question>,
    images: (images as string[] | null) ?? undefined,
    strict,
  };
}

// ---------------------------------------------------------------------------
// answer helpers
// ---------------------------------------------------------------------------

const text = (v: unknown): string => (v == null ? "" : typeof v === "string" ? v : JSON.stringify(v));

const nonneg = (v: unknown): number => {
  const n = Number(v);
  return Number.isFinite(n) ? Math.max(0, n) : 0;
};

const round4 = (n: number) => Math.round(n * 10000) / 10000;

function normalise(raw: Record<string, unknown>, keys: string[], fallback?: string): Record<string, number> {
  // Raw weights need not sum to 1; only negatives are dropped.
  const probs: Record<string, number> = {};
  for (const k of keys) probs[k] = nonneg(raw[k]);
  const total = keys.reduce((s, k) => s + probs[k], 0);
  if (total <= 0) {
    for (const k of keys) probs[k] = fallback && keys.includes(fallback) ? (k === fallback ? 1 : 0) : round4(1 / keys.length);
    return probs;
  }
  for (const k of keys) probs[k] = round4(probs[k] / total);
  return probs;
}

const argmax = (p: Record<string, number>) => Object.keys(p).reduce((a, b) => (p[b] > p[a] ? b : a));

function noulAnswer(pYes: unknown): Answer {
  return { type: "noul", noul: round4(Math.min(1, nonneg(pYes))) };
}

function choiceAnswer(q: Question, raw: Record<string, unknown>, picked?: unknown): Answer {
  const probs = normalise(raw, Object.keys(q.criteria as object), typeof picked === "string" ? picked : undefined);
  const choice = argmax(probs);
  return { type: "choice", choice, confidence: probs[choice], probabilities: probs };
}

function scoreAnswer(q: Question, raw: Record<string, unknown>, picked?: unknown): Answer {
  const levels = q.criteria as unknown[];
  const keys = levels.map((_, i) => String(i));
  let fallback: string | undefined;
  if (picked != null && Number.isFinite(Number(picked)))
    fallback = String(Math.min(levels.length - 1, Math.max(0, Math.round(Number(picked)))));
  const probs = normalise(raw, keys, fallback);
  const score = round4(keys.reduce((s, k) => s + Number(k) * probs[k], 0));
  return {
    type: "score",
    score,
    confidence: Math.max(...Object.values(probs)),
    legend: Object.fromEntries(levels.map((l, i) => [String(i), text(l)])),
    probabilities: probs,
  };
}

function checkAnswers(req: DecisionRequest, answers: unknown, provider: string): Record<string, Answer> {
  if (!isObject(answers)) throw new ProviderError(`${provider} returned no answers object`);
  const out: Record<string, Answer> = {};
  for (const [id, q] of Object.entries(req.questions)) {
    const a = answers[id];
    if (!isObject(a)) throw new ProviderError(`${provider} did not answer ${id}`);
    out[id] = { type: q.type, ...a };
  }
  return out;
}

const nativeQuestions = (req: DecisionRequest) =>
  Object.fromEntries(
    Object.entries(req.questions).map(([id, q]) => [
      id,
      q.criteria == null ? { type: q.type, instructions: q.instructions } : { type: q.type, instructions: q.instructions, criteria: q.criteria },
    ]),
  );

const MAX_RESPONSE_BYTES = 4 * 1024 * 1024;

async function fetchJson(
  provider: string,
  url: string,
  init: { method?: string; body?: unknown; headers?: Record<string, string> } = {},
  timeoutMs = 60000,
  noRedirects = false,
): Promise<any> {
  let response: Response;
  try {
    response = await fetch(url, {
      method: init.method ?? "POST",
      headers: init.body === undefined ? init.headers : { "Content-Type": "application/json", ...init.headers },
      body: init.body === undefined ? undefined : JSON.stringify(init.body),
      signal: AbortSignal.timeout(timeoutMs),
      // Custom endpoints: never follow a redirect, which could carry the key elsewhere.
      redirect: noRedirects ? "manual" : "follow",
    });
  } catch (error) {
    throw new ProviderError(`${provider} request failed: ${(error as Error).message}`);
  }
  if (response.status === 429) throw new ProviderError(`${provider} is rate limited (429)`, true, false, 429);
  if (response.status >= 300 && response.status < 400)
    throw new ProviderError(`${provider} redirected (HTTP ${response.status}); redirects are not followed`, false, false, response.status);
  if (Number(response.headers.get("content-length") ?? 0) > MAX_RESPONSE_BYTES)
    throw new ProviderError(`${provider} response too large`);
  const raw = await response.text();
  if (raw.length > MAX_RESPONSE_BYTES) throw new ProviderError(`${provider} response too large`);
  if (!response.ok) throw new ProviderError(`${provider} HTTP ${response.status}: ${raw.slice(0, 300)}`, false, false, response.status);
  try {
    return JSON.parse(raw);
  } catch {
    throw new ProviderError(`${provider} returned non-JSON: ${raw.slice(0, 200)}`);
  }
}

const postJson = (provider: string, url: string, body: unknown, headers: Record<string, string> = {}, timeoutMs = 60000, noRedirects = false) =>
  fetchJson(provider, url, { body, headers }, timeoutMs, noRedirects);

// ---------------------------------------------------------------------------
// providers
// ---------------------------------------------------------------------------

abstract class Provider {
  abstract name: string;
  abstract smartness: number;
  abstract defaultModel: string;
  emulated = false;
  // false for a provider built from the caller's own key: its 429s must not
  // put the provider on cooldown for everyone else.
  shared = true;
  supportsImages = false;
  supportsBox = false;
  models: Record<string, string> = {};

  serves(canonical: string): boolean {
    return canonical in this.models;
  }

  resolve(model?: string): string {
    const m = model || this.defaultModel;
    return this.models[m] ?? m;
  }

  checkSupported(req: DecisionRequest) {
    if (req.images?.length && !this.supportsImages) throw new ProviderError(`${this.name} does not accept images`, false, true);
    if (!this.supportsBox && Object.values(req.questions).some((q) => q.type === "box"))
      throw new ProviderError(`${this.name} does not support box questions`, false, true);
  }

  abstract decide(req: DecisionRequest, model?: string): Promise<Decision>;
}

/** Real Clef through this account's Workers AI binding. */
class WorkersAIProvider extends Provider {
  name = "workers-ai";
  smartness = 90;
  supportsImages = true;
  models = { clef: "clef", "clef-flash": "clef-flash", "clef-2": "clef-2", "clef-omni": "clef-omni" };
  constructor(private ai: AiBinding, public defaultModel: string) {
    super();
  }

  async decide(req: DecisionRequest, model?: string): Promise<Decision> {
    this.checkSupported(req);
    const m = this.resolve(model);
    if (!(m in this.models)) throw new ProviderError(`workers-ai has no model ${m}`, false, true);
    // The body's model must match the model in the binding id.
    const input: Record<string, unknown> = { model: m, state: req.state, questions: nativeQuestions(req) };
    if (req.images?.length) input.images = req.images;
    let out: any;
    try {
      out = await this.ai.run(`@cf/cloudflare/${m}`, input);
    } catch (error) {
      const message = (error as Error).message ?? String(error);
      throw new ProviderError(`workers-ai failed: ${message}`, /429|rate|neuron|capacity|quota/i.test(message));
    }
    const result = isObject(out) && isObject(out.result) ? out.result : out;
    return {
      answers: checkAnswers(req, result?.answers, this.name),
      model: String(result?.model ?? m),
      provider: this.name,
      emulated: false,
      usage: isObject(result?.usage) ? result.usage : {},
    };
  }
}

/** OVHcloud AI Endpoints' anonymous clef-flash (OpenAI-style decisions dialect, ~2 RPM). */
class OVHClefProvider extends Provider {
  name = "ovh";
  smartness = 80;
  defaultModel = "clef-flash";
  models = { "clef-flash": "clef-flash" };
  endpoint = "https://oai.endpoints.kepler.ai.cloud.ovh.net/v1/decisions";

  translate(req: DecisionRequest, model: string) {
    const questions = Object.entries(req.questions).map(([id, q]) => {
      let instructions = text(q.instructions);
      if (q.type === "noul") {
        if (isObject(q.criteria))
          instructions += `\n(${Object.entries(q.criteria).map(([k, v]) => `${k} = ${text(v)}`).join("; ")})`;
        return { id, type: "predicate", instructions };
      }
      if (q.type === "choice") {
        const choices = Object.entries(q.criteria as object).map(([value, d]) =>
          d == null ? { value } : { value, description: text(d) },
        );
        return { id, type: "choice", instructions, choices };
      }
      return { id, type: "score", instructions, levels: (q.criteria as unknown[]).map((l) => ({ label: text(l) })) };
    });
    return { model, input: text(req.state), questions };
  }

  probabilities(item: Record<string, any>, keyField: string): Record<string, unknown> {
    const p = item.probabilities;
    if (isObject(p)) return p;
    if (Array.isArray(p))
      return Object.fromEntries(
        p.filter(isObject).map((e: any, i) => [String(e[keyField] ?? e.value ?? e.label ?? i), e.probability ?? 0]),
      );
    return {};
  }

  answer(q: Question, item: Record<string, any>): Answer {
    if (q.type === "noul") {
      for (const k of ["noul", "probability", "p", "score", "confidence"])
        if (k in item && typeof item[k] !== "boolean") return noulAnswer(item[k]);
      const v = item.value ?? item.answer;
      if (typeof v === "boolean") return noulAnswer(v ? 1 : 0);
      throw new ProviderError(`ovh predicate answer unreadable: ${JSON.stringify(item)}`);
    }
    if (q.type === "choice") return choiceAnswer(q, this.probabilities(item, "value"), item.choice ?? item.value ?? item.answer);
    const levels = (q.criteria as unknown[]).map(text);
    const byLabel = this.probabilities(item, "level");
    const probs = Object.fromEntries(Object.entries(byLabel).map(([k, v]) => [levels.includes(k) ? String(levels.indexOf(k)) : k, v]));
    return scoreAnswer(q, probs, item.score ?? item.level ?? item.value);
  }

  async decide(req: DecisionRequest, model?: string): Promise<Decision> {
    this.checkSupported(req);
    const m = this.resolve(model);
    const payload = await postJson(this.name, this.endpoint, this.translate(req, m));
    return this.parse(req, payload, m, this.name);
  }

  /** OpenAI-style decisions response → Jev answers (answers keyed by id or as a list). */
  parse(req: DecisionRequest, payload: any, model: string, provider: string): Decision {
    if (isObject(payload) && isObject(payload.result)) payload = payload.result;
    let raw: any = payload?.answers ?? payload?.decisions;
    if (Array.isArray(raw)) raw = Object.fromEntries(raw.filter(isObject).map((i: any) => [i.id, i]));
    if (!isObject(raw)) throw new ProviderError(`${provider} returned an unexpected shape: ${JSON.stringify(payload).slice(0, 300)}`);
    const answers: Record<string, Answer> = {};
    for (const [id, q] of Object.entries(req.questions)) {
      if (!isObject(raw[id])) throw new ProviderError(`${provider} did not answer ${id}`);
      answers[id] = this.answer(q, raw[id] as Record<string, any>);
    }
    return { answers, model: String(payload?.model ?? model), provider, emulated: false, usage: isObject(payload?.usage) ? payload.usage : {} };
  }
}

/** Real Jev/Clef behind an API key held as a Worker secret. */
class KeyedProvider extends Provider {
  constructor(
    public name: string,
    public smartness: number,
    public defaultModel: string,
    public models: Record<string, string>,
    private endpoint: string,
    private apiKey: string,
    private imagesAsStateParts = false,
  ) {
    super();
    this.supportsBox = true;
    this.supportsImages = imagesAsStateParts;
  }

  async decide(req: DecisionRequest, model?: string): Promise<Decision> {
    this.checkSupported(req);
    const m = this.resolve(model);
    let state = req.state;
    if (req.images?.length && this.imagesAsStateParts)
      state = [state, ...req.images.map((url) => ({ type: "image_url", image_url: { url } }))];
    const payload = await postJson(this.name, this.endpoint, { model: m, state, questions: nativeQuestions(req) }, {
      Authorization: `Bearer ${this.apiKey}`,
    });
    return {
      answers: checkAnswers(req, payload?.answers, this.name),
      model: String(payload?.model ?? m),
      provider: this.name,
      emulated: false,
      usage: isObject(payload?.usage) ? payload.usage : {},
    };
  }
}

/** Clef on the caller's own Cloudflare account (REST API wraps the body in `result`). */
class CloudflareRESTProvider extends Provider {
  name = "cloudflare";
  smartness = 110;
  defaultModel = "clef";
  supportsImages = true;
  models = { clef: "clef", "clef-flash": "clef-flash", "clef-2": "clef-2", "clef-omni": "clef-omni" };
  constructor(private token: string, private accountId: string) {
    super();
  }

  async decide(req: DecisionRequest, model?: string): Promise<Decision> {
    this.checkSupported(req);
    const m = this.resolve(model);
    const body: Record<string, unknown> = { model: m, state: req.state, questions: nativeQuestions(req) };
    if (req.images?.length) body.images = req.images;
    const url = `https://api.cloudflare.com/client/v4/accounts/${encodeURIComponent(this.accountId)}/ai/run/@cf/cloudflare/${m}`;
    const payload = await postJson(this.name, url, body, { Authorization: `Bearer ${this.token}` });
    if (payload?.success === false) throw new ProviderError(`cloudflare error: ${JSON.stringify(payload.errors)}`);
    const result = isObject(payload?.result) ? payload.result : payload;
    return {
      answers: checkAnswers(req, result?.answers, this.name),
      model: String(result?.model ?? m),
      provider: this.name,
      emulated: false,
      usage: isObject(result?.usage) ? result.usage : {},
    };
  }
}

// --- emulation on free chat LLMs -------------------------------------------

const SYSTEM_PROMPT =
  "You are a decision model. You never write prose. You read a STATE and answer every QUESTION " +
  "with calibrated probabilities. Respond with a single JSON object and nothing else: no markdown, no explanation.";

/** Question ids become q1, q2, ... so the id itself never carries meaning. */
function buildPrompt(req: DecisionRequest): { prompt: string; aliases: Record<string, string> } {
  const aliases: Record<string, string> = {};
  const lines = ["STATE:", text(req.state) || "(empty)", "", "QUESTIONS (answer every one):"];
  const example: Record<string, unknown> = {};
  Object.entries(req.questions).forEach(([id, q], i) => {
    const alias = `q${i + 1}`;
    aliases[alias] = id;
    const instr = text(q.instructions);
    if (q.type === "noul") {
      lines.push(`- "${alias}" (yes/no): ${instr}`);
      if (isObject(q.criteria)) for (const [k, v] of Object.entries(q.criteria)) lines.push(`    ${k}: ${text(v)}`);
      lines.push('    Answer as {"p_yes": <probability 0..1 that the answer is yes/true>}');
      example[alias] = { p_yes: 0 };
    } else if (q.type === "choice") {
      lines.push(`- "${alias}" (pick one option): ${instr}`);
      for (const [k, d] of Object.entries(q.criteria as object)) lines.push(`    "${k}"${d == null ? "" : `: ${text(d)}`}`);
      lines.push('    Answer as {"probabilities": {<option>: <p>, ...}} over exactly these options, summing to 1');
      example[alias] = { probabilities: Object.fromEntries(Object.keys(q.criteria as object).map((k) => [k, 0])) };
    } else if (q.type === "score") {
      lines.push(`- "${alias}" (score on a scale): ${instr}`);
      (q.criteria as unknown[]).forEach((d, lvl) => lines.push(`    ${lvl}: ${text(d)}`));
      lines.push('    Answer as {"probabilities": {"0": <p>, "1": <p>, ...}} over every level, summing to 1');
      example[alias] = { probabilities: Object.fromEntries((q.criteria as unknown[]).map((_, lvl) => [String(lvl), 0])) };
    }
  });
  lines.push("", "Return JSON shaped exactly like this (with real probabilities):", JSON.stringify(example));
  return { prompt: lines.join("\n"), aliases };
}

function extractJson(reply: string): Record<string, any> {
  let t = reply.replace(/<think>[\s\S]*?<\/think>/g, "").trim();
  const fenced = t.match(/```(?:json)?\s*([\s\S]*?)```/);
  if (fenced) t = fenced[1];
  const start = t.indexOf("{");
  const end = t.lastIndexOf("}");
  if (start < 0 || end <= start) throw new Error("no JSON object in reply");
  return JSON.parse(t.slice(start, end + 1));
}

function parseEmulated(req: DecisionRequest, reply: string, aliases: Record<string, string>): Record<string, Answer> {
  const data = extractJson(reply);
  const answers: Record<string, Answer> = {};
  for (const [alias, id] of Object.entries(aliases)) {
    const item = data[alias] ?? data[id];
    if (item == null) throw new Error(`reply skipped ${alias}`);
    const q = req.questions[id];
    if (q.type === "noul") {
      let v = isObject(item) ? (item.p_yes ?? item.noul) : item;
      if (typeof v === "boolean") v = v ? 1 : 0;
      answers[id] = noulAnswer(v);
    } else {
      const probs = isObject(item) ? (isObject(item.probabilities) ? item.probabilities : item) : null;
      if (!probs) throw new Error(`reply for ${alias} has no probabilities`);
      answers[id] = q.type === "choice" ? choiceAnswer(q, probs) : scoreAnswer(q, probs);
    }
  }
  return answers;
}

const REPAIR_PROMPT =
  "That reply was not usable: {error}. Reply again with only the JSON object, shaped exactly like the example, with every question id present.";

// endpoint|model pairs that refused response_format=json_object (per isolate).
const NO_JSON_MODE = new Set<string>();

class EmulatedProvider extends Provider {
  emulated = true;
  defaultModel: string;
  constructor(
    public name: string,
    public smartness: number,
    private endpoint: string,
    private fallbackModels: string[],
    private headers: Record<string, string> = {},
  ) {
    super();
    this.defaultModel = fallbackModels[0];
  }

  serves(canonical: string) {
    return canonical === "emulated";
  }

  async decide(req: DecisionRequest, model?: string): Promise<Decision> {
    this.checkSupported(req);
    const { prompt, aliases } = buildPrompt(req);
    const candidates = model && model !== "emulated" ? [model] : this.fallbackModels;
    let last: Error | undefined;
    let allRateLimited = true;
    for (const candidate of candidates) {
      try {
        return await this.tryModel(req, candidate, prompt, aliases);
      } catch (error) {
        if (error instanceof ProviderError) allRateLimited &&= error.rateLimited;
        else allRateLimited = false;
        last = error instanceof ProviderError ? error : new ProviderError(`${this.name}/${candidate} gave unusable JSON: ${(error as Error).message}`);
      }
    }
    throw new ProviderError(`${this.name} failed: ${last?.message}`, allRateLimited);
  }

  private async complete(model: string, messages: Array<{ role: string; content: string }>, noRedirects: boolean) {
    const body: Record<string, unknown> = { model, temperature: 0, stream: false, messages };
    const modeKey = `${this.endpoint}|${model}`;
    const jsonMode = !NO_JSON_MODE.has(modeKey);
    if (jsonMode) body.response_format = { type: "json_object" };
    let payload: any;
    try {
      payload = await postJson(this.name, this.endpoint, body, this.headers, 45000, noRedirects);
    } catch (error) {
      if (!(jsonMode && error instanceof ProviderError && (error.status === 400 || error.status === 422))) throw error;
      // The endpoint refused JSON mode: remember, and ask again without it.
      NO_JSON_MODE.add(modeKey);
      delete body.response_format;
      payload = await postJson(this.name, this.endpoint, body, this.headers, 45000, noRedirects);
    }
    const msg = payload?.choices?.[0]?.message ?? {};
    let content = msg.content || msg.reasoning || msg.reasoning_content || "";
    if (Array.isArray(content)) content = content.map((p: any) => p?.text ?? "").join("");
    return { content: String(content), payload };
  }

  async tryModel(req: DecisionRequest, model: string, prompt: string, aliases: Record<string, string>, noRedirects = false): Promise<Decision> {
    const messages = [
      { role: "system", content: SYSTEM_PROMPT },
      { role: "user", content: prompt },
    ];
    let { content, payload } = await this.complete(model, messages, noRedirects);
    let answers: Record<string, Answer>;
    try {
      answers = parseEmulated(req, content, aliases);
    } catch (error) {
      // One repair turn: show the model its reply and what was wrong.
      messages.push(
        { role: "assistant", content: content.slice(0, 4000) },
        { role: "user", content: REPAIR_PROMPT.replace("{error}", (error as Error).message) },
      );
      ({ content, payload } = await this.complete(model, messages, noRedirects));
      answers = parseEmulated(req, content, aliases);
    }
    return { answers, model: String(payload?.model ?? model), provider: this.name, emulated: true, usage: isObject(payload?.usage) ? payload.usage : {} };
  }
}

// ---------------------------------------------------------------------------
// custom endpoints: any provider, from a key plus a base URL
// ---------------------------------------------------------------------------

type Dialect = "jev" | "jev-systemone" | "openai-decisions" | "chat";

/**
 * Key prefixes that name exactly one issuer, so the key can be routed without a
 * base URL. A key is only ever sent to the issuer its prefix names, never sprayed
 * across providers to see which one accepts it. Plain "sk-..." keys (OpenAI,
 * DeepSeek, Moonshot, DashScope, most new labs) are ambiguous and need a base URL.
 */
const KEY_PRESETS: Array<{ prefix: string; label: string; baseUrl: string }> = [
  { prefix: "sk-ant-", label: "anthropic", baseUrl: "https://api.anthropic.com/v1" },
  { prefix: "gsk_", label: "groq", baseUrl: "https://api.groq.com/openai/v1" },
  { prefix: "xai-", label: "xai", baseUrl: "https://api.x.ai/v1" },
  { prefix: "hf_", label: "huggingface", baseUrl: "https://router.huggingface.co/v1" },
  { prefix: "AIza", label: "google", baseUrl: "https://generativelanguage.googleapis.com/v1beta/openai" },
  { prefix: "pplx-", label: "perplexity", baseUrl: "https://api.perplexity.ai" },
  { prefix: "nvapi-", label: "nvidia", baseUrl: "https://integrate.api.nvidia.com/v1" },
  { prefix: "csk-", label: "cerebras", baseUrl: "https://api.cerebras.ai/v1" },
];

/** "typesafe/jev-1.14" and "jev-1.13-free" serve "jev"; "cloudflare/clef-flash" serves "clef-flash", not "clef". */
function modelMatches(modelId: string, canonical: string): boolean {
  const segment = (modelId.toLowerCase().split("/").pop() ?? "").replace(/^~/, "").replace(/(:free|-free|:latest)$/, "");
  if (canonical === "jev") return segment.startsWith("jev");
  if (canonical === "clef") return segment === "clef" || segment === "clef-latest";
  return segment === canonical || segment.startsWith(canonical + "-") || segment.startsWith(canonical + ".");
}

const presetForKey = (key: string) => KEY_PRESETS.find((p) => key.startsWith(p.prefix));

/** Accept a base URL (or a full .../chat/completions or .../decisions URL); refuse anything internal. */
function checkBaseUrl(raw: string): string {
  let url: URL;
  try {
    url = new URL(raw.trim());
  } catch {
    throw new BadRequest("X-Provider-Base-URL is not a valid URL");
  }
  if (url.protocol !== "https:") throw new BadRequest("X-Provider-Base-URL must use https");
  if (url.username || url.password) throw new BadRequest("X-Provider-Base-URL must not contain credentials");
  const host = url.hostname.toLowerCase();
  const blockedName = host === "localhost" || /\.(localhost|local|internal|lan|home|corp)$/.test(host) || !host.includes(".");
  const ipv4 = host.match(/^(\d+)\.(\d+)\.(\d+)\.(\d+)$/)?.slice(1).map(Number);
  const privateIp =
    ipv4 &&
    (ipv4[0] === 10 || ipv4[0] === 127 || ipv4[0] === 0 || (ipv4[0] === 169 && ipv4[1] === 254) ||
      (ipv4[0] === 172 && ipv4[1] >= 16 && ipv4[1] <= 31) || (ipv4[0] === 192 && ipv4[1] === 168) ||
      (ipv4[0] === 100 && ipv4[1] >= 64 && ipv4[1] <= 127) || ipv4[0] >= 224);
  if (blockedName || privateIp || host.startsWith("[")) throw new BadRequest("X-Provider-Base-URL must be a public host");
  url.search = "";
  url.hash = "";
  return url.toString().replace(/\/+$/, "").replace(/\/(chat\/completions|decisions|systemone|models)$/, "");
}

const DECISION_MODEL = /(jev|clef|decide|decision)/i;
const NOT_CHAT =
  /(embed|tts|whisper|transcri|speech|audio|image|dall-e|diffusion|sdxl|flux|rerank|guard|moderation|ocr|translate|summari[sz]|realtime|search|-vl-|vision)/i;
const FLAGSHIP = /(gpt-5|gpt-4\.1|claude|gemini-[23]|deepseek|qwen3|kimi|glm-[45]|minimax|grok|llama-4|mistral-large|nemotron-3-(super|ultra))/i;

/** Best guess at the strongest general chat model in a /models list.
 *  Without a key, ":free" / "-free" models go first: the others will refuse. */
function rankChatModels(ids: string[], preferFree = false): string[] {
  const score = (id: string) => {
    const sizes = [...id.matchAll(/(\d+(?:\.\d+)?)b(?![a-z])/gi)].map((m) => Number(m[1]));
    let s = sizes.length ? Math.max(...sizes) : 0;
    if (FLAGSHIP.test(id)) s += 500;
    if (/(mini|nano|lite|tiny|small)(?![a-z])/i.test(id)) s -= 50;
    if (preferFree && /[:-]free$/i.test(id)) s += 10000;
    return s;
  };
  return ids
    .filter((id) => !NOT_CHAT.test(id) && !DECISION_MODEL.test(id))
    .map((id, i) => ({ id, s: score(id), i }))
    .sort((a, b) => b.s - a.s || a.i - b.i)
    .map((x) => x.id);
}

interface Discovery {
  models: string[];
  dialect?: Dialect;
  expires: number;
}

// Per isolate; keyed by base URL plus a hash of the key (model lists can be per account).
const DISCOVERY_TTL_MS = 60 * 60 * 1000;
const discoveryCache = new Map<string, Discovery>();

async function sha256Short(value: string): Promise<string> {
  const digest = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(value));
  return [...new Uint8Array(digest).slice(0, 8)].map((b) => b.toString(16).padStart(2, "0")).join("");
}

const isAuthError = (e: unknown) => e instanceof ProviderError && (e.status === 401 || e.status === 403);

interface CustomOptions {
  name?: string;
  models?: string[]; // registry entries: fixed models, no /models listing
  smartness?: number;
  shared?: boolean;
  headers?: Record<string, string>;
}

/**
 * Any endpoint. Used for caller endpoints (X-Provider-Base-URL: models listed and
 * dialect detected on the fly) and for every registry entry (fixed name, dialect
 * and models).
 */
class CustomProvider extends Provider {
  name: string;
  smartness: number;
  defaultModel: string;
  supportsBox = true;
  supportsImages = true;
  private host: string;
  private staticModels?: string[];
  private extraHeaders: Record<string, string>;

  constructor(
    private baseUrl: string,
    private apiKey: string | undefined,
    private dialectHint?: Dialect,
    public label?: string,
    options: CustomOptions = {},
  ) {
    super();
    this.baseUrl = baseUrl.replace(/\/+$/, "");
    this.host = new URL(this.baseUrl).host;
    this.name = options.name ?? "custom";
    this.staticModels = options.models?.length ? [...options.models] : undefined;
    this.smartness = options.smartness ?? 125; // a caller endpoint: pointed at on purpose
    this.shared = options.shared ?? false;
    this.extraHeaders = options.headers ?? {};
    this.defaultModel = this.staticModels?.[0] ?? "auto-detect";
    this.emulated = dialectHint === "chat";
  }

  private get who(): string {
    return this.label ?? (this.name !== "custom" ? this.name : this.host);
  }

  serves(canonical: string): boolean {
    if (this.name === "custom") return canonical === "custom" || (canonical !== "emulated" && CANONICAL_MODELS.includes(canonical));
    if (this.dialectHint === "chat") return canonical === "emulated";
    return (this.staticModels ?? []).some((m) => modelMatches(m, canonical));
  }

  private headers(): Record<string, string> {
    return this.apiKey ? { ...this.extraHeaders, Authorization: `Bearer ${this.apiKey}` } : { ...this.extraHeaders };
  }

  private async cacheKey() {
    return `${this.baseUrl}|${this.apiKey ? await sha256Short(this.apiKey) : "anon"}`;
  }

  /** GET {base}/models once per hour. A failed listing is fine unless it is an auth error. */
  async discover(): Promise<Discovery> {
    if (this.staticModels) return { models: this.staticModels, dialect: this.dialectHint, expires: Infinity };
    const key = await this.cacheKey();
    const cached = discoveryCache.get(key);
    if (cached && cached.expires > Date.now()) return cached;
    let models: string[] = [];
    try {
      const payload = await fetchJson(this.label ?? this.host, `${this.baseUrl}/models`, { method: "GET", headers: this.headers() }, 15000, true);
      const list = Array.isArray(payload) ? payload : Array.isArray(payload?.data) ? payload.data : Array.isArray(payload?.models) ? payload.models : [];
      models = list.map((m: any) => (typeof m === "string" ? m : m?.id ?? m?.name)).filter((m: unknown): m is string => typeof m === "string");
    } catch (error) {
      if (isAuthError(error)) throw new ProviderError(`${this.host} rejected the key: ${(error as Error).message}`, false, false, 401);
    }
    const discovery: Discovery = { models, dialect: this.dialectHint ?? cached?.dialect, expires: Date.now() + DISCOVERY_TTL_MS };
    discoveryCache.set(key, discovery);
    return discovery;
  }

  async inspect() {
    const d = await this.discover();
    return {
      base_url: this.baseUrl,
      preset: this.label ?? null,
      dialect: d.dialect ?? "not yet detected (found on first decision)",
      decision_models: d.models.filter((m) => DECISION_MODEL.test(m)),
      best_chat_models: rankChatModels(d.models, !this.apiKey).slice(0, 5),
      model_count: d.models.length,
    };
  }

  private async native(req: DecisionRequest, dialect: Dialect, model: string): Promise<Decision> {
    const who = this.who;
    if (dialect === "openai-decisions") {
      const ovh = new OVHClefProvider();
      const payload = await postJson(who, `${this.baseUrl}/decisions`, ovh.translate(req, model), this.headers(), 60000, true);
      return ovh.parse(req, payload, model, who);
    }
    const path = dialect === "jev-systemone" ? "systemone" : "decisions";
    const body: Record<string, unknown> = { model, state: req.state, questions: nativeQuestions(req) };
    if (req.images?.length) body.images = req.images;
    const payload = await postJson(who, `${this.baseUrl}/${path}`, body, this.headers(), 60000, true);
    const result = isObject(payload?.result) ? payload.result : payload;
    return {
      answers: checkAnswers(req, result?.answers, who),
      model: String(result?.model ?? model),
      provider: who,
      emulated: false,
      usage: isObject(result?.usage) ? result.usage : {},
    };
  }

  private async chat(req: DecisionRequest, model: string): Promise<Decision> {
    if (req.images?.length) throw new ProviderError(`${this.host}: images need a native decision endpoint`, false, true);
    if (Object.values(req.questions).some((q) => q.type === "box"))
      throw new ProviderError(`${this.host}: box questions need a native decision endpoint`, false, true);
    const who = this.who;
    const emulator = new EmulatedProvider(who, 0, `${this.baseUrl}/chat/completions`, [model], this.headers());
    const { prompt, aliases } = buildPrompt(req);
    return emulator.tryModel(req, model, prompt, aliases, true);
  }

  async decide(req: DecisionRequest, model?: string): Promise<Decision> {
    const discovery = await this.discover();
    const ids = discovery.models;
    let wanted = model && model !== "custom" && model !== "emulated" ? model : undefined;
    if (wanted && CANONICAL_MODELS.includes(wanted)) {
      // "jev" / "clef-2" etc.: find that model on this endpoint.
      const match = ids.find((id) => modelMatches(id, wanted!));
      if (!match) throw new ProviderError(`${this.host} does not list a ${wanted} model`, false, true);
      wanted = match;
    }
    const decisionIds = ids.filter((id) => DECISION_MODEL.test(id));
    // Registry entries keep their curated order; caller endpoints are ranked.
    const chatIds = this.staticModels ? ids : rankChatModels(ids, !this.apiKey);

    // Ordered attempts. Native dialects only when there is a model they could serve.
    const nativeDialects: Dialect[] = ["jev", "jev-systemone", "openai-decisions"];
    const attempts: Array<[Dialect, string]> = [];
    const known = discovery.dialect;
    if (known && known !== "chat") {
      const m = wanted ?? decisionIds[0] ?? this.staticModels?.[0];
      if (m) attempts.push([known, m]);
    }
    if (!known) {
      const nativeModel = wanted ?? decisionIds[0];
      if (nativeModel) for (const d of nativeDialects) attempts.push([d, nativeModel]);
    }
    if (!known || known === "chat" || !attempts.length) {
      const chatCandidates = wanted ? [wanted] : chatIds.slice(0, 3);
      for (const m of chatCandidates) attempts.push(["chat", m]);
    }
    if (!attempts.length)
      throw new ProviderError(`${this.host}: could not list models; name one with "model": "custom:<model-id>"`, false, true);

    const errors: string[] = [];
    let allRateLimited = true;
    // Only remember "chat" if every native try failed for a lasting reason (route
    // missing, request shape refused), not a 429 or a 5xx that may clear up.
    let nativeRuledOut = true;
    for (const [dialect, m] of attempts) {
      try {
        const decision = dialect === "chat" ? await this.chat(req, m) : await this.native(req, dialect, m);
        if (!this.staticModels && (dialect !== "chat" || nativeRuledOut)) discovery.dialect = dialect;
        decision.via = { base_url: this.baseUrl, dialect };
        return decision;
      } catch (error) {
        const e = error instanceof ProviderError ? error : new ProviderError(`${this.host}/${m}: ${(error as Error).message}`);
        errors.push(`${dialect}/${m}: ${e.message}`);
        // With a key, 401/403 means the key is bad: stop. Without one, it only
        // means this model needs a key: try the next.
        if (isAuthError(e) && this.apiKey) throw new ProviderError(`${this.host} rejected the key: ${e.message}`, false, false, e.status);
        allRateLimited &&= e.rateLimited;
        if (dialect !== "chat" && ![400, 404, 405, 415, 422, 501].includes(e.status)) nativeRuledOut = false;
      }
    }
    throw new ProviderError(`${this.who} failed: ${errors.join(" | ")}`, allRateLimited);
  }
}

// ---------------------------------------------------------------------------
// registry and routing
// ---------------------------------------------------------------------------

const CANONICAL_MODELS = ["jev", "jev-1.14", "jev-1.13", "clef", "clef-flash", "clef-2", "clef-omni", "emulated"];
// (also "custom" / "custom:<model-id>" when the caller sends a custom endpoint)

const JEV_TYPESAFE = { jev: "jev-latest", "jev-1.14": "jev-1.14", "jev-1.13": "jev-1.13" };
const JEV_CLEF_OPENROUTER = {
  jev: "~typesafe/jev-latest", "jev-1.14": "typesafe/jev-1.14", "jev-1.13": "typesafe/jev-1.13",
  clef: "cloudflare/clef", "clef-flash": "cloudflare/clef-flash", "clef-omni": "cloudflare/clef-omni",
};
const JEV_AIML = { jev: "typesafe/jev-1.14", "jev-1.14": "typesafe/jev-1.14", "jev-1.13": "typesafe/jev-1.13" };
const URL_TYPESAFE = "https://api.typesafe.ai/v1/systemone";
const URL_OPENROUTER = "https://openrouter.ai/api/v1/decisions";
const URL_AIML = "https://api.aimlapi.com/v1/decisions";

/**
 * Providers built from keys the caller sent with this request. They rank above
 * everything else (the caller is paying for them) and live only for this request.
 *
 *   X-TypeSafe-Key, X-OpenRouter-Key, X-AIML-Key,
 *   X-Cloudflare-Token + X-Cloudflare-Account-Id,
 *   or Authorization: Bearer sk-or-... (OpenRouter, so its SDK works unchanged)
 */
function callerProviders(headers: Headers, notes: string[] = []): Provider[] {
  const bearer = headers.get("Authorization")?.match(/^Bearer\s+(\S+)$/i)?.[1];
  const providerKey = headers.get("X-Provider-Key") ?? undefined;
  const baseUrlHeader = headers.get("X-Provider-Base-URL");
  const dialectHeader = headers.get("X-Provider-Dialect") ?? undefined;
  if (dialectHeader && !["jev", "jev-systemone", "openai-decisions", "chat"].includes(dialectHeader))
    throw new BadRequest("X-Provider-Dialect must be jev, jev-systemone, openai-decisions or chat");
  const openrouterKey = headers.get("X-OpenRouter-Key") ?? (bearer?.startsWith("sk-or-") ? bearer : null);
  const typesafeKey = headers.get("X-TypeSafe-Key");
  const aimlKey = headers.get("X-AIML-Key");
  const cfToken = headers.get("X-Cloudflare-Token");
  const cfAccount = headers.get("X-Cloudflare-Account-Id");
  const out: Provider[] = [];
  if (typesafeKey) out.push(new KeyedProvider("typesafe", 120, "jev", JEV_TYPESAFE, URL_TYPESAFE, typesafeKey));
  if (openrouterKey) out.push(new KeyedProvider("openrouter", 115, "jev", JEV_CLEF_OPENROUTER, URL_OPENROUTER, openrouterKey, true));
  if (cfToken && cfAccount) out.push(new CloudflareRESTProvider(cfToken, cfAccount));
  if (aimlKey) out.push(new KeyedProvider("aimlapi", 105, "jev", JEV_AIML, URL_AIML, aimlKey));

  // Any other provider: key + base URL, or a key whose prefix names its issuer.
  if (baseUrlHeader) {
    out.push(new CustomProvider(checkBaseUrl(baseUrlHeader), providerKey ?? (openrouterKey === bearer ? undefined : bearer), dialectHeader as Dialect | undefined));
  } else {
    const key = providerKey ?? (bearer && !bearer.startsWith("sk-or-") ? bearer : undefined);
    const preset = key ? presetForKey(key) : undefined;
    if (key?.startsWith("sk-or-") && !openrouterKey) {
      out.push(new KeyedProvider("openrouter", 115, "jev", JEV_CLEF_OPENROUTER, URL_OPENROUTER, key, true));
    } else if (key && preset) {
      out.push(new CustomProvider(preset.baseUrl, key, dialectHeader as Dialect | undefined, preset.label));
    } else if (providerKey) {
      throw new BadRequest(
        "can't tell which provider issued X-Provider-Key (keys like sk-... are used by many). Send X-Provider-Base-URL too, e.g. https://api.deepseek.com/v1",
      );
    } else if (bearer && !bearer.startsWith("sk-or-")) {
      notes.push("ignored the Authorization key: unknown issuer. Send X-Provider-Base-URL to use it");
    }
  }
  for (const p of out) p.shared = false;
  return out;
}

function configuredProviders(env: Env, registry: unknown, headers?: Headers, notes: string[] = []): Provider[] {
  const providers: Provider[] = registryProviders(env, registry);
  if (env.AI) providers.push(new WorkersAIProvider(env.AI, env.CLEF_DEFAULT_MODEL || "clef-flash"));
  if (env.TYPESAFE_API_KEY) providers.push(new KeyedProvider("typesafe", 100, "jev", JEV_TYPESAFE, URL_TYPESAFE, env.TYPESAFE_API_KEY));
  if (env.OPENROUTER_API_KEY)
    providers.push(new KeyedProvider("openrouter", 95, "jev", JEV_CLEF_OPENROUTER, URL_OPENROUTER, env.OPENROUTER_API_KEY, true));
  if (env.AIMLAPI_KEY) providers.push(new KeyedProvider("aimlapi", 85, "jev", JEV_AIML, URL_AIML, env.AIMLAPI_KEY));
  // A caller's own key replaces the server's provider of the same name.
  const caller = headers ? callerProviders(headers, notes) : [];
  const callerNames = new Set(caller.map((p) => p.name));
  return [...caller, ...providers.filter((p) => !callerNames.has(p.name))].sort((a, b) => b.smartness - a.smartness);
}

// --- registry: endpoints as data (registry/providers.json) -------------------

interface RegistryEntry {
  name: string;
  base_url: string;
  dialect: Dialect;
  models: string[];
  smartness?: number;
  status?: string;
  auth?: "none" | { env: string } | { bearer: string };
  headers?: Record<string, string>;
}

const RESERVED_NAMES = new Set(["auto", "custom", "emulated", "workers-ai", "typesafe", "openrouter", "aimlapi", "cloudflare"]);
const DIALECTS: Dialect[] = ["jev", "jev-systemone", "openai-decisions", "chat"];

function validEntry(e: any): e is RegistryEntry {
  return (
    isObject(e) &&
    typeof e.name === "string" && /^[a-z0-9][a-z0-9-]{0,47}$/.test(e.name) && !RESERVED_NAMES.has(e.name) &&
    typeof e.base_url === "string" && e.base_url.startsWith("https://") &&
    DIALECTS.includes(e.dialect as Dialect) &&
    Array.isArray(e.models) && e.models.length > 0 && e.models.every((m: unknown) => typeof m === "string" && m) &&
    (e.smartness === undefined || (Number.isInteger(e.smartness) && (e.smartness as number) >= 0 && (e.smartness as number) <= 100)) &&
    (e.headers === undefined || (isObject(e.headers) && !Object.keys(e.headers).some((k) => k.toLowerCase() === "authorization")))
  );
}

function registryProviders(env: Env, data: unknown): Provider[] {
  const entries = isObject(data) && Array.isArray(data.providers) ? data.providers : [];
  const out: Provider[] = [];
  for (const e of entries) {
    if (!validEntry(e)) continue; // a bad entry is skipped, never fatal
    if (!["active", "busy", undefined].includes(e.status)) continue;
    let key: string | undefined;
    const auth = e.auth ?? "none";
    if (auth !== "none") {
      if ("bearer" in auth) key = auth.bearer;
      else if ("env" in auth) {
        key = (env as unknown as Record<string, unknown>)[auth.env] as string | undefined;
        if (!key) continue; // needs a secret this Worker doesn't have
      } else continue;
    }
    out.push(new CustomProvider(e.base_url, key, e.dialect, undefined, {
      name: e.name, models: e.models, smartness: e.smartness ?? 30, shared: true, headers: e.headers,
    }));
  }
  return out;
}

// Optional live registry (REGISTRY_URL, e.g. the raw GitHub file): refreshed every
// 10 minutes per isolate; any failure keeps the bundled copy.
const REGISTRY_TTL_MS = 10 * 60 * 1000;
let liveRegistry: { data: unknown; expires: number } | undefined;

async function currentRegistry(env: Env): Promise<unknown> {
  if (!env.REGISTRY_URL) return bundledRegistry;
  if (liveRegistry && liveRegistry.expires > Date.now()) return liveRegistry.data;
  try {
    const response = await fetch(env.REGISTRY_URL, { signal: AbortSignal.timeout(5000) });
    const data: any = response.ok ? await response.json() : null;
    if (isObject(data) && Array.isArray(data.providers) && data.providers.some(validEntry)) {
      liveRegistry = { data, expires: Date.now() + REGISTRY_TTL_MS };
      return data;
    }
  } catch {
    /* keep the bundled copy */
  }
  liveRegistry = { data: liveRegistry?.data ?? bundledRegistry, expires: Date.now() + 60_000 };
  return liveRegistry.data;
}

// Per-isolate memory: a provider that returned 429 is skipped for a minute.
const COOLDOWN_MS = 60_000;
const coolingUntil = new Map<string, number>();

function plan(providers: Provider[], model: string): Array<[Provider, string | undefined]> {
  if (model === "auto") return providers.map((p) => [p, undefined]);
  const byName = providers.find((p) => p.name === model);
  if (byName) return [[byName, undefined]];
  const sep = model.indexOf(":");
  if (sep > 0) {
    const pinned = providers.find((p) => p.name === model.slice(0, sep));
    if (pinned) return [[pinned, model.slice(sep + 1) || undefined]];
  }
  return providers.filter((p) => p.serves(model)).map((p) => [p, model]);
}

async function attempt(req: DecisionRequest, pairs: Array<[Provider, string | undefined]>, errors: string[]): Promise<Decision | null> {
  const now = Date.now();
  const ready = pairs.filter(([p]) => !p.shared || (coolingUntil.get(p.name) ?? 0) <= now);
  for (const [provider, model] of ready.length ? ready : pairs) {
    try {
      return await provider.decide(req, model);
    } catch (error) {
      const e = error instanceof ProviderError ? error : new ProviderError(`${provider.name}: ${(error as Error).message}`);
      errors.push(e.message);
      if (e.rateLimited && provider.shared) coolingUntil.set(provider.name, Date.now() + COOLDOWN_MS);
    }
  }
  return null;
}

async function route(providers: Provider[], req: DecisionRequest) {
  const errors: string[] = [];
  const pairs = plan(providers, req.model);
  let decision = pairs.length ? await attempt(req, pairs, errors) : null;
  if (decision) return { decision, fallback: false, errors };
  if (!pairs.length) errors.push(`no enabled provider serves model '${req.model}'`);
  if (!req.strict && req.model !== "auto") {
    const tried = new Set(pairs.map(([p]) => p.name));
    decision = await attempt(req, providers.filter((p) => !tried.has(p.name)).map((p) => [p, undefined]), errors);
    if (decision) return { decision, fallback: true, errors };
  }
  return { error: errors.join("; ") };
}

// ---------------------------------------------------------------------------
// HTTP
// ---------------------------------------------------------------------------

const CORS = {
  "Access-Control-Allow-Origin": "*",
  "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
  "Access-Control-Allow-Headers":
    "Content-Type, Authorization, X-OpenRouter-Key, X-TypeSafe-Key, X-AIML-Key, X-Cloudflare-Token, X-Cloudflare-Account-Id, X-Provider-Key, X-Provider-Base-URL, X-Provider-Dialect",
};

const json = (data: unknown, status = 200) =>
  new Response(JSON.stringify(data, null, 2), { status, headers: { "Content-Type": "application/json", ...CORS } });

const EXAMPLE = {
  model: "auto",
  state: "Customer: my card was charged twice and I need the money back today!",
  questions: {
    urgent: { type: "noul", instructions: "Is this urgent?" },
    team: { type: "choice", instructions: "Which team should handle it?", criteria: { billing: "payments and refunds", tech: "bugs and outages" } },
    anger: { type: "score", instructions: "How angry is the customer?", criteria: ["calm", "annoyed", "furious"] },
  },
};

export default {
  async fetch(request: Request, env: Env): Promise<Response> {
    const url = new URL(request.url);
    if (request.method === "OPTIONS") return new Response(null, { status: 204, headers: CORS });
    const notes: string[] = [];
    let providers: Provider[];
    try {
      providers = configuredProviders(env, await currentRegistry(env), request.headers, notes);
    } catch (error) {
      if (error instanceof BadRequest) return json({ detail: error.message }, 400);
      throw error;
    }

    if (request.method === "GET" && url.pathname === "/") {
      return json({
        name: "free-decision-router",
        about: "Jev/Clef-compatible decision API. No API key, no signup.",
        endpoints: { "POST /v1/decisions": "decide", "POST /v1/systemone": "alias", "GET /v1/models": "models", "GET /healthz": "providers" },
        keys: {
          optional: true,
          known: "X-OpenRouter-Key, X-TypeSafe-Key, X-AIML-Key, X-Cloudflare-Token + X-Cloudflare-Account-Id",
          any_provider: "X-Provider-Key + X-Provider-Base-URL (any OpenAI-compatible or decision API); optional X-Provider-Dialect",
          by_prefix: KEY_PRESETS.map((p) => `${p.prefix}… → ${p.label}`).concat("sk-or-… → openrouter"),
          inspect: "GET /v1/models with the same headers shows the models and dialect the router found",
        },
        example: EXAMPLE,
      });
    }
    if (request.method === "GET" && url.pathname === "/healthz") {
      return json({ ok: true, providers: providers.map((p) => ({ name: p.name, emulated: p.emulated, default_model: p.defaultModel })) });
    }
    if (request.method === "GET" && url.pathname === "/v1/models") {
      const data: unknown[] = [{ id: "auto", object: "model", owned_by: "free-decision-router", providers: providers.map((p) => p.name) }];
      for (const c of CANONICAL_MODELS) {
        const serving = providers.filter((p) => p.serves(c)).map((p) => p.name);
        if (serving.length) data.push({ id: c, object: "model", owned_by: "free-decision-router", providers: serving });
      }
      for (const p of providers) data.push({ id: `${p.name}:${p.defaultModel}`, object: "model", owned_by: p.name, emulated: p.emulated });
      // With X-Provider-* headers: show what the router found on that endpoint.
      const custom = providers.find((p): p is CustomProvider => p instanceof CustomProvider);
      let customInfo: unknown;
      if (custom) {
        try {
          customInfo = await custom.inspect();
        } catch (error) {
          customInfo = { error: (error as Error).message };
        }
      }
      return json({ object: "list", data, ...(custom ? { custom: customInfo } : {}), ...(notes.length ? { notes } : {}) });
    }
    if (request.method === "POST" && (url.pathname === "/v1/decisions" || url.pathname === "/v1/systemone")) {
      if (env.RATE_LIMITER) {
        const ip = request.headers.get("CF-Connecting-IP") ?? "unknown";
        const { success } = await env.RATE_LIMITER.limit({ key: ip });
        if (!success) return json({ detail: "rate limit: too many requests from this IP, try again in a minute" }, 429);
      }
      let req: DecisionRequest;
      try {
        req = validate(await request.json());
      } catch (error) {
        return json({ detail: error instanceof BadRequest ? error.message : "body must be valid JSON" }, 422);
      }
      const routed = await route(providers, req);
      if ("error" in routed) return json({ detail: routed.error, ...(notes.length ? { notes } : {}) }, 503);
      const { decision, fallback, errors } = routed;
      return json({
        id: `dec-${crypto.randomUUID().replaceAll("-", "")}`,
        object: "decision",
        created: Math.floor(Date.now() / 1000),
        model: decision.model,
        answers: decision.answers,
        usage: decision.usage,
        free_decision_router: {
          provider: decision.provider,
          emulated: decision.emulated,
          requested_model: req.model,
          fallback,
          // What failed before the answer, e.g. a rejected caller key.
          ...(decision.via ? { via: decision.via } : {}),
          ...(errors.length ? { errors } : {}),
          ...(notes.length ? { notes } : {}),
        },
      });
    }
    return json({ detail: "not found" }, 404);
  },
};
