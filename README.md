# free-decision-router

A **Jev / Clef-compatible decision API** that needs no API key and no signup.
Send a `state` and some typed `questions`; get back typed answers with
probabilities, from whatever free decision backend is up, best first.

It is the decision-model sibling of [`free-llm-router`](../free-llm-router).

## Quick start

```bash
python -m venv .venv
.venv/bin/pip install -e '.[dev]'
.venv/bin/free-decision-router            # http://127.0.0.1:8788
```

```bash
curl http://127.0.0.1:8788/v1/decisions \
  -H 'Content-Type: application/json' \
  -d '{
    "model": "auto",
    "state": "Customer: my card was charged twice and I need the money back today!",
    "questions": {
      "urgent": {"type": "noul",   "instructions": "Is this urgent?"},
      "team":   {"type": "choice", "instructions": "Which team should handle it?",
                 "criteria": {"billing": "payments and refunds", "tech": "bugs and outages"}},
      "anger":  {"type": "score",  "instructions": "How angry is the customer?",
                 "criteria": ["calm", "annoyed", "furious"]}
    }
  }'
```

```json
{
  "id": "dec-…",
  "object": "decision",
  "model": "clef-flash",
  "answers": {
    "urgent": {"type": "noul", "noul": 0.93},
    "team":   {"type": "choice", "choice": "billing", "confidence": 0.97,
               "probabilities": {"billing": 0.97, "tech": 0.03}},
    "anger":  {"type": "score", "score": 1.4, "confidence": 0.55,
               "legend": {"0": "calm", "1": "annoyed", "2": "furious"},
               "probabilities": {"0": 0.05, "1": 0.5, "2": 0.45}}
  },
  "usage": {},
  "free_decision_router": {"provider": "ovh", "emulated": false,
                           "requested_model": "auto", "fallback": false}
}
```

The request and answer shapes are Jev's, so code written for TypeSafe,
OpenRouter's Decisions API or Clef works by changing only the base URL.
`/v1/systemone` (TypeSafe's path) is an alias for `/v1/decisions`.

## Bring your own key (optional)

Keys are never required, but a caller can send their own to reach real Jev or
their own Cloudflare account. Keys go in headers, are used for that request
only, and are never stored or logged.

| Header | Unlocks |
|---|---|
| `X-TypeSafe-Key` | Jev direct from TypeSafe |
| `X-OpenRouter-Key`, or `Authorization: Bearer sk-or-…` | Jev and Clef via OpenRouter |
| `X-Cloudflare-Token` + `X-Cloudflare-Account-Id` | Clef family on your own Cloudflare account |
| `X-AIML-Key` | Jev via AIML API |

```bash
curl https://free-decision-router.gormeet711.workers.dev/v1/decisions \
  -H 'Content-Type: application/json' \
  -H 'X-OpenRouter-Key: sk-or-…' \
  -d '{"model": "jev", "state": "…", "questions": {…}}'
```

Because `Authorization: Bearer sk-or-…` is recognised, OpenRouter's SDK works
by swapping only the base URL.

- A caller's key outranks every free backend and replaces the server's own key
  for that provider.
- If the key is rejected or rate limited, the request falls back to the free
  backends and the response lists what failed in
  `free_decision_router.errors` (e.g. `openrouter HTTP 401`). Send
  `"strict": true` to get the error instead of a fallback.
- One caller's 429 never puts a provider on cooldown for other callers.
- The per-IP limit on the Worker still applies.

Server-wide keys work as before: env vars for the Python server, `wrangler
secret put …` for the Worker. For a provider not in this table, see
[Any provider: custom endpoints](#any-provider-custom-endpoints).

## Cloudflare Worker

`worker/` is the same API as a dependency-free TypeScript Worker. On Workers
it adds one more backend, **workers-ai**: real Clef (`clef`, `clef-flash`,
`clef-2`, `clef-omni`) through the Worker's AI binding. Callers still need no
key; usage counts against the deploying account's Workers AI allowance
(10,000 free Neurons a day), so each IP is capped at 20 decisions a minute.
`"auto"` uses `clef-flash` there (set `CLEF_DEFAULT_MODEL` to change it).
The Worker bundles `registry/providers.json` at deploy time; set
`REGISTRY_URL` to have it refresh the registry live (see Discovery).

```bash
cd worker
wrangler deploy
wrangler secret put OPENROUTER_API_KEY   # optional: TYPESAFE_API_KEY, AIMLAPI_KEY
```

## Question types

| type | criteria | answer |
|---|---|---|
| `noul` | optional `{"true": "...", "false": "..."}` | `noul`: probability of yes (no `confidence`) |
| `choice` | required object `{option: description \| null}`, 1–255 keys | `choice`, `confidence`, `probabilities` |
| `score` | required array of 2–10 levels, lowest first | `score` (probability-weighted level), `confidence`, `legend`, `probabilities` |
| `box` | none (needs an image) | `box` `{top,bottom,left,right}`: Jev 1.14 only, so keyed backends only |

`instructions` and `criteria` carry all the meaning: as with Jev, question ids
are never shown to the model (the emulated backends see `q1`, `q2`, …).
`images` takes `data:image/...;base64,...` URLs; only keyed backends accept them.

## Providers

Providers come from **`registry/providers.json`**: data, not code. Each entry
names an endpoint, the dialect it speaks, its models and how it
authenticates, and the daily discovery workflow keeps the file current (see
below). Today's registry:

| Entry | Kind | Auth | Models |
|---|---|---|---|
| **zen-decisions** | native **Jev 1.13** | none | `jev-1.13-free` (found by discovery) |
| **ovh** | native Clef-flash | none | `clef-flash` (about 2 requests a minute) |
| **kilo** | emulated | none | free `:free` models on Kilo's gateway |
| **zen** | emulated | none (`Bearer public`) | `big-pickle`, `mimo-v2.5-free`, … |
| **ovh-chat** | emulated | none | `qwen3.6-35b-a3b`, `gpt-oss-120b`, … |
| **llm7** | emulated | none | `minimax-m2.7`, `gpt-oss`, … |
| groq, deepseek | emulated | `GROQ_API_KEY`, `DEEPSEEK_API_KEY` | used only when the env var is set |

Coded providers sit alongside the registry: **workers-ai** (real Clef through
the Worker's AI binding) and the keyed native classes `typesafe`, `openrouter`,
`cloudflare` and `aimlapi` (env keys or caller headers).

- **Native** entries run a real decision model, with real probabilities.
  Dialects: `jev` (`POST /decisions`, Jev shape), `jev-systemone`
  (`POST /systemone`), `openai-decisions` (`input` + a `questions` array of
  `predicate`/`choice`/`score`, as OVH speaks it).
- **Emulated** entries (`chat` dialect) ask a chat model to answer as JSON
  probabilities, normalised into the exact Jev answer shape and marked
  `"emulated": true`. The router asks for JSON mode where the endpoint
  supports it (dropped automatically when refused) and gives the model one
  repair turn if its reply does not parse. The probabilities are
  self-reported: good for routing and triage, not calibrated like Jev or Clef.

### The registry file

```json
{
  "name": "zen-decisions",
  "base_url": "https://opencode.ai/zen/v1",
  "dialect": "jev-systemone",
  "models": ["jev-1.13-free"],
  "smartness": 95,
  "auth": {"bearer": "public"},
  "headers": {"User-Agent": "opencode/1.2.31"},
  "status": "active",
  "source": "discovered"
}
```

- `dialect`: `jev` | `jev-systemone` | `openai-decisions` | `chat`.
- `auth`: `"none"`, `{"env": "VAR"}` (the entry is used only where that env
  var or Worker secret exists), or `{"bearer": "literal"}`. Credentials never
  go in `headers`.
- `status`: `active` and `busy` (alive but rate limited at the last check) are
  used; `disabled` and `candidate` are not.
- `smartness` 0–100 orders entries; `"pin_models": true` stops discovery from
  rewriting an entry's models.
- Adding a provider is one JSON object. `python -m free_decision_router.registry
  --validate` checks the file, and CI runs it on every push. At runtime an
  invalid entry is skipped, never fatal, and an unreadable file means an
  empty registry, not a crash.

## Discovery: keeping the registry alive

`scripts/discover.py`, run daily by `.github/workflows/discover.yml`:

1. **Re-verifies every registry entry.**
2. **Grows its own candidate list** from the [models.dev](https://models.dev)
   catalog, about 300 providers with base URLs and key env var names. New
   providers are saved to `registry/candidates.json` (`"source": "models.dev"`),
   so they stay even if the catalog goes away. If a known provider stops
   answering at its URL and the catalog lists a new one, discovery tries the
   new URL. If that works, it moves the candidate and any registry entries
   there.
3. **Scans every candidate in `registry/candidates.json`**, starting from these:
   OpenRouter, TypeSafe, AIML, Hugging Face, Groq, Cerebras, Together,
   DeepInfra, Fireworks, NVIDIA, Mistral, Upstage, Inception, DeepSeek,
   Moonshot, DashScope, Zhipu, SiliconFlow, MiniMax, StepFun, Volcengine,
   Qianfan, Hunyuan, Ollama Cloud and more. For each it lists `/models`,
   finds decision models (`jev`, `clef`, `decide`, `decision` in the id),
   probes them in every dialect, and probes the best free chat models for
   emulation.
4. **Lists open-weight decision models on Hugging Face** (report only).

**Quality gate:** nothing becomes active until it answers a sanity decision
correctly: a refund request must be a refund (noul > 0.6), go to `billing`,
and score as upset.

**Self-healing rules:**

| Event | Effect |
|---|---|
| Passes | `active`; failure streak cleared |
| 429 | `busy`: still used, never counted as a failure |
| Fails 5 runs in a row | `disabled` (never deleted); a later pass revives it |
| A chat model fails hard 3 runs in a row | dropped from that entry's models |
| New decision model verified | added as `<candidate>-decisions` |
| New free chat models verified | added as `<candidate>-chat`, or appended to the existing entry for that host |

**Commits and deploys:**
- The workflow commits only real changes (registry content, failure streaks),
  so a healthy day makes no commit. The report goes to the run summary.
- When the registry changed and a `CLOUDFLARE_API_TOKEN` secret exists, the
  workflow redeploys the Worker.
- Alternatively, set the Worker var `REGISTRY_URL` to the raw GitHub URL of
  `registry/providers.json`. The Worker then refreshes the registry every 10
  minutes without a redeploy, keeping the bundled copy if the fetch fails.

**Secrets:** each candidate names an optional secret (`auth_env`, e.g.
`NVIDIA_API_KEY`, `INCEPTION_API_KEY`, `AIMLAPI_KEY`). To use one, add it to
the repo's Actions secrets **and** add a line for it under the Discover step's
`env` in `.github/workflows/discover.yml`. The workflow passes secrets
explicitly, as an allowlist, never all at once. Discovery then verifies that
provider's models, and the key is only ever sent to that provider's base URL. The first run saw
decision models waiting for a key on AIML (`heygen/decision-1`,
`google/gemini-decision-1`), NVIDIA (`nemotron-3.5-decision-8b`,
`pplx-decider-v1.3`), Inception (`mercury-decide`) and Ollama Cloud
(`clef:27b`). Entries found with a secret are stored as `{"env": ...}`, so a
server without that key simply skips them.

```bash
python scripts/discover.py --dry-run          # report only
python scripts/discover.py --only zen,kilo    # a few candidates
python scripts/discover.py --no-scan          # just re-verify the registry
```

## Any provider: custom endpoints

A caller can point the router at any decision or OpenAI-compatible API,
including one the registry has never seen:

```bash
curl https://free-decision-router.gormeet711.workers.dev/v1/decisions \
  -H 'Content-Type: application/json' \
  -H 'X-Provider-Base-URL: https://api.some-new-lab.com/v1' \
  -H 'X-Provider-Key: sk-...' \
  -d '{"model": "custom", "state": "...", "questions": {...}}'
```

What the router does with it:
- **Lists models:** `GET {base}/models`.
- **Detects the dialect:** it tries native decisions (`jev` → `jev-systemone` →
  `openai-decisions`) when a decision model is listed, otherwise emulation over
  chat. It remembers what works for an hour.
- **Picks a model:** a decision model first; otherwise the strongest chat
  model, with free ones first when there is no key.
  `"model": "custom:<model-id>"` pins one, and `"jev"`/`"clef-2"`/… finds that
  family on the endpoint.
- **Reports the route:** the response's `free_decision_router.via` shows the
  base URL and dialect used.
- **Inspects without a decision:** `GET /v1/models` with the same headers shows
  the decision models, the best chat models and the detected dialect.
- **Overrides detection:** `X-Provider-Dialect: jev|jev-systemone|openai-decisions|chat`.

**Keys without a base URL:** keys whose prefix names one issuer are routed
there with no base URL. The prefixes are `sk-or-` (OpenRouter), `sk-ant-`,
`gsk_`, `xai-`, `hf_`, `AIza`, `pplx-`, `nvapi-` and `csk-`. Plain `sk-…` keys
are used by many providers, so the router asks for a base URL instead of
guessing. It never tries a key against several providers.

**Safety:**
- only https
- no private, loopback or `.local`/`.internal` hosts
- no credentials in the URL
- redirects are not followed, so the key cannot be carried elsewhere
- responses are capped at 4 MiB

## Model routing

- `"model": "auto"`: every enabled provider, best first. Caller keys and
  custom endpoints go first, then server keys, free Jev (`zen-decisions`),
  Workers AI Clef, OVH Clef-flash, and finally the emulated entries.
- `"model": "jev" | "jev-1.13" | "clef" | "clef-flash" | "clef-2" | "clef-omni"`:
  only providers serving that model family, then a fallback unless `strict`.
- `"model": "emulated"`: emulated entries only.
- `"model": "<entry>"` or `"<entry>:<model>"`: pin a provider, e.g.
  `kilo:poolside/laguna-s-2.1:free` or `custom:deepseek-chat`.
- A shared provider that returns 429 is skipped for 60 seconds.
- `GET /v1/models` and `GET /healthz` show what is enabled.

## Limits

- Every anonymous backend is a shared free pool: expect 429s. The router fails
  over across models within each entry, then across entries, and the response
  lists what failed in `free_decision_router.errors`.
- Anonymous routes are undocumented and can change. Discovery exists to catch
  that within a day.
- Emulated answers are only as good as the chat model behind them; replies
  that still do not parse after the repair turn count as a failure and the
  next model is tried.
