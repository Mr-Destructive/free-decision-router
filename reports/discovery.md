# Decision provider discovery

_Run: 2026-12-27 10:26 UTC · 73s_

**8 usable entries** (2 native decision, 6 emulated), 8 total.

## Changes

- kilo: models ['minimax/minimax-m3:free', 'google/gemma-4-26b-a4b-it:free', 'kilo-auto/small', 'poolside/laguna-s-2.1:free', 'nvidia/nemotron-3-super-120b-a12b:free', 'prime-intellect/intellect-4:free', 'liquid/lfm-3-1.7b:free'] -> ['kilo-auto/small', 'minimax/minimax-m3:free', 'google/gemma-4-26b-a4b-it:free', 'poolside/laguna-s-2.1:free', 'nvidia/nemotron-3-super-120b-a12b:free', 'prime-intellect/intellect-4:free', 'liquid/lfm-3-1.7b:free']
- kilo: added chat models ['~recursive/flint-latest:free']
- new candidate evroc (https://models.think.evroc.com/v1) from models.dev
- new candidate cline-pass (https://api.cline.bot/api/v1) from models.dev
- new candidate paraloncloud (https://paraloncloud.com/v1) from models.dev
- new candidate hostinger-router (https://router.hostinger.com/v1) from models.dev
- new candidate inferall (https://api.inferall.ai/v1) from models.dev
- new candidate qiniu-ai (https://api.qnaigc.com/v1) from models.dev
- new candidate munito (https://api.munito.ai/inference/v1) from models.dev
- new candidate kimi-code-plan-global (https://api.kimi.ai/coding/v1) from models.dev
- new candidate above (https://api.above.dev/v1) from models.dev
- new candidate zai-coding-plan (https://api.z.ai/api/coding/paas/v4) from models.dev
- new candidate gisoo (https://gisoo.pro/api/v1) from models.dev
- new candidate minimax-cn-coding-plan (https://api.minimax.cn/anthropic/v1) from models.dev
- new candidate zenmux (https://zenmux.ai/api/v1) from models.dev
- new candidate zhipuai-coding-plan (https://open.bigmodel.cn/api/coding/paas/v4) from models.dev
- new candidate aipg (https://api.aipowergrid.io/v1) from models.dev
- new candidate nova (https://api.nova.amazon.com/v1) from models.dev
- new candidate modelis (https://modelishub.com/v1) from models.dev
- new candidate powerspring (https://api.powerspring.eu/v1) from models.dev
- new candidate model-oracle-ai (https://api.modeloracle.com/api/v1) from models.dev
- new candidate llmgateway (https://api.llmgateway.io/v1) from models.dev
- ... and 255 more new candidates

## Registry health

| Entry | Dialect | Status | Verified models | Last error |
|---|---|---|---|---|
| ovh | openai-decisions | busy | — | clef-flash: ovh is rate limited (429) |
| kilo | chat | active | kilo-auto/small |  |
| zen | chat | busy | — | big-pickle: zen is rate limited (429) |
| ovh-chat | chat | busy | — | qwen3.6-35b-a3b: ovh-chat is rate limited (429) |
| llm7 | chat | busy | — | minimax-m2.7: llm7 HTTP 400: {"error":{"message":"Model 'minimax-m2.7' is currently unavailable.","type":"inva |
| groq | chat | active | no GROQ_API_KEY secret |  |
| deepseek | chat | active | no DEEPSEEK_API_KEY secret |  |
| zen-decisions | jev-systemone | active | jev-1.13-free |  |

## Decision models seen

- **zen**: verified jev-1.13-free (jev-systemone)
- openrouter: typesafe/jev-router (set `OPENROUTER_API_KEY` to verify)
- aimlapi: heygen/decision-1, heygen/decision-1-turbo, google/gemini-decision-1, typesafe/jev, typesafe/jev-1.14, typesafe/jev-router, typesafe/jev-router, typesafe/jev-router … (set `AIMLAPI_KEY` to verify)
- kilo: typesafe/jev-router (did not pass)
- ovh: clef-flash (busy)
- llm7: jev-latest (did not pass)
- nvidia: nvidia/nemotron-3.5-decision-8b, perplexity-ai/pplx-decider-v1.3 (set `NVIDIA_API_KEY` to verify)
- inception: mercury-decide (set `INCEPTION_API_KEY` to verify)
- ollama-cloud: clef-2:35b-a3b, clef:27b (set `OLLAMA_API_KEY` to verify)
- cline-pass: typesafe/jev-router (set `CLINE_API_KEY` to verify)
- hostinger-router: jev-1.13, jev-1.14, jev-latest, microsoft-decision-1, microsoft-decision-1-us, microsoft-decision-1.1 (set `HOSTINGER_ROUTER_API_KEY` to verify)
- munito: perplexity-ai/pplx-decider-v1.3 (set `MUNITO_API_KEY` to verify)
- zenmux: cloudflare/clef-2, cloudflare/clef-omni, cloudflare/clef-flash, cloudflare/clef (set `ZENMUX_API_KEY` to verify)
- llmgateway: gpt-6-luna-decisions, gemini-decision-2, gemini-decision-1, guardian-1-decider, guardian-decider-latest, microsoft-decision-1, nemotron-3.5-decision-8b, jev-1.16.0 … (set `LLMGATEWAY_API_KEY` to verify)
- zerogpu: gliner2.5-decide-v1, zlm-v1-tool-decisions (set `ZEROGPU_API_KEY` to verify)
- trustedrouter: decisionmodelsio/s1-fast, decisionmodelsio/s1-pro, decisionmodelsio/s1-fast-2, decisionmodelsio/s1-pro-3, decisionmodelsio-eu/s1-fast, decisionmodelsio-eu/s1-pro, decisionmodelsio-eu/s1-fast-2, decisionmodelsio-eu/s1-pro-3 … (set `TRUSTEDROUTER_API_KEY` to verify)
- ofox: typesafe/jev-latest (set `OFOX_API_KEY` to verify)
- vultr: clef, clef-2, clef-flash, clef-omni, pplx-decider-v1.3 (set `VULTR_API_KEY` to verify)
- fastrouter: google/gemini-decision-2, cloudflare/clef, google/gemini-decision-1, perplexity/pplx-decider-v1.2, typesafe/jev-1.13.0, typesafe/jev-1.14.0, typesafe/jev-1.16.0, typesafe/jev-latest (set `FASTROUTER_API_KEY` to verify)
- abacus: jev-latest, gemini-decision-1 (set `ABACUS_API_KEY` to verify)
- requesty: typesafe/jev-1.16.0, melious/clef-flash, typesafe/jev-1.14.0, azure/decision-1, azure/decision-1@francecentral, azure/decision-1@swedencentral, sference/clef, cloudflare/clef-flash … (set `REQUESTY_API_KEY` to verify)
- llmtr: llmtr/leyla-typed-decisions, google/gemini-decision-2, google/gemini-decision-1, perplexity/pplx-decider-v1.3, perplexity/pplx-decider-flash-v1.3, perplexity/pplx-decider-v1.1-27b, perplexity/pplx-decider-v1-27b, upstage/solar-decide … (set `LLMTR_API_KEY` to verify)
- tokenlab: jev-1.13, jev-1.14 (set `TOKENLAB_API_KEY` to verify)
- meragpt: decider-1 (set `MERAGPT_API_KEY` to verify)
- orcarouter: typesafe/jev-1.13, typesafe/jev-1.14 (set `ORCAROUTER_API_KEY` to verify)
- opencode-go: jev-1.14, gemini-decision-1, gpt-6-luna-decision, gemini-decision-2, jev-1.16 (set `OPENCODE_API_KEY` to verify)
- berget: Cloudflare/clef-flash (set `BERGET_API_KEY` to verify)
- unorouter: jev-1.14, jev-1.13 (set `UNOROUTER_API_KEY` to verify)
- melious: clef, clef-flash (set `MELIOUS_API_KEY` to verify)
- impossibl: openai/gpt-6-luna-decisions, google/gemini-decision-1, google/gemini-decision-2, perplexity/pplx-decider-v1.3, perplexity/pplx-decider-flash-v1.3, perplexity/pplx-decider-v1.2, perplexity/pplx-decider-flash-v1.2, microsoft/microsoft-decision-1.1 … (set `IMPOSSIBL_API_KEY` to verify)
- nodecode: nodecode-decide-v1 (set `NODECODE_API_KEY` to verify)
- regolo-ai: clef-flash (set `REGOLO_API_KEY` to verify)
- pioneer: fastino/GLiNER-2.5-Decide (set `PIONEER_API_KEY` to verify)
- moark: qwen-audio-3.1-jev, AutoTrust-JEV-27B-v1.1, Intern-Decision-4B, NeoHorse-Jev-4B, DiffusionGemma-26B-A4B-it-Jev, SemIf-OpenJev-4B, APUS-OpenJev-v1-9B, APUS-OpenJev-v1-4B (set `MOARK_API_KEY` to verify)
- keln: cloudflare/clef, typesafe/jev-1.14 (set `KELN_API_KEY` to verify)
- opencode: jev-1.13-free, jev-1.13, gemini-decision-1, gpt-6-luna-decision, jev-1.14, gemini-decision-2, jev-1.16 (set `OPENCODE_API_KEY` to verify)
- sarvam: clef (set `SARVAM_API_KEY` to verify)
- prime: cloudflare/clef, cloudflare/clef-flash, typesafe-ai/jev, nvidia/nemotron-3.5-decision-8b (set `PRIME_API_KEY` to verify)
- neuralwatt: nw-decision (set `NEURALWATT_API_KEY` to verify)
- obscurify: cloudflare/clef, cloudflare/clef-2, cloudflare/clef-flash, cloudflare/clef-omni, google/gemini-decision-1, google/gemini-decision-2, heygen/heygen-decision-1, heygen/heygen-decision-1-turbo … (set `OBSCURIFY_API_KEY` to verify)
- tinfoil: decision-large, decision-medium, decision-small (set `TINFOIL_API_KEY` to verify)
- munito-eu: perplexity-ai/pplx-decider-v1.3 (set `MUNITO_API_KEY` to verify)
- concentrate: gpt-6-luna-decisions, gemini-decision-1, jev-1.13.0, jev-1.14.0, jev-1.16.0, clef, clef-flash, clef-2 … (set `CONCENTRATE_API_KEY` to verify)
- nearai: typesafe/jev-1.13 (set `NEARAI_API_KEY` to verify)
- liquid: aplomb-1-decision (set `LIQUID_API_KEY` to verify)

## Candidates (314 scanned)

| Candidate | Key used | Result |
|---|---|---|
| openrouter | no | 0 native, 0 chat verified of 496 models |
| aimlapi | no | 0 native, 0 chat verified of 1511 models |
| kilo | no | 0 native, 3 chat verified of 486 models |
| ovh | no | 0 native, 0 chat verified of 33 models |
| llm7 | no | 0 native, 0 chat verified of 81 models |
| zen | no | 1 native, 0 chat verified of 145 models |
| nvidia | no | 0 native, 0 chat verified of 33 models |
| inception | no | 0 native, 0 chat verified of 4 models |
| ollama-cloud | no | 0 native, 0 chat verified of 30 models |
| cline-pass | no | 0 native, 0 chat verified of 383 models |
| hostinger-router | no | 0 native, 0 chat verified of 198 models |
| munito | no | 0 native, 0 chat verified of 11 models |
| zenmux | no | 0 native, 0 chat verified of 243 models |
| llmgateway | no | 0 native, 0 chat verified of 412 models |
| zerogpu | no | 0 native, 0 chat verified of 38 models |
| trustedrouter | no | 0 native, 0 chat verified of 1044 models |
| ofox | no | 0 native, 0 chat verified of 154 models |
| vultr | no | 0 native, 0 chat verified of 48 models |
| fastrouter | no | 0 native, 0 chat verified of 318 models |
| abacus | no | 0 native, 0 chat verified of 142 models |
| requesty | no | 0 native, 0 chat verified of 839 models |
| llmtr | no | 0 native, 0 chat verified of 441 models |
| tokenlab | no | 0 native, 0 chat verified of 347 models |
| meragpt | no | 0 native, 0 chat verified of 4 models |
| orcarouter | no | 0 native, 0 chat verified of 220 models |
| opencode-go | no | 0 native, 0 chat verified of 42 models |
| berget | no | 0 native, 0 chat verified of 15 models |
| unorouter | no | 0 native, 0 chat verified of 234 models |
| melious | no | 0 native, 0 chat verified of 41 models |
| impossibl | no | 0 native, 0 chat verified of 226 models |
| nodecode | no | 0 native, 0 chat verified of 3 models |
| regolo-ai | no | 0 native, 0 chat verified of 17 models |
| pioneer | no | 0 native, 0 chat verified of 7 models |
| moark | no | 0 native, 0 chat verified of 180 models |
| keln | no | 0 native, 0 chat verified of 20 models |
| opencode | no | 0 native, 0 chat verified of 145 models |
| sarvam | no | 0 native, 0 chat verified of 14 models |
| prime | no | 0 native, 0 chat verified of 132 models |
| neuralwatt | no | 0 native, 0 chat verified of 27 models |
| obscurify | no | 0 native, 0 chat verified of 562 models |
| tinfoil | no | 0 native, 0 chat verified of 22 models |
| munito-eu | no | 0 native, 0 chat verified of 11 models |
| concentrate | no | 0 native, 0 chat verified of 267 models |
| nearai | no | 0 native, 0 chat verified of 65 models |
| liquid | no | 0 native, 0 chat verified of 743 models |

**Need a key (239)**, add the secret to scan them: typesafe (`TYPESAFE_API_KEY`), huggingface (`HF_TOKEN`), groq (`GROQ_API_KEY`), cerebras (`CEREBRAS_API_KEY`), sambanova (`SAMBANOVA_API_KEY`), together (`TOGETHER_API_KEY`), deepinfra (`DEEPINFRA_API_KEY`), fireworks (`FIREWORKS_API_KEY`), novita (`NOVITA_API_KEY`), hyperbolic (`HYPERBOLIC_API_KEY`), nebius (`NEBIUS_API_KEY`), chutes (`CHUTES_API_KEY`), mistral (`MISTRAL_API_KEY`), cohere (`COHERE_API_KEY`), upstage (`UPSTAGE_API_KEY`), xai (`XAI_API_KEY`), deepseek (`DEEPSEEK_API_KEY`), moonshot (`MOONSHOT_API_KEY`), dashscope (`DASHSCOPE_API_KEY`), zhipu (`ZHIPU_API_KEY`), siliconflow (`SILICONFLOW_API_KEY`), siliconflow-cn (`SILICONFLOW_API_KEY`), minimax (`MINIMAX_API_KEY`), stepfun (`STEPFUN_API_KEY`), volcengine (`ARK_API_KEY`), qianfan (`QIANFAN_API_KEY`), hunyuan (`HUNYUAN_API_KEY`), aihubmix (`AIHUBMIX_API_KEY`), evroc (`EVROC_API_KEY`), paraloncloud (`PARALONCLOUD_API_KEY`), inferall (`INFERALL_API_KEY`), qiniu-ai (`QINIU_API_KEY`), kimi-code-plan-global (`KIMI_API_KEY`), above (`ABOVE_API_KEY`), zai-coding-plan (`ZHIPU_API_KEY`), gisoo (`GISOO_API_KEY`), minimax-cn-coding-plan (`MINIMAX_API_KEY`), zhipuai-coding-plan (`ZHIPU_API_KEY`), aipg (`AIPG_API_KEY`), modelis (`MODELIS_API_KEY`), powerspring (`POWERSPRING_API_KEY`), model-oracle-ai (`MODEL_ORACLE_API_KEY`), isoquant (`ISOQUANT_API_KEY`), gnani (`GNANI_API_KEY`), jalapeno (`JALAPENO_API_KEY`), graphn (`GRAPHN_API_KEY`), hubris (`HUBRIS_API_KEY`), steadyrouter (`STEADYROUTER_API_KEY`), saygm (`SAYGM_API_KEY`), anonrouter (`ANONROUTER_API_KEY`), uplinkswitch (`UPLINKSWITCH_API_KEY`), lyceum (`LYCEUM_API_KEY`), arcee (`ARCEE_API_KEY`), stepfun-ai-step-plan (`STEPFUN_API_KEY`), inference-coop (`INFERENCE_COOP_API_KEY`), tencent-coding-plan (`TENCENT_CODING_PLAN_API_KEY`), infer (`INFER_API_KEY`), xiaomi (`XIAOMI_API_KEY`), humain (`HUMAIN_API_KEY`), outerlabs (`OUTERLABS_API_KEY`), aiand (`AIAND_API_KEY`), nan (`NAN_API_KEY`), cloudferro-sherlock (`CLOUDFERRO_SHERLOCK_API_KEY`), lucidquery (`LUCIDQUERY_API_KEY`), openreason (`OPENREASON_API_KEY`), gmicloud (`GMICLOUD_API_KEY`), tensorx (`TENSORX_API_KEY`), opper (`OPPER_API_KEY`), teamorouter (`TEAMOROUTER_API_KEY`), scaleway (`SCALEWAY_API_KEY`), aixy (`AIXY_API_KEY`), moonshotai-cn (`MOONSHOT_API_KEY`), wafer-ai (`WAFER_API_KEY`), aistupidlevel (`AISTUPIDLEVEL_API_KEY`), crossmodel (`CROSSMODEL_API_KEY`), boundless (`BOUNDLESS_API_KEY`), greenpt (`GREENPT_API_KEY`), bailing (`BAILING_API_TOKEN`), tokenwatt (`TOKENWATT_API_KEY`), toapis (`TOAPIS_API_KEY`), phase (`PHASE_API_KEY`), moneo (`MONEO_API_KEY`), tencent-token-plan-intl (`TENCENT_TOKEN_PLAN_API_KEY`), ezkielyna (`EZKIELYNA_API_KEY`), iteracompute (`ITERACOMPUTE_API_KEY`), morph (`MORPH_API_KEY`), helicone (`HELICONE_API_KEY`), rayline (`RAYLINE_API_KEY`), augure (`AUGURE_API_KEY`), wallaby (`WALLABY_API_KEY`), nokeep (`NOKEEP_API_KEY`), kitani (`KITANI_API_KEY`), xiaomi-token-plan-sgp (`XIAOMI_API_KEY`), stepping-stone (`STONEY_API_KEY`), synthorai (`SYNTHORAI_API_KEY`), perplexity-agent (`PERPLEXITY_API_KEY`), pendra (`PENDRA_API_KEY`), merge-gateway (`MERGE_GATEWAY_API_KEY`), umans-ai-coding-plan (`UMANS_AI_CODING_PLAN_API_KEY`), trustedtokens (`TRUSTEDTOKENS_API_KEY`), commandcode (`CMD_API_KEY`), subq (`SUBQ_API_KEY`), adaption (`ADAPTION_API_KEY`), routing-run (`ROUTING_RUN_API_KEY`), auriko (`AURIKO_API_KEY`), watt (`WATT_API_KEY`), aki-io (`AKI_IO_API_KEY`), fiftyx (`FIFTYX_API_KEY`), adzuki (`ADZUKI_API_KEY`), xxapi (`XXAPI_API_KEY`), primalabs (`PRIMALABS_API_KEY`), reflection (`REFLECTION_API_KEY`), claudinio (`CLAUDINIO_API_KEY`), teapot-router (`TEAPOT_ROUTER_API_KEY`), proxystacks (`RELAY_API_KEY`), engy (`ENGY_API_KEY`), minimax-coding-plan (`MINIMAX_API_KEY`), verda (`VERDA_INFERENCE_API_KEY`), cheapllm (`CHEAPLLM_API_KEY`), alibaba-coding-plan-cn (`ALIBABA_CODING_PLAN_API_KEY`), modular (`MODULAR_API_KEY`), sandbase (`SANDBASE_API_KEY`), subconscious (`SUBCONSCIOUS_API_KEY`), poolside (`POOLSIDE_API_KEY`), nano-gpt (`NANO_GPT_API_KEY`), entrim (`ENTRIM_API_KEY`), tokenharbor (`TOKENHARBOR_API_KEY`), xiaomi-token-plan-ams (`XIAOMI_API_KEY`), xpersona (`XPERSONA_API_KEY`), lowrouter (`LOWROUTER_API_KEY`), coralbricks (`CORAL_API_KEY`), frogbot (`FROGBOT_API_KEY`), alibaba-token-plan-cn (`ALIBABA_TOKEN_PLAN_API_KEY`), blueclaw (`BLUECLAW_API_KEY`), sagg (`SAGG_API_KEY`), vancine (`VANCINE_API_KEY`), unrestricted (`UNRESTRICTED_API_KEY`), mixlayer (`MIXLAYER_API_KEY`), tokenrouter (`TOKENROUTER_API_KEY`), cortecs (`CORTECS_API_KEY`), scx-ai (`SCX_API_KEY`), abliteration-ai (`ABLIT_KEY`), korouter (`KOROUTER_API_KEY`), the-grid-ai (`THEGRID_API_KEY`), superbot-gg (`SUPERBOT_API_KEY`), ebcloud (`EBCLOUD_API_KEY`), stepfun-ai (`STEPFUN_API_KEY`), kimchi (`KIMCHI_API_KEY`), alibaba-cn (`DASHSCOPE_API_KEY`), stepfun-step-plan (`STEPFUN_API_KEY`), inco (`INCO_API_KEY`), kunavo (`KUNAVO_API_KEY`), bothub (`BOTHUB_API_KEY`), hetzner (`HETZNER_API_KEY`), pareto (`PARETO_API_KEY`), byteplus (`BYTEPLUS_API_KEY`), lithosai (`LITHOSAI_API_KEY`), inferris (`INFERRIS_API_KEY`), ai-router (`AI_ROUTER_API_KEY`), sakana (`SAKANA_API_KEY`), agentrouter (`AGENTROUTER_API_KEY`), standardcompute (`STANDARDCOMPUTE_API_KEY`), novita-ai (`NOVITA_API_KEY`), zeldoc (`ZELDOC_API_KEY`), sokkan (`SOKKAN_API_KEY`), cheapest-token (`CHEAPEST_TOKEN_API_KEY`), jzstoken (`JZSTOKEN_API_KEY`), refuseless (`REFUSELESS_API_KEY`), zai (`ZHIPU_API_KEY`), sparrowcodes (`SPARROWCODES_API_KEY`), phala (`PHALA_AI_API_KEY`), zenifra (`ZENIFRA_AI_API_KEY`), wandb (`WANDB_API_KEY`), inferx (`INFERX_API_KEY`), oathbreaker (`OATHBREAKER_API_KEY`), fortytwo (`FORTYTWO_API_KEY`), jiekou (`JIEKOU_API_KEY`), wally (`WALLY_API_KEY`), agnes (`AGNES_API_KEY`), runcrate (`RUNCRATE_API_KEY`), stackit (`STACKIT_API_KEY`), dinference (`DINFERENCE_API_KEY`), zro (`ZRO_API_KEY`), tencent-token-plan (`TENCENT_TOKEN_PLAN_API_KEY`), xiaomi-token-plan-cn (`XIAOMI_API_KEY`), anyapi (`ANYAPI_API_KEY`), aigrow (`AIGROW_API_KEY`), therouter (`THEROUTER_API_KEY`), kimi-code-plan-cn (`KIMI_API_KEY`), sensenova (`SENSENOVA_API_KEY`), ambient (`AMBIENT_API_KEY`), tokengo (`TOKENGO_API_KEY`), inferenceapis (`INFERENCEAPIS_API_KEY`), apiko (`APIKO_API_KEY`), tenstorrent (`TENSTORRENT_API_KEY`), unbiased (`UNBIASED_API_KEY`), doubleword (`DOUBLEWORD_API_KEY`), kosmik (`KOSMIK_API_KEY`), digitalocean (`DIGITALOCEAN_ACCESS_TOKEN`), joingonka (`JOINGONKA_API_KEY`), volcengine-coding-plan (`ARK_CODING_PLAN_API_KEY`), hyper (`HYPER_API_KEY`), uncensuredai (`UNCENSURED_API_KEY`), abliteratedllm (`ABLITERATEDLLM_API_KEY`), vivgrid (`VIVGRID_API_KEY`), ruapi (`RUAPI_API_KEY`), hopper (`HOPPER_API_KEY`), crusoe (`CRUSOE_API_KEY`), meta (`META_MODEL_API_KEY`), inceptron (`INCEPTRON_API_KEY`), empiriolabs (`EMPIRIOLABS_API_KEY`), amd (`AMD_API_KEY`), amd-tokenlab (`AMD_TOKENLAB_API_KEY`), dothoosh (`DOTHOOSH_API_KEY`), bumo (`BUMO_API_KEY`), freemodel (`FREEMODEL_API_KEY`), tokenify (`TOKENIFY_API_KEY`), 302ai, synthetic (`SYNTHETIC_API_KEY`), hpc-ai (`HPC_AI_API_KEY`), modelscope (`MODELSCOPE_API_KEY`), bee (`BEE_API_KEY`), cheapaimodel (`CHEAPAIMODEL_API_KEY`), baseten (`BASETEN_API_KEY`), klavo (`KLAVO_API_KEY`), inference (`INFERENCE_API_KEY`), logits (`LOGITS_API_KEY`), alibaba-token-plan (`ALIBABA_TOKEN_PLAN_API_KEY`), qihang-ai (`QIHANG_API_KEY`), modal (`MODAL_PROXY_TOKEN`), respan (`RESPAN_API_KEY`), alibaba-coding-plan (`ALIBABA_CODING_PLAN_API_KEY`), meganova (`MEGANOVA_API_KEY`), kenari (`KENARI_API_KEY`), longcat (`LONGCAT_API_KEY`), klokintegration (`KLOKINTEGRATION_API_KEY`), cloudcode (`CLOUDCODE_API_KEY`), tencent-tokenhub (`TENCENT_TOKENHUB_API_KEY`), io-net (`IOINTELLIGENCE_API_KEY`)

**Unreachable (23):** perplexity (custom HTTP 404: ), lingyi (custom HTTP 410: {"error":{"code":"model_ser), nova (custom HTTP 500: <html><head>
<title>Amazon<), drun (custom request failed: ConnectError('')), kuae-cloud-coding-plan (custom HTTP 404: 404 page not found), oci (custom HTTP 404: Path doesn't map to a regis), ainetcafe (custom request failed: ConnectTimeout('')), infersia (custom request failed: ReadTimeout('')), runinfra (custom HTTP 404: ), neosmith (custom request failed: ConnectError('[Errno ), cedarllm (custom HTTP 530: <!doctype html>
<!--[if lt ), huawei-maas (custom HTTP 400: {"error":{"code":"ModelArts), autarcho (custom request failed: ConnectError('[Errno ), frequency (custom request failed: ConnectError('All con), infomaniak (custom HTTP 404: {"result":"error","error":{), edenai (custom response too large), scnet-token-plan (custom HTTP 400: {"error":{"message":"Author), daoxe (custom HTTP 525: <!DOCTYPE html>
<!--[if lt ), snowflake-cortex (custom request failed: ConnectError('[Errno ), cloudflare-workers-ai (custom HTTP 405: {"result":null,"success":fa), github-copilot (custom HTTP 400: bad request: missing requir), databricks (custom request failed: ConnectError('[Errno ), thinkingmachines (custom HTTP 404: {"detail":"Not Found"})

7 more answered but had nothing usable without a key.

## Open-weight decision models on Hugging Face

Not callable until someone hosts them; listed so new releases are noticed.

- [ggml-org-dev/tiny-clef-for-testing-GGUF](https://huggingface.co/ggml-org-dev/tiny-clef-for-testing-GGUF)
- [ggml-org/Clef-Flash-GGUF](https://huggingface.co/ggml-org/Clef-Flash-GGUF)
- [ggml-org/Clef-GGUF](https://huggingface.co/ggml-org/Clef-GGUF)
- [ggml-org/Clef-2-GGUF](https://huggingface.co/ggml-org/Clef-2-GGUF)
- [Cloudflare/clef](https://huggingface.co/Cloudflare/clef)
- [Cloudflare/clef-flash](https://huggingface.co/Cloudflare/clef-flash)
- [netprojects/Clef-2-GGUF](https://huggingface.co/netprojects/Clef-2-GGUF)
- [bartowski/Cloudflare_clef-flash-GGUF](https://huggingface.co/bartowski/Cloudflare_clef-flash-GGUF)
- [ggml-org-dev/tiny-clef-omni-for-testing-GGUF](https://huggingface.co/ggml-org-dev/tiny-clef-omni-for-testing-GGUF)
- [Cloudflare/clef-omni](https://huggingface.co/Cloudflare/clef-omni)
- [NANI-Nithin/clef-flash-GGUF](https://huggingface.co/NANI-Nithin/clef-flash-GGUF)
- [bartowski/Cloudflare_clef-GGUF](https://huggingface.co/bartowski/Cloudflare_clef-GGUF)
- [py-model/clef-2-GGUF](https://huggingface.co/py-model/clef-2-GGUF)
- [Xylolabs/clef-2-GGUF](https://huggingface.co/Xylolabs/clef-2-GGUF)
- [Cloudflare/clef-2](https://huggingface.co/Cloudflare/clef-2)
- [Level5Tech/clef-GGUF](https://huggingface.co/Level5Tech/clef-GGUF)
- [Xylolabs/clef-2-GSQ-RCO-GGUF](https://huggingface.co/Xylolabs/clef-2-GSQ-RCO-GGUF)
- [PollardWeights/clef-omni-Pollard](https://huggingface.co/PollardWeights/clef-omni-Pollard)
- [prithivMLmods/clef-flash-GGUF](https://huggingface.co/prithivMLmods/clef-flash-GGUF)
- [Pitaya1219/Clef-Flash-GGUF](https://huggingface.co/Pitaya1219/Clef-Flash-GGUF)
- [openbmb/MiniCPM-OCR-Jev](https://huggingface.co/openbmb/MiniCPM-OCR-Jev)
- [openbmb/MiniCPM-OCR-Jev-AWQ](https://huggingface.co/openbmb/MiniCPM-OCR-Jev-AWQ)
- [ggml-org-dev/tiny-MiniCPM-OCR-Jev-for-testing-GGUF](https://huggingface.co/ggml-org-dev/tiny-MiniCPM-OCR-Jev-for-testing-GGUF)
- [openbmb/MiniCPM-OCR-Jev-gguf](https://huggingface.co/openbmb/MiniCPM-OCR-Jev-gguf)
- [Atlas3D/JEV-27B-VL-GGUF](https://huggingface.co/Atlas3D/JEV-27B-VL-GGUF)
- [openbmb/MiniCPM-OCR-Jev-GPTQ](https://huggingface.co/openbmb/MiniCPM-OCR-Jev-GPTQ)
- [alibiserikbay/JevK5-GGUF](https://huggingface.co/alibiserikbay/JevK5-GGUF)
- [mradermacher/JEV-27B-VL-Uncensored-GGUF](https://huggingface.co/mradermacher/JEV-27B-VL-Uncensored-GGUF)
- [Meshwa/Jeveration-GGUF](https://huggingface.co/Meshwa/Jeveration-GGUF)
- [mradermacher/Solar-JEV-27B-GGUF](https://huggingface.co/mradermacher/Solar-JEV-27B-GGUF)
