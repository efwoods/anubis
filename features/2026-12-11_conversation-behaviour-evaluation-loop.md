# Conversation-behaviour evaluation and improvement loop (Lex Fridman as the worked example)

## Context

The avatar's linguistic structure is already measured for free (28 style features, Mahalanobis distance, `style_features.py`). Nothing measures **behavioural choices across a thread** — what the person does next in a conversation — and the three stated problems are all cost problems: building the dataset (audio + diarizer), testing (whole simulated conversations, repeated for variance), and finding which part of the system prompt caused a choice.

What exists today (verified in code):

- `published_transcripts.py` parses a lexfridman.com transcript into speaker-labelled segments at zero cost, but only looks up one YouTube id at a time; no function enumerates episodes.
- `scripts/evaluate_avatar_against_transcripts.py` is **single-turn only**, on a new thread per question, with **no caching** — every run pays again.
- No conversation simulation, no prompt optimisation, no model-call cache anywhere in the repo.
- `build_system_prompt_text_for_estimation` (`nodes.py:2157`) builds the real system prompt from store reads with no model call, and `scripts/test_multifact_learning.py` already calls `init_model(...).ainvoke` outside the graph. `price_model_token_usage` (`billing/metering.py:970`) prices a call offline.
- The existing Lex Fridman avatar is unusable as a baseline: the stored reference clip is a guest's voice and only 9 examples pass the real-question filter (`features/diarization-and-transcript-evaluation-2026-11-17.md`).

Outcome: a repeatable, budget-capped loop — free dataset → cheap replay → behaviour metrics with confidence intervals → attribution to a prompt section → accepted or rejected prompt change — that runs unchanged on any person with speaker-labelled text.

## The five ideas that make the loop affordable

1. **The dataset costs nothing.** Enumerate every lexfridman.com transcript, parse, role-convert (Lex → `assistant`, everybody else → `user`). No audio, no diarizer, no model call.
2. **Teacher-forced next-turn replay instead of simulated conversations.** Sample a position in a held-out episode, give the model the *real* preceding turns, generate only Lex's next turn, compare with the turn Lex actually said. One call per data point, no simulated guest, no compounding drift. Free-running conversations (avatar drives, a model plays the guest) are kept as a small final check only.
3. **Behaviour becomes a cheap discrete label plus free numbers.** Free per turn: word count, question or statement, embedding similarity to the guest's last turn (topic continuity, local harrier model), embedding similarity to the real turn, the existing style distance. One cheap label: a **conversation act** from a fixed list (follow-up probe, new topic, challenge, personal anecdote, humour or sarcasm, reflection or summary, big philosophical question, clarification, backchannel, housekeeping). Labelled 20 turns per classification-model call; real turns are labelled once, ever.
4. **Every model call is content-addressed and cached; every run has a hard budget.** An unchanged prompt variant re-evaluates for $0. A dry run prints the projected cost before anything is spent.
5. **Variance is measured where it matters, not everywhere.** One sample on the wide set (200 contexts); K=5 samples only on a 30-context probe set. Prompt variants are compared **paired on the same contexts** with a bootstrap interval, after one A/A run fixes the noise floor, so a change is accepted only when the interval excludes zero.

## Phase 1 — Corpus (free)

- `src/anubis/utils/speech/published_transcripts.py`: add `list_lex_fridman_transcript_episodes()` (walk `div.guest` on the index page, plus the sitemap for transcripts the index omits such as `7Sk6lTLSZcA`), returning video id, guest, title, transcript address. Reuse `parse_lex_fridman_transcript_page`.
- New `src/anubis/utils/evaluation/conversation_corpus.py`: episode → merged role-converted turns (same merge rule as `_build_adapter_dialogue_document`, `helper_functions.py:793`); a **split manifest** by whole episode, time-ordered (oldest → train, middle → development, newest → test, so the test set also measures drift); context sampling stratified by turn position (opening, middle, closing).
- New `scripts/build_conversation_corpus.py` → `data/conversation_corpus/lex_fridman/{episodes/*.json, split_manifest.json}` with a polite fetch delay and on-disk page cache.
- Leakage guard: the evaluation refuses a test episode whose source is present in the avatar's store.

## Phase 2 — Replay harness, metrics, baseline

- New `src/anubis/utils/evaluation/evaluation_call_cache.py`: SQLite cache keyed on the hash of (model, system prompt, messages, sampling settings, sample index); a budget ledger using `price_model_token_usage` that stops the run at the cap.
- New `src/anubis/utils/evaluation/conversation_replay.py`: builds the prompt with `build_system_prompt_text_for_estimation` (latest guest turn as the retrieval query), appends the last N real turns as messages, calls `init_model`. Keeps the fixed/per-turn split so the provider's prompt cache applies. Accepts **section overrides** (drop or replace a named `=== … ===` section) — the hook attribution and optimisation both use.
- New `src/anubis/utils/evaluation/conversation_behaviour.py`: free features; the conversation-act schema and batched labelling prompt (explicit-naming rule applies); metrics — act agreement with the real turn, Jensen-Shannon divergence between real and generated act distributions conditioned on the guest's turn type, length-ratio and question-rate error, style distance via `extract_style_features` + `compute_mahalanobis_distance`; paired bootstrap; confusion matrix (real act → generated act). Two reference lines put the scores in context: a floor (most frequent act from the train transition table) and the unmodified base model with no avatar prompt.
- New `scripts/evaluate_conversation_behaviour.py` (`--assistant-id`, `--split`, `--contexts`, `--samples`, `--budget-usd` default 5, `--dry-run`, `--prompt-variant`) → `data/evaluations/<assistant_id>/<run_label>/` in the existing `report.md` / `summary.json` layout.
- **Avatar under test:** create a fresh Lex Fridman avatar in dev and ingest **train-split episodes only** by their YouTube addresses, so the published-transcript path fires and no diarizer is paid. The existing 2,828-row avatar is left untouched (deleting those rows is a separate decision for Evan).
- **Reference audio comes from the monologue videos (Evan, 2026-12-11).** Before any dialogue episode is ingested, upload the monologues `0m3hGZvD-0s`, `bCA54RIkpTo`, `7Sk6lTLSZcA` to the fresh avatar, first one first, so the first upload is promoted to the reference clip (`_diarize_promoted_reference_upload`, `process_media_graph/utils/nodes.py`). A monologue has one voice, so the dominant speaker is Lex and the guest-voice mistake of the old avatar cannot recur. The steps: confirm in code how the first upload is promoted and whether the published-transcript path skips promotion; upload; then verify the stored reference clip (one speaker, `identify_avatar_speaker_labels` verdict, listen to the clip) **before** the train-split dialogue uploads. Cost: one paid diarizer pass per monologue (about $0.006 a minute by the feature document's estimate); the dialogue episodes still cost no diarization. Monologue text also joins the train corpus as single-speaker turns.
- One-time fidelity check: 20 single-turn contexts through both the harness and `POST /message/{assistant_id}` (`evaluation=true`) to confirm the cheap harness ranks like the real deep-agent path.

Rough size of one evaluation: 200 + 30×5 = 350 reply calls and about 35 labelling calls; the dry run prints the price before it is spent.

## Phase 3 — Root cause and systematic improvement

- **Attribution by ablation, not by reading traces:** leave-one-section-out over the behaviour-relevant sections (STYLE, DIRECT QUOTES, ANALYZED TRAITS, PSYCHOLOGICAL PROFILE, IDENTITY, INSTRUCTIONS) on the probe set; the report lists each section's measured effect on each metric. The confusion matrix names the failure ("real: short follow-up; generated: long monologue").
- **New prompt lever, built without a model:** a per-avatar `conversation_behaviour_profile` derived from labelled train turns — act frequencies, what Lex does after each kind of guest turn, turn-length distribution, opening and closing rituals — stored at `(creator_id, assistant_id, "conversation_behaviour_profile")` key `current`, rendered as `=== HOW YOU CARRY A CONVERSATION ===` in `IDENTITY_SYSTEM_PROMPT_TEMPLATE` (key read inside the existing `asyncio.gather` in `_build_consciousness_system_message_update`), behind `CONVERSATION_BEHAVIOUR_PROFILE_ENABLED` (`context.py`, `.env`, `.env.dev`, `.env.example`).
- **Retrieval precision lever:** retrieve real exchanges by similarity of the *guest's* turn (`adapter_prompt` on the `quote` rows) so the few-shot examples show what Lex did in a similar moment, not what Lex said on a similar topic. Evaluated as a prompt variant before touching production retrieval.
- **Reflective optimisation loop (GEPA-style, in-house, small):** `scripts/optimize_conversation_prompt.py` — a stronger model reads the worst development failures plus the confusion matrix, proposes one edit to one instruction block, the edit is scored on a development minibatch (paired, cached), kept only when significant; the test split is scored once at the end. Hard `--budget-usd` and `--maximum-rounds`. Adopting the `gepa` package is deferred until the in-house loop shows the metric moves.

## Phase 4 — Continuous learning and drift

`scripts/watch_published_episodes.py` (run by cron on the dev machine; content subscriptions are personal-avatar only and refuse a public figure's channel): a new transcript is **evaluated first, then ingested** — every new episode is a free, never-seen test set, and the per-episode scores form the drift time series. Then the behaviour profile is re-derived. Model comparison uses the same cached contexts with `--model`.

## Phase 5 — Generalising (after Phase 3 shows a measured gain)

The corpus module accepts any speaker-labelled or single-speaker transcript; for a monologue such as the Nate Bargatze special the unit is "next segment given the previous segments", and the act list gains comic devices (sarcasm, self-deprecation, callback) so `conversation_subtleties` is measured, not just extracted. Not built in this pass.

## Tests

`tests/unit_tests/test_conversation_corpus.py`, `test_conversation_behaviour.py`, `test_evaluation_call_cache.py` (cache hit costs zero, budget cap stops the run, split has no episode in two sets, metrics on fixed fixtures). Run per the release flow: `.venv/bin/python -m pytest <files> -q -p no:cacheprovider`, then the full-suite comparison.

## Verification

1. `build_conversation_corpus.py` — episode count matches the index (about 124 plus sitemap finds); spot-check `Kbk9BiPhm7o` parses to 1,772 segments.
2. `evaluate_conversation_behaviour.py --dry-run` prints contexts and projected cost; a real run on 20 contexts stays under budget; an immediate rerun costs $0 (cache).
3. A/A run: the paired interval contains zero. Base model with no avatar prompt scores measurably worse than the avatar.
4. Phase 3: the profile section variant is accepted or rejected by the paired interval on development, then confirmed once on test.

## Order and stopping points

Phases 1–2 first, stopping at the baseline report: that report says whether behaviour is measurably off and where, which decides how much of Phase 3 is worth building. Nothing is merged to `test`/promoted until Evan has seen the baseline.
