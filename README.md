# LUMI Agent Contracts (v1.0)

These files define the exact JSON every LUMI agent receives and returns.
**Frozen at end of Day 2.** Change only by team agreement, through a PR approved by all 3 members,
and bump `version`.

## Files
| File | What it defines | Owner | Milestone |
|---|---|---|---|
| `envelope.json` | Request/response wrapper for every Orchestrator call, error codes, shared types (citation, chunk) | C | M1 |
| `retrieval.json` | Shared retrieval tool (internal, not called through the Orchestrator) | A | M1 |
| `chat.json` | RAG Chat agent (`agent: "chat"`) | A | M1 |
| `notes.json` | Notes Agent (`agent: "notes"`) | A | M1 (+ style in M2) |
| `quiz.json` | Quiz Agent (`agent: "quiz"`) | B | M1 (+ adaptive in M2) |
| `assessment.json` | Assessment Agent (`agent: "assess"`) | B | M2 |
| `personalization.json` | Personalization Agent (`agent: "personalize"`) | C | M2 |
| `learner_profile.json` | Learner profile shape (stored in Supabase `learner_profiles`) | B | M1 schema, M2 use |

## Rules
1. Every request to the Orchestrator uses the envelope. `payload` and `data` follow the agent's file.
2. Field names are `snake_case`. IDs are UUID strings. Dates are ISO 8601 (UTC).
3. Every answer, note, and question carries at least one `citation` (see `envelope.json`).
4. If the answer is not in the course materials, the agent returns `status: "refused"`, not a guess.
5. Quiz answers are **never** returned by the Quiz Agent. They are revealed only by the Assessment Agent after submission.
6. Fields marked `(optional)` may be omitted; every other field is required.
7. Fields marked `[M2]` are accepted from Day 1 but may be ignored until Milestone 2.
