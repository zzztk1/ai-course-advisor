# Project 1 Conversation Summary

## Product Direction

Project 1 is an AI course-advisor system for tutoring consultation. The target user is a parent who needs help choosing courses, understanding trial-class options, asking about pricing, or deciding whether to leave contact information for follow-up.

The project is not a generic customer-service bot. It is a vertical advisor with a clear business scope: answer course-related questions when knowledge is available, ask clarifying questions when user intent is vague, and route sensitive or low-confidence cases to follow-up.

## System Shape

The implementation combines four layers:

- LLM dialogue for natural Chinese consultation.
- RAG retrieval over tutoring-course knowledge files.
- Rule-based action fields such as intent, recommended action, fallback reason, and lead-capture hints.
- Voice input/output for turn-based spoken consultation.

This makes the system easier to inspect and evaluate than a single free-form chat endpoint.

## Implemented Capabilities

- FastAPI backend with health check, text chat, voice session, retrieval trace, and conversation metrics endpoints.
- React frontend for chat, voice interaction, feedback, and operations dashboard.
- ChromaDB retrieval with local persistent index support.
- SQLite conversation and retrieval logging.
- Prompt versions for base and aligned advisor behavior.
- Benchmark scripts for smoke tests, retrieval checks, latency checks, voice validation, and intent validation.
- Docker and docker-compose files for local delivery.

## Current Public Positioning

The public repository should present the project as a working AI consultation system:

- Product scenario: tutoring and course selection.
- Main value: faster first response, consistent consultation logic, retrievable knowledge grounding, and inspectable conversation metrics.
- Engineering value: separate backend/frontend, traceable RAG, versioned prompts, structured metrics, and local deployment path.

## Upload Hygiene

Before publishing, keep these local-only assets out of Git:

- `.env` and other real secret files.
- Conversation databases and Chroma persistent data.
- Runtime logs, temporary audio, generated reports, and local benchmark outputs.
- Old planning documents that are not needed for a clean project handoff.
