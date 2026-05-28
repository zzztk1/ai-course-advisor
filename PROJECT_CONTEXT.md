# PROJECT_CONTEXT

## Goal

Real-time education consultation service with text chat, voice workflow, and RAG-backed course guidance.

## Current state

- Main backend and frontend are already wired together.
- The project now uses StepFun `Step Plan` for text requests.
- The active runtime env is in `.env`.
- The service is treated as a deliverable demo plus validation-friendly engineering project.

## Key runtime facts

- Text provider route: `STEPFUN_API_BASE=https://api.stepfun.com/step_plan/v1`
- Text model: `STEPFUN_MODEL=step-3.5-flash`
- Important backend area: `src/app`
- Important frontend area: `frontend/src`

## Key files

- `README.md`
- `.env`
- `src/app/rag.py`
- `src/app/api.py`
- `frontend/src/api.ts`

## Commands

- Backend install: `pip install -r requirements.txt`
- Frontend install: `cd frontend && npm install`
- Backend run: `py -m uvicorn src.app.api:app --host 127.0.0.1 --port 8000`
- Frontend run: `cd frontend && npm run dev`

## Constraints

- Keep the existing StepFun integration intact.
- Do not silently switch providers or billing routes.
- Prefer minimal changes that preserve the current delivery structure.

## Handoff rule

Always read `HANDOFF.md` before continuing work on this project.
