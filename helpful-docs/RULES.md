# Helpful Docs Rules

## Purpose

This `helpful-docs/` directory is a working knowledge base for this repo.

Its job is to give fast, practical understanding of the tools and systems we are actually using, especially when a full docs site or API reference would be too slow to scan.

These notes should optimize for:

- quick conceptual understanding
- accurate mental models
- code snippets that match the current repo
- schemas of the important objects and data structures
- function options and tradeoffs worth noticing
- end-to-end pipeline explanations
- short "what matters in practice" guidance

## What Goes Here

Good docs for this directory:

- explain one tool, subsystem, or pipeline at a time
- are written for future implementation work, not for marketing or tutorials
- connect abstract concepts to the exact code paths in this repo
- show how data changes shape as it moves through the system
- call out defaults, hidden behavior, and footguns

Bad docs for this directory:

- generic summaries that could apply to any project
- long prose with no examples
- copied vendor docs
- explanation without showing the actual objects involved
- code without explaining why the shape matters

## Preferred Structure For Each Note

Each markdown note should usually include:

1. What this thing is
2. Why it matters in this repo
3. The core objects or abstractions
4. The pipeline from input to output
5. Important options, defaults, and tradeoffs
6. Minimal code snippets
7. Common mistakes or gotchas
8. Source links, with version assumptions if relevant

## How Agents Can Help Most

When adding or updating docs here, agents should:

- read the local code first so the note matches the repo
- prefer concise explanations over exhaustive coverage
- explain the mental model before listing API details
- include small schemas or object-shape sketches whenever there are important classes
- include code snippets that are close to copy-pasteable
- highlight the options that change behavior, not every possible argument
- state assumptions clearly when library behavior may vary by version
- use official docs or primary sources when verifying library behavior
- avoid guessing about internals when the source can be checked

## Style Guide

- Write for speed of understanding.
- Prefer short sections and dense signal.
- Use plain English first, then precise terminology.
- When a term is overloaded, say what it means in this repo.
- If a concept has a "good enough" interpretation for daily use, say that directly.
- Include diagrams or ASCII flow sketches when the pipeline matters.
- Include "If you only remember one thing" style summaries when helpful.

## Repo-Specific Expectation

For RAG notes in `helpful-docs/rag-poc/`, focus especially on:

- ingestion
- document loading
- chunking and parsing
- metadata flow
- embedding boundaries
- retrieval objects
- prompt context assembly
- where customization hooks exist

If an agent is unsure whether to add detail, prefer adding:

- a schema
- a short example
- a pipeline diagram

Those are usually more useful than extra prose.
