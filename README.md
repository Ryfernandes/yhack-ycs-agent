# YHack 2026: y/cs Agent

This is a project for YHack 2026. It is a collection of personal AI agents to run off of my home PC and the cloud that will automate tasks and workflows for me on the executive side of y/cs. This may include:

- Responding to messages that are sent to the y/cs Gmail
- Posting job opportunities in the #cool-opportunities channel of Discord
- Keeping the y/cs Google Calendar up-to-date and very detailed
- Sending texts for meeting reminders
- Drafting sponsorship contracts, invoices, and putting together emails with our W9 form
- Writing weekly blog posts about what happened in y/cs
- Triaging our General Member applications to send personalized welcome emails, keep our internal spreadsheets/resume bank up to date, and update the static member directory on our website
- Draft posters for upcoming events
- Create Instagram posts with reminders for events
- Create RSVP sign-up forms for events and send reminder emails before they happen

The core lift from this project will be creating a system that has appropriate context about what has been going on with y/cs, what is immediately important this week, and what our long-term plans are. The agent should live in our shared Google Drive and construct a local memory structure to work off of.

Separately, inputs/outputs for the agent will be important, and creating sub-agents with specific skills (prompt framing) and tools (function calls) available to them can help modularize and simplify. For input streams, there should be a layer with multiple triggers that makes calls to the central "brain", which then triggers the appropriate thinking, review and output agents.

As the project continues, and towards the end, I will look to see if I can turn my agent into a more general-purpose, reusable SDK and findings to share with others. Automating particular outputs and workstreams with MCP servers will be of importance, and keeping everything modular and object-oriented aligns with this.
