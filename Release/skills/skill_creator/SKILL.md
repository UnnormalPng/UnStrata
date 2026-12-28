# skill_creator
owner: user
Creates and installs a validated SKILL.md under data/skills without bypassing safety checks.
triggers: skill, create skill, install skill, new skill, add skill, save workflow

## When to use
Use this skill when the user asks to save a repeatable workflow, coding standard, checklist, or domain guideline as a persistent UnStrata skill.

## Format requirements
1. Name: ASCII `[a-zA-Z0-9_-]` only, 1..64 characters, no dots, slashes, or colons.
2. Exact header lines:
   - line 1: `# <name>`
   - line 2: `owner: user`
   - line 3: one-line description (indexed by the router)
   - line 4: `triggers: word1, word2, short phrase` (no extra colons in values)
3. Body: concise Markdown under 32 KiB with actionable rules and examples.
4. Safety: do not include tool auto-approval declarations or reference external executable directories.

## Install and verify
1. In Plan mode (read-only), installation is refused - ask the user to switch to Auto or Manual mode first.
2. Install via `POST /api/skills` with JSON `{ "name", "description", "triggers", "body" }` without any guard-bypass flag (or via `/skill install` in the CLI).
3. Verify the skill appears in `GET /api/skills` and loads cleanly through `read_skill(name)`.
4. Report the installed skill name, triggers, and confirmation that it is active in the index.
