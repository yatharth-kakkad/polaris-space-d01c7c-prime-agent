---
name: websearch
description: Search the web with the provider chosen in /settings (Serper or You.com Eco) or a configured local SearXNG Unix socket / URL. Configure API keys via /mcp. Takes one query and returns titles, URLs, snippets, and knowledge-graph data when available.
---

# Web Search

Search the web with the provider chosen in `/settings` → **Agents** → **Web search provider**: Serper (Google results, the default) or You.com Eco Search, or a configured local SearXNG instance over a Unix domain socket or HTTP(S) URL.

## Setup

Get a free API key for the chosen provider (Serper: https://serper.dev, You.com Eco: https://you.com/platform), then run `/mcp` in Prime Agent and choose **Serper (web search)** or **You.com Eco (web search)** to paste it. The key is stored in Prime Agent and made available to this skill automatically.

If web search reports a missing key, walk the user through those two steps; don't ask them to set environment variables.

Optional local SearXNG backend (no API key required):

- `PRIME_AGENT_SEARXNG_SOCKET` - path to a local owner-only SearXNG Unix domain socket (takes precedence over `PRIME_AGENT_SEARXNG_URL` and `settings.json`).
- `PRIME_AGENT_SEARXNG_URL` - base URL for a local HTTP(S) SearXNG instance (for example `http://127.0.0.1:8888`).
- `~/.prime/agent/settings.json` `websearch.searxngSocket` (or `websearch.searxngUrl`) - persistent fallback when the environment variables are unset.

Optional overrides (environment variables):

- `PRIME_AGENT_WEBSEARCH_TIMEOUT` - HTTP timeout in seconds (default 45).
- `PRIME_AGENT_WEBSEARCH_NUM_RESULTS` - number of organic results to return (default 5; You.com Eco returns at most 10).

## Usage

Call the prepared `websearch` import directly in the Python kernel:

```python
print(await websearch("latest Prime Agent release"))
```
