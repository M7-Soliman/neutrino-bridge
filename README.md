# neutrino-bridge

Run [Claude Code](https://code.claude.com/docs) on a local [Neutrino-2](https://huggingface.co/FermionResearch/Neutrino-2) model.

Neutrino's server speaks the OpenAI chat completions API. Claude Code speaks the Anthropic Messages API. `neutrino_bridge.py` translates between them, including streaming and tool calls. It is one Python file with no dependencies, and it listens only on `127.0.0.1`.

Unofficial: not affiliated with Anthropic or Fermion Research. Anthropic does not support running Claude Code on non-Claude models, so updates may break this.

## Requirements

- An Apple silicon Mac (tested on an M5 Pro with 48 GB, macOS 27.2)
- Python 3 and Claude Code
- The Fermion runtime (tested with 0.3.37), with `fermion` in `~/.local/bin`:

  ```bash
  uv tool install --python 3.13 fermion-research
  ```

The first run downloads the model (about 4.8 GB) if you don't have it. To avoid the launcher timing out, download it beforehand with `fermion chat neutrino-2`. The model has its own [license](https://huggingface.co/FermionResearch/Neutrino-2/blob/main/LICENSE.md), which limits commercial use.

## Use

```bash
git clone https://github.com/M7-Soliman/neutrino-bridge.git
```

Then, from the project you want to work on:

```bash
/path/to/neutrino-bridge/claude-neutrino
```

The launcher starts the model and the bridge, opens Claude Code, and stops both when you exit. Arguments are passed on to `claude`. It sets environment variables only for that session, so plain `claude` is unaffected. Ports 8000 and 8010 must be free.

## Bridge settings

To run the bridge on its own: `python3 neutrino_bridge.py`

| Variable | Default |
|---|---|
| `BRIDGE_UPSTREAM` | `http://127.0.0.1:8000/v1` |
| `BRIDGE_PORT` | `8010` |
| `BRIDGE_MODEL` | `neutrino-2` |
| `BRIDGE_EFFORT` | `low` |
| `BRIDGE_MAX_TOKENS` | `8192` |

It may work with other OpenAI-compatible servers, but only Neutrino-2 has been tested.

## Limits

- No images, prompt-caching controls, or server-side tools such as web search.
- The model's thinking is not shown.
- Token counts sent before a reply are estimates (about 4 characters per token).
- Large prompts are slow. On the Mac above, a first reply took 22 seconds with 12,700 input tokens and 158 seconds with 68,600. Follow-up steps took 1 to 3 seconds.
- Testing so far is light: one small bug fix and one long-prompt lookup. Review the model's edits.

## License

[MIT](LICENSE). This covers the bridge only, not the Neutrino-2 model.
