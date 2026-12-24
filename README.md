# quick-ollama-ask

Ask a local [Ollama](https://ollama.com) model a question from the shell. One Python file, standard library only.

```bash
quick-ollama-ask what is the CDP command to dump a DOM
quick-ollama-ask --file=page.html --quiet "return only the product CSS selector"
curl -s "$URL" | quick-ollama-ask "extract the price selector"
quick-ollama-ask -c "now handle a missing price"     # follow-up
```

## Install

```bash
git clone https://github.com/LeaCoder0/quick-ollama-ask
ln -s "$PWD/quick-ollama-ask/bin/quick-ollama-ask" ~/.local/bin/
```

| Variable | Default | Meaning |
|---|---|---|
| `QOA_HOST` | `http://127.0.0.1:11434` | Ollama server |
| `QOA_MODEL` | `gemma4:latest` | model to use; `--models` lists what you have |
| `QOA_CTX` | `32768` | context size in tokens |

`--json`, `--plain` and `--quiet` change the output, `--stream` prints as it goes, and `--stats` shows prompt and generation speed. `--help` lists the rest.

Conversations are saved as plain JSON in `.sessions/` inside this folder. Delete it to forget them.

MIT licensed.
