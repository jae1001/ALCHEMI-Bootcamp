# Agent memory for this project

Copies of the Claude Code memory files that cover the pemion trimer work. Each file holds one fact, with front matter;
`MEMORY.md` is the index. They are kept here so the lessons travel with the repository. That includes the DFT
validation of AIMNet2, the artefact thresholds, the Brev run operations and the JupyterLab editing pitfalls.

The live copies sit in `~/.claude/projects/<project>/memory/` on the machine where Claude Code runs. To give an agent
on another machine (for example ruby) the same memory:

```bash
mkdir -p ~/.claude/projects/<project-dir-name>/memory
cp SDAPP/pemion_work/agent_memory/*.md ~/.claude/projects/<project-dir-name>/memory/
rm ~/.claude/projects/<project-dir-name>/memory/README.md
```

`<project-dir-name>` is the project path with `/` replaced by `-`, for example
`-home-<user>-ALCHEMI-Bootcamp`. Memories are point-in-time notes; check them against the code before acting on them.
