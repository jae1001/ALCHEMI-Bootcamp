---
name: jupyter-mcp-saving
description: "How to make Jupyter MCP cell edits reach the .ipynb on disk in this course's JupyterLab, and how not to collide with the open tab"
metadata:
  node_type: memory
  type: reference
  originSessionId: a459f86e-d04d-40e0-9de3-3fb61efcadaf
  modified: 2026-12-03T00:04:49.814Z
---

After editing cells with the Jupyter MCP (`mcp__jupyter__edit_cell`), save with `execute_command("docmanager:save-all")`.
`docmanager:save` only saves the focused widget (often the terminal running Claude), so it silently writes nothing; even `open_file` first did not make it reliable.
`save-all` can time out after 10 s and still land a few seconds later, so poll the file on disk before concluding it failed.
Verify by reading the cell's source from the .ipynb on disk.
The JupyterLab service runs with `--YDocExtension.disable_rtc=True`; that flag was NOT the cause of failed saves (checked 2026-11-29).

**Pick ONE editing route per notebook session (learned 2026-12-03):**
- **Tab open and MCP responsive** (`get_active_notebook` answers): edit only through MCP, then `save-all`. Do not also write the .ipynb on disk. A disk write while the tab is open makes JupyterLab raise its "file changed on disk" dialog. That modal blocks every later `save-all` ("Modal is already displayed") until the user clicks Overwrite or Revert. Meanwhile the tab's autosave may overwrite the disk edits.
- **`docmanager:reload` is unreliable.** On 2026-12-03 it returned success, but the tab kept running the old cell source.
- **MCP times out on everything** (the user's browser tab is closed or asleep): edit the .ipynb with nbformat and execute single cells in a throwaway notebook with nbclient. Then tell the user to use "File → Reload Notebook from Disk" before saving from any old tab. `SDAPP/pemion_work/nb_update_step9.py` is a worked example.

Never tell the user to use "File → Revert Notebook to Checkpoint": it restores `.ipynb_checkpoints/`, not the file on disk. On 2026-11-30 it overwrote SDAPP/pemion-trimer.ipynb with its first version and the cells' outputs were lost. The menu item to suggest is "File → Reload Notebook from Disk".

Related: [[pemion-run-operations]].
