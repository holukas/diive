# AI assistants (MCP server)

diive includes `diive-mcp`, a local [Model Context Protocol](https://modelcontextprotocol.io/)
(MCP) server. With this server, an AI assistant such as Claude can use diive directly. The
assistant inspects your data files, writes and checks a site file, runs the flux post-processing
chain and reads the results.

You give the instructions in plain language. The assistant works with site files and the diive
commands, not with free-form Python code. diive checks each site file before a run.
{doc}`command_line` describes the site file and the commands.

## What the assistant can do

The server gives the assistant these tools:

| Tool | What it does | Command line |
|---|---|---|
| `setup_site` | Writes the templates for a new site into a folder: a site file to fill in, an empty decision file and a README. Gives the paths and the next steps | `diive fluxchain setup` |
| `inspect_file` | Reads a data file. Gives the number of records, the period, the time resolution, the column names, the flux columns and the driver columns with FLUXNET names | |
| `list_filetypes` | Lists the file types that diive can read, for `filetype` in the site file | |
| `config_fields` | Lists each valid setting of a `[flux.<column>]` table with its default and description. Also lists the presets and the format of the site file | |
| `check_site_file` | Checks a site file and its input without a run. Gives the levels that will run and each problem that would stop the run | `diive fluxchain check` |
| `run_site_file` | Runs the chain from a site file, optionally up to a given level. Runs only the levels that changed since the last run. Gives a summary of the results | `diive fluxchain run` |
| `run_site_levels` | Runs one level or a range of levels from the saved levels of an earlier run. Gives the summary of the levels that ran. Stops with a message if a saved level does not fit the site file, the input or the diive version | `diive fluxchain run --level`, `--until` |
| `summarize_levels` | Gives the short summary per level of a run, for example the records removed, the USTAR thresholds and the annual sums | `diive fluxchain summary` |
| `read_results` | Gives the results per flux: the levels that ran, the USTAR thresholds, the record counts, the annual sums with their range, and the methods text with references | |
| `diff_runs` | Lists the changes between two runs: settings, versions, input files, thresholds, record counts and annual sums | `diive fluxchain diff --all` |

Examples of requests:

- "Look at `F:/data/eddypro_2024.csv` (EddyPro FLUXNET output). Which flux columns and drivers
  are in it, and at what time resolution?"
- "Set up a new site CH-LAE in `F:/sites/CH-LAE`." The assistant writes the templates there.
- "Write a site file for CH-LAE for 2024: FC with XGBoost gap-filling, USTAR thresholds detected
  as in ONEFlux and nighttime partitioning. Check it until no problem is left."
- "Run the site file up to Level 3.3." Then: "Run all levels."
- "Run the levels one by one and show me the summary after each level." After a change of the
  outlier settings: "Run Level 3.2 again."
- "What is the annual NEE, and what is its range over the USTAR scenarios? Give me the methods
  text with the references."
- "What changed compared with the run of last month in `F:/results/CH-LAE_2026-11.diive`?"

`diive fluxchain run --step` asks you after each level. The server has no such step mode. To go
level by level, ask the assistant for it. The assistant runs one level with `run_site_levels`,
shows you its summary and asks you: continue with the next level, change the site file and run
the level again, or stop.

The assistant gets the valid settings from `config_fields`, so it does not guess setting names.
The site file of the assistant is a normal TOML file. You can read it, change it and run it
yourself with `diive fluxchain run`.

## Installation

The server is in the optional `mcp` extra. Install the extra in the Python environment of diive:

```bash
python -m pip install "diive[mcp]"
```

In a development setup with uv, use `uv sync --extra mcp`. `uv sync` removes the extras that you
do not name. Thus, name all the extras that you use, for example
`uv sync --all-extras --all-groups`.

The installation adds the command `diive-mcp`. The assistant needs the full path of this command.
On Windows, find the path in PowerShell:

```powershell
(Get-Command diive-mcp).Source
```

On macOS and Linux, use `which diive-mcp`. The command is in the `Scripts` folder (Windows) or in
the `bin` folder (macOS, Linux) of the environment. An example on Windows is
`C:\Users\<you>\miniforge3\envs\diive\Scripts\diive-mcp.exe`.

## Connect the assistant

The server uses the stdio transport. The assistant starts `diive-mcp` when it needs the server,
and stops it again. You do not start the server yourself.

**Claude Code.** Register the server one time, with the full path of `diive-mcp`:

```bash
claude mcp add diive -- C:\path\to\env\Scripts\diive-mcp.exe
```

To use the server in all your projects, add `--scope user`. Without this option, the server is
available in the current project only. To see the registered servers, use `claude mcp list`.

**Claude Desktop.**

1. Open **Settings > Developer > Edit Config**. Claude Desktop opens the file
   `claude_desktop_config.json`.
2. Add the server under `mcpServers`:

   ```json
   {
     "mcpServers": {
       "diive": {
         "command": "C:\\path\\to\\env\\Scripts\\diive-mcp.exe"
       }
     }
   }
   ```

3. Restart Claude Desktop.

In JSON, write each backslash of a Windows path two times, or use forward slashes.

**Other MCP clients.** Use the command `diive-mcp`, with the stdio transport and no arguments.
Some clients need a Python command. For these clients, use the Python of the diive environment
with the arguments `-m diive.mcpserver`.

## Paths, data and privacy

- **Full paths.** The assistant starts the server in a folder that you do not choose. Thus, a
  relative path such as `data/fluxes.csv` can point to a different folder. Give full paths to
  data files, site files and result folders.
- **Local server.** The server runs on your computer. It reads only the files that the assistant
  names, and it writes only the result folder of a run. It sends nothing to other services.
- **Information for the assistant.** The assistant receives the output of the tools: file names,
  column names, record counts, the plan, the settings and the results. Examples of results are
  annual sums, USTAR thresholds and the methods text. The tools do not send the data values of
  your files. The assistant sends this information to its provider, as it does with all text in
  the chat.
- **Long runs.** A full run can take minutes to hours. The time depends on the data and the
  settings. For a first check, tell the assistant to run up to a level (`until`), for example up
  to Level 3.3. After a change of the settings of a later level, the assistant can run from that
  level with `run_site_levels`. The earlier levels are then not run again.

## Problems

- **The assistant does not show the diive tools.** Check the path of `diive-mcp` in the
  configuration. Then restart the assistant. In Claude Code, `claude mcp list` shows whether the
  server started.
- **The message "The diive MCP server needs the mcp package".** Install the extra with
  `python -m pip install "diive[mcp]"`.
- **A tool gives an error**, for example for a missing file or an unknown setting. The assistant
  receives the message from diive and can correct the site file. `check_site_file` gives all the
  problems of a site file at one time.

## Assistants without MCP

The documentation also has an [`llms.txt`](https://diive.readthedocs.io/en/stable/llms.txt) file in
the format of [llmstxt.org](https://llmstxt.org/). This file is a short overview of diive with
links to the important pages. It is for assistants that read web pages.

The tool functions are Python functions in `diive.mcpserver`, for example `inspect_file`,
`config_fields` and `check_site_file`. You can also call them in your own code.
