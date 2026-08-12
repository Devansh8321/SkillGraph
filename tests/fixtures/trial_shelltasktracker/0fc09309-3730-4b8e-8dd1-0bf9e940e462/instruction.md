Build a shell-based task tracker CLI tool consisting of three executable shell scripts under `/app/`.

## Scripts to Create

### 1. `/app/taskctl.sh` — Main dispatcher
This is the main entry point. It should dispatch to sub-scripts based on the first argument:
- `add` → calls `/app/task_add.sh` with remaining arguments
- `list` → calls `/app/task_list.sh` with remaining arguments
- Any other argument or no arguments → prints exactly: `Usage: taskctl.sh <add|list> [options...]` to stderr and exits with code 1.

### 2. `/app/task_add.sh` — Add tasks
Accepts positional parameters representing task descriptions. For each parameter, it should:
- Assign an auto-incrementing integer ID starting from 1 (or continuing from the last ID in the data file)
- Append a line to `/app/tasks.dat` in the format: `<ID>|<STATUS>|<DESCRIPTION>`
- `STATUS` should default to `pending`
- Print to stdout: `Added task <ID>: <DESCRIPTION>`

If called with zero arguments, print exactly `Error: No task descriptions provided` to stderr and exit with code 1.

The ID assignment must be safe for repeated invocations — if `tasks.dat` already has entries with IDs 1-3, the next added task should get ID 4.

### 3. `/app/task_list.sh` — List and filter tasks
Reads `/app/tasks.dat` and displays tasks in a formatted way.
- With no arguments: lists ALL tasks, one per line, formatted as `[<ID>] (<STATUS>) <DESCRIPTION>`
- With `-s <status>` option: filters to only show tasks matching that status (case-insensitive match)
- With `-c` option: instead of listing tasks, prints a summary count in the format: `Total: <N> task(s)`
- With `-c` and `-s <status>` combined: prints `Total <status>: <N> task(s)` (status printed lowercase)
- If `tasks.dat` does not exist or is empty, print `No tasks found.` to stdout and exit with code 0.

Options can appear in any order (e.g., `-c -s pending` or `-s pending -c` should both work).

## Generate `/app/result.txt`

After creating the scripts, run the following commands in order and capture ALL their stdout output (appending each) into `/app/result.txt`:

```
./taskctl.sh add "Buy groceries" "Clean kitchen" "Write report"
./taskctl.sh add "Call dentist" "Fix bug #42"
./taskctl.sh list
./taskctl.sh list -c
./taskctl.sh list -s pending -c
```

## Requirements
- All three scripts must be executable by all users (`chmod a+x`).
- Scripts must use `#!/bin/bash` as the shebang.
- The data file `/app/tasks.dat` is created on first `add` invocation (do not pre-create it).
- Handle edge cases: missing data file, empty parameters, etc.
- All scripts must be POSIX-friendly bash (no bashisms beyond what bash 5.x supports).
