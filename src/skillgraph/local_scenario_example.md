# Normative local scenario / skill style examples

These tables illustrate the **density and phrasing** expected from Stage B detailed
extract (`skillgraph.scenario.v2` observations and `skillgraph.local-skill.v1` facets).

They are **format examples**, not gold labels for a particular Harbor trial. Extraction
must ground every field in the model payload (analysis, terminal, plan, reasoning).

Mapping:

| Table column | Stage B field |
| :--- | :--- |
| Pre- / post-scenario cells | `scenario.observations[]` (`probe`, `result`, `support`) |
| Skill Extracted | optional `catalog_hint` only (global catalog is Stage C) |
| Action Verb | `skill.action_verb` |
| Target Tool/System | `skill.target_system` |
| Resource/Object | `skill.resource` |
| (implied local procedure) | `skill.local_description` (required; use-case specific) |

See also: [`docs/redesign-ingest-and-extraction.md`](../../docs/redesign-ingest-and-extraction.md) §5.

---

### 1. System Administration & Networking

| Pre-Scenario Context (Terminal State) | Target Post-Scenario State (Terminal State) | Skill Extracted | Action Verb | Target Tool/System | Resource/Object |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `curl localhost:8080` yields `Connection refused`. `systemctl status nginx` shows `active (running)`. | `curl localhost:8080` returns HTTP `200 OK`. `/etc/nginx/nginx.conf` has updated `listen` port. | **Nginx Reverse Proxy Configuration** | Modify & Validate | `Nginx Web Server` | Reverse Proxy Port Binding |
| `ping 8.8.8.8` yields `Network is unreachable`. `/etc/resolv.conf` is empty. | `ping google.com` succeeds. `/etc/resolv.conf` contains `nameserver 1.1.1.1`. | **DNS Nameserver Configuration** | Append & Update | `Linux Network Stack` | DNS Nameserver Configuration File |
| `df -h /var/log` shows `Use% 100%`. Terminal commands append failing with `No space left on device`. | `df -h /var/log` shows `Use% < 50%`. Rotated old `.log.gz` archives out of disk. | **Disk Space Recovery & Log Cleanup** | Purge & Truncate | `Linux File System` | Log Artifact Storage Archive |

### 2. Permissions, Security & Users

| Pre-Scenario Context (Terminal State) | Target Post-Scenario State (Terminal State) | Skill Extracted | Action Verb | Target Tool/System | Resource/Object |
| :--- | :--- | :--- | :--- | :--- | :--- |
| Running `./deploy.sh` outputs `Permission denied`. `ls -l` shows permissions as `-rw-r--r--`. | Running `./deploy.sh` executes successfully. File permissions are updated to `-rwxr-xr-x`. | **POSIX File Permissions Modification** | Grant (Execute) | `POSIX Permissions` | Local Script File Mode (`chmod`) |
| `sudo` command outputs `user is not in the sudoers file. This incident will be reported.` | Command runs successfully with administrative privileges. User entry added to `/etc/sudoers`. | **Privilege Escalation Configuration** | Escalate & Append | `Linux Access Control` | Sudoers Configuration Group |
| `ssh -i id_rsa user@remote` outputs `Permissions 0644 for 'id_rsa' are too open.` | SSH connection opens successfully without errors. Local key file updated to `0600`. | **SSH Key Security Hardening** | Restrict (Read) | `SSH Protocol Layer` | Private RSA Key Permissions |

### 3. Package Management & Environments

| Pre-Scenario Context (Terminal State) | Target Post-Scenario State (Terminal State) | Skill Extracted | Action Verb | Target Tool/System | Resource/Object |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `python script.py` outputs `ModuleNotFoundError: No module named 'requests'`. | `python script.py` executes to completion. `pip freeze` includes `requests==2.x`. | **Python Environment Dependency Management** | Provision & Ingest | `Python Package Index` | Runtime Dependency Module (`pip`) |
| Running `node` outputs `bash: node: command not found`. | `node -v` outputs `v20.x.x`. Environment path variable contains `/usr/local/bin/node`. | **Runtime Environment Path Mapping** | Install & Export | `Linux Shell` | Runtime Binary Path Mapping (`$PATH`) |
| `apt-get install nginx` fails with `E: Could not get lock /var/lib/dpkg/lock-frontend`. | Package install succeeds. Stale `dpkg` lock file process identified via `lsof` and safely killed. | **Package Manager Lock Troubleshooting** | Trace & Terminate | `APT Package Manager` | Stale Dpkg Process Lock File |

### 4. Process & Process Control

| Pre-Scenario Context (Terminal State) | Target Post-Scenario State (Terminal State) | Skill Extracted | Action Verb | Target Tool/System | Resource/Object |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `kill -9 1234` fails to free up port `3000` because the process is a zombie child. | Port `3000` is completely free. Parent process ID found via `ps -ef` and terminated. | **Linux Process Tree Tracing** | Trace Parent & Kill | `POSIX Process Table` | Zombie/Orphan Process ID (`PID`) |
| Triggering a terminal script runs fine but terminates immediately when the SSH session closes. | Script runs continuously as a background daemon using `nohup`, `tmux`, or a `systemd` unit file. | **Background Daemon Management** | Daemonize & Persist | `Linux Process Lifecycle` | Detached Background Session |
