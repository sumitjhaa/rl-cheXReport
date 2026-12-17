# SSH controller

A local web panel for the machines I reach by SSH key (first one: the IITGN cluster), plus the live
monitor of the dataset downloads. Python standard library only; nothing to install.

```bash
python3 scripts/ssh_controller/server.py          # opens http://localhost:8766
python3 scripts/ssh_controller/dl_monitor.py      # downloads only, http://localhost:8765
```

| File | What it does |
| --- | --- |
| `server.py` | HTTP server and API: samples the selected host every 10 s in the background; processes, kill, run, files, download to `~/Downloads`, speed test, ssh config, SLURM |
| `index.html` | The page: sidebar, 10 views, keys 0–9 to switch, `/` filter, `r` refresh, `p` pause |
| `dl_monitor.py` | Download progress from the cluster every 10 s; embedded on the Downloads page, or runs alone |
| `dl_catalog.py` | Runs **on the cluster** (`~/CheXReport/dl_catalog.py`): lists every upstream file and size into `~/setup_logs/catalog.tsv` |

Pages: Overview (CPU, memory, network, round-trip graphs; top processes; disks) · Processes (sort, filter,
Stop/Force your own) · Network (live traffic, speed test from the host or the Mac) · GPU · Terminal
(non-interactive commands, quick commands, history) · Files (browse, sort, preview, copy path, download)
· SLURM jobs · Connection details (live round trip, `ssh -G`, multiplexing) · Hosts (add, test, remove)
· Downloads (per-dataset and per-file progress).

**Security.** Listens on 127.0.0.1 only. The Host header must be `localhost:8766` (blocks DNS rebinding),
and every API call needs a random per-run token that only this page carries. Key login only
(`BatchMode=yes`): no passwords are asked for or stored. Hosts are kept in
`~/.config/ssh-controller/hosts.json`; hosts in `~/.ssh/config` show up automatically.

**Limits.**
- Terminal is not interactive: no password prompts, no `vim`/`top`.
- On the IITGN login node every call takes ~1.3 s (its login scripts).
- That node's sshd keeps a session open while a process started in it lives, so a command that
  starts a background job returns when its time limit is reached; the job keeps running.
