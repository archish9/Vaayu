# Remote access and running as a service

Vaayu has **no authentication**. Never expose it to the public internet or a network you
do not trust.

In this page, replace:

| placeholder | with | find it with |
|---|---|---|
| `<tailnet-ip>` | the server machine's Tailscale IP | `tailscale ip -4` |
| `<tailnet-name>` | its Tailscale DNS name | `tailscale status --json` (field `DNSName`) |

## Recommended: run Vaayu as a systemd service

On desktop Linux, a server started in a terminal can be killed by `systemd-oomd` under
memory pressure. The symptom is a dropped stream, then connection errors, with nothing in
`dmesg`. Install a service instead, from the repository root:

```bash
sudo bash scripts/install-vaayu-service.sh --headless   # no desktop logged in
sudo bash scripts/install-vaayu-service.sh --gui        # a desktop stays logged in
```

It does not start Vaayu or enable it at boot.

```bash
sudo systemctl start vaayu.service
sudo systemctl stop vaayu.service            # frees the GPU
journalctl -u vaayu.service -f               # watch logs
sudo systemctl enable vaayu.service          # optional: start at boot
```

While running, it restarts after a crash. Memory limits are derived from your RAM.

## Reaching it with Tailscale

[Tailscale](https://tailscale.com) connects your own devices privately. Install it on both
machines, sign in to the same account, and check `tailscale status` shows both. Long
generations are why this is preferred over public tunnels, which often drop them.

Choose **one** option.

### Option A1: plain HTTP on your tailnet

Traffic is already encrypted by Tailscale. In `vaayu/server/config_local.py`:

```python
HOST = "<tailnet-ip>"
```

Do not use `"0.0.0.0"`; that also exposes Vaayu to your local network. Restart Vaayu, then
from the other device:

```bash
curl http://<tailnet-ip>:9999/health
```

Client base URL: `http://<tailnet-ip>:9999/v1`.

### Option A2: HTTPS with `tailscale serve`

Keep `HOST` at its default. Enable HTTPS once in the Tailscale admin console under
[DNS](https://login.tailscale.com/admin/dns). Then, on the server:

```bash
tailscale serve --bg 9999
tailscale serve status
```

Client base URL: `https://<tailnet-name>/v1`. It persists across reboots. Remove with
`tailscale serve reset`.

### Option B: public access (not recommended)

`tailscale funnel` can put a port on the **public internet**. Never point it at Vaayu
directly: anyone who finds the URL could use your GPU. If a client truly cannot join your
tailnet, run an authenticating reverse proxy in front of Vaayu and expose only the proxy.

## Client settings

- Send `session_id` (or `user`) on every request.
- Keep streaming on. Ignore lines starting with `:`; empty-content chunks are heartbeats.
- Set an inactivity timeout of 60 s or more, and no short total timeout.
- Treat `finish_reason: "length"` as incomplete.
- Send requests one at a time.

## Troubleshooting

| symptom | fix |
|---|---|
| cannot connect to the tailnet IP | check `tailscale status` on both machines, that `HOST` is set, and that you restarted |
| `HTTPS cert support is not enabled` | enable HTTPS in the admin console |
| stream goes quiet, then the client gives up | check `SSE_KEEPALIVE_S` is not `0` and is below the client's timeout |
| stream drops after a fixed time | raise the client's total timeout |
