# Portainer Stack — videx

## Deploy

1. Portainer → Stacks → Add stack
2. Name: `videx`
3. Build method: **Repository**
   - Repository URL: `https://github.com/fanul/videx`
   - Repository reference: `refs/heads/main`
   - Compose path: `docker-compose.yml`
4. Environment variables (isi sesuai kebutuhan):

| Var | Default | Keterangan |
|---|---|---|
| `WHISPER_MODEL` | `base` | `tiny`/`base`/`small`/`medium`/`large` |
| `VISION_API_KEY` | — | kosongkan untuk pakai CLIP lokal |
| `VISION_BASE_URL` | — | mis. `https://generativelanguage.googleapis.com/v1beta/openai/` |
| `VISION_MODEL` | `gpt-4o-mini` | mis. `gemini-1.5-flash` |

5. **Penting — NAS mount**: edit `docker-compose.yml` di repo ATAU override di Portainer supaya path `/share/nas` sesuai mount NAS di host Portainer. Kalau NAS tidak di-mount di host, hapus baris volume `/share/nas:/nas:ro` dan pakai upload via GUI.

6. Deploy stack. Buka `http://autodocker.lan:8765`

## Persistent data

Volume `videx-data` menyimpan SQLite + uploads. Backup via Portainer volume browser atau `docker run --rm -v videx_videx-data:/data alpine tar czf - -C /data . > backup.tar.gz`.

## Update

Portainer → Stacks → videx → **Pull and redeploy** (auto `git pull` + rebuild).
