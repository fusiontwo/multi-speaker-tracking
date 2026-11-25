# Official speech baselines
This directory starts from a verified snapshot of an empty workspace after the previous implementation was archived. Source revisions are pinned in [locks/sources.json](locks/sources.json). The local .store directory link points to independent upstream checkouts, environments, original audio, publisher weights and execution evidence. Fetch fresh copies with the commands below.

```bash
python scripts/checkout.py "$STORE"
python scripts/fetch_hub.py --store "$STORE"
```

The comparison protocol is fixed in [acceptance.md](acceptance.md). A smoke run or a single matching benchmark cannot establish paper-wide reproduction.
