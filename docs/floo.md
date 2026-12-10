# Deploy on Floo

[Floo](https://getfloo.com/) runs production web apps for agents, with hosting,
managed Postgres, sign-in, file storage, secrets and logs managed through its
[remote MCP server](https://getfloo.com/docs/guides/mcp). That makes it a fit
for serving the [web app](apps.md) beyond the local machine: the frontend is
the only public service, and Floo sign-in sits in front of it, which the app
needs because it has [no authentication of its own](apps.md).

This guide maps the four services of `app/docker-compose.yml` onto Floo. It
changes no haiku.rag code or configuration format: the same published images,
the same `haiku.rag.yaml` and the same environment variables are used, with
object storage and Postgres replacing the local volumes.

!!! warning "Keep only the frontend public"
    Anyone who reaches the frontend reads every configured database and can
    drive the ingester through it. Enable Floo sign-in for the frontend
    before sharing its URL, and keep the backend, the ingester and
    docling-serve reachable only from the other services. `INGESTER_TOKEN`
    stays set: sign-in decides who reaches the frontend, the token still
    authenticates the frontend to the ingester.

## Services

| Compose service | Image | On Floo |
|---|---|---|
| `frontend` | `ghcr.io/ggozad/haiku.rag-app-frontend` | Public web app, Floo sign-in enabled |
| `backend` | `ghcr.io/ggozad/haiku.rag-app-backend` | Private service, one replica |
| `ingester` | `ghcr.io/ggozad/haiku.rag-slim` | Private service, one replica, `haiku-ingester serve` |
| `docling-serve` | `quay.io/docling-project/docling-serve` | Private service |

Pin all three haiku.rag images to one release, as `HAIKU_RAG_VERSION` does in
Compose: the backend opens a database only when its version supports the
database's schema. Keep the backend and the ingester at one replica each. The
backend holds runs in process and stores sessions in a SQLite file, and
haiku.rag allows [one writer per database](configuration/storage.md#operational-constraints),
which is the ingester.

## Storage

Do not carry the Compose volumes over as container-local paths. A database
under `/data` inside one service is invisible to the others and lost when the
service is replaced. Use the remote forms haiku.rag already supports:

- **LanceDB on object storage.** Place each database at an `s3://` URI, so
  the ingester writes it and the backend reads it. See
  [Remote storage](configuration/storage.md#remote-storage).
- **Documents as an `s3` source.** Upload the documents to a bucket prefix
  and point the ingester's source at it, instead of mounting `DOCS_VOLUME`
  at `/docs`. See [S3 and object storage](ingester/index.md#s3-and-object-storage).
- **The ingester queue on managed Postgres.** Point `ingester.queue.dburi`
  at a Floo Postgres database and give the queue a `namespace`. The ingester
  never creates a server queue's tables itself, so create them once with
  `haiku-ingester queue init --dburi ...` as the table owner before the
  first start. See
  [Queue and attribution](ingester/queue.md#postgres).

The backend's session file (`HAIKU_RAG_APP_SESSIONS`) is the one piece of
local state left. Put it on persistent file storage when sessions must
survive a restart; without it, a restart ends the stored conversations.

## Configuration

Start from `app/config/haiku.rag.yaml.example` and make three changes: the
database and source move to object storage, the queue moves to Postgres, and
the models move off the host. The example expects Ollama on
`host.docker.internal`, which a hosted service cannot reach, so configure a
hosted provider (see [Providers](configuration/providers.md)) or an Ollama
endpoint the services can reach.

```yaml
lancedb:
  databases:
    haiku.rag: s3://my-bucket/haiku.rag.lancedb
  storage_options:
    region: us-east-1

qa:
  model:
    provider: anthropic
    name: claude-sonnet-4-20250514

embeddings:
  model:
    provider: openai
    name: text-embedding-3-small
    vector_dim: 1536

processing:
  converter: docling-serve
  chunker: docling-serve

providers:
  docling_serve:
    # The private address of the docling-serve service on Floo.
    base_url: http://docling-serve:5001

ingester:
  queue:
    dburi: ${INGESTER_QUEUE_DBURI}
    namespace: haiku
  api:
    auth_token: ${INGESTER_TOKEN}
  maintenance:
    enabled: true
  databases:
    haiku.rag:
      sources:
        - type: s3
          id: docs
          uri: s3://my-bucket/docs/
```

`INGESTER_QUEUE_DBURI` is the managed Postgres connection string in
`postgresql+asyncpg://` form. Changing the embedding model or its
`vector_dim` means a new database: the dimension is fixed when a database is
created, so a database embedded locally with Ollama cannot be reopened with
the configuration above. Re-ingest into a fresh `s3://` database instead.

## Secrets and environment

Store these as Floo secrets on the services that need them, never in the
configuration file or the repository:

| Variable | Services | Purpose |
|---|---|---|
| `INGESTER_TOKEN` | frontend, backend, ingester | Bearer token of the ingester API |
| `INGESTER_QUEUE_DBURI` | ingester | Managed Postgres queue connection string |
| `ANTHROPIC_API_KEY`, `OPENAI_API_KEY` | backend, ingester | Keys for the configured model providers |
| `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY` | backend, ingester | Object-storage credentials, when not supplied by the platform |
| `BACKEND_URL`, `INGESTER_URL` | frontend | Private addresses of the backend and ingester |
| `HAIKU_RAG_CONFIG_PATH` | backend | Path of `haiku.rag.yaml` in the service |
| `HAIKU_RAG_APP_SESSIONS` | backend | Path of the session SQLite file |

## Deploy

Connect your agent to Floo's MCP server at `https://api.getfloo.com/mcp`
(OAuth, or `Authorization: Bearer` with your Floo API key; see the
[Floo MCP guide](https://getfloo.com/docs/guides/mcp)), then have it create
the four services above from the published images, the managed Postgres
database for the queue, and the secrets. Start docling-serve and the
ingester before the backend, and the frontend last, mirroring the Compose
`depends_on` order. Enable sign-in on the frontend before sharing its URL.

Then check the deployment the same way as the local app: upload a document
to the source prefix, watch it appear on the ingestion page, and ask a
question in Chat. The ingester's `/health` endpoint reports `degraded` and
names any database it skipped, which is where a storage or credential
mistake shows up first.
