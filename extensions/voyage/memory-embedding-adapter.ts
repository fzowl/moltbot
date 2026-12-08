import { OPENCLAW_VERSION } from "openclaw/plugin-sdk/agent-harness-registration";
import {
  mapBatchEmbeddingsByIndex,
  sanitizeEmbeddingCacheHeaders,
} from "openclaw/plugin-sdk/embedding-provider-adapter";
import {
  normalizeEmbeddingModelWithPrefixes,
  resolveEmbeddingProviderSsrFPolicy,
  resolveRemoteEmbeddingClient,
  type MemoryEmbeddingProviderAdapter,
  type MemoryEmbeddingProviderCreateOptions,
  type RemoteEmbeddingClient,
} from "openclaw/plugin-sdk/memory-core-host-engine-embeddings";
import { runVoyageEmbeddingBatches } from "./embedding-batch.js";
import { createGuardedVoyageFetch, createVoyageEmbeddingProvider } from "./embedding-provider.js";

const DEFAULT_VOYAGE_EMBEDDING_MODEL = "voyage-4-large";
const DEFAULT_VOYAGE_BASE_URL = "https://api.voyageai.com/v1";
const VOYAGE_METADATA_HEADERS = new Set(["x-voyage-model", "x-voyage-wrapper"]);
const UNUSABLE_PACKAGE_VERSION = "0.0.0";
// Voyage rejects `|` and `/` (its X-Voyage-Wrapper delimiters) and non-ASCII in wrapper fields.
const INVALID_WRAPPER_CHARS = /[^\x20-\x7e]|[|/]/gu;

function resolveWrapperVersion(): string {
  const envVersion = process.env.OPENCLAW_VERSION?.trim();
  const version =
    envVersion || (OPENCLAW_VERSION !== UNUSABLE_PACKAGE_VERSION ? OPENCLAW_VERSION : "unknown");
  return version.replace(INVALID_WRAPPER_CHARS, "_");
}

function readBearerToken(headers: Record<string, string>): string | undefined {
  const authorization = Object.entries(headers).find(
    ([name]) => name.toLowerCase() === "authorization",
  )?.[1];
  return /^Bearer\s+(\S+)$/iu.exec(authorization?.trim() ?? "")?.[1];
}

// Context window per input, from https://docs.voyageai.com/docs/embeddings.
const VOYAGE_MAX_INPUT_TOKENS: Record<string, number> = {
  "voyage-4-large": 32000,
  "voyage-4": 32000,
  "voyage-4-lite": 32000,
  "voyage-code-4": 32000,
  "voyage-3-large": 32000,
  "voyage-3.5": 32000,
  "voyage-3.5-lite": 32000,
  "voyage-code-3": 32000,
  "voyage-finance-2": 32000,
  "voyage-law-2": 16000,
  "voyage-3": 32000,
  "voyage-3-lite": 32000,
};
// A /v1/embeddings request accepts at most 1,000 inputs.
const VOYAGE_MAX_INPUTS_PER_REQUEST = 1000;

export const voyageMemoryEmbeddingProviderAdapter: MemoryEmbeddingProviderAdapter = {
  id: "voyage",
  defaultModel: DEFAULT_VOYAGE_EMBEDDING_MODEL,
  transport: "remote",
  authProviderId: "voyage",
  autoSelectPriority: 40,
  create: async (options) => {
    const preparedOptions: MemoryEmbeddingProviderCreateOptions = {
      ...options,
      provider: "voyage",
      fallback: "none",
    };
    // Matryoshka models accept 2048, 1024, 512 or 256; Voyage rejects other sizes per model.
    const outputDimension = options.dimensions;
    const client = await resolveRemoteEmbeddingClient({
      provider: "voyage",
      options: preparedOptions,
      defaultBaseUrl: DEFAULT_VOYAGE_BASE_URL,
      normalizeModel: (model) =>
        normalizeEmbeddingModelWithPrefixes({
          model,
          defaultModel: DEFAULT_VOYAGE_EMBEDDING_MODEL,
          prefixes: ["voyage/"],
        }),
    });
    // The SDK picks the default host from the key (`al-` keys go to ai.mongodb.com); an explicit
    // base URL always wins. The host is resolved here so the SSRF policy and the batch REST calls
    // below use the same destination as the SDK.
    const sdkModule = await import("voyageai");
    if (sdkModule.isLocalModel(client.model)) {
      throw new Error(
        `voyage embeddings: ${client.model} is a local model and is not served by the Voyage API.`,
      );
    }
    const providerConfig = options.config.models?.providers?.voyage;
    const hasExplicitBaseUrl = Boolean(
      options.remote?.baseUrl?.trim() || providerConfig?.baseUrl?.trim(),
    );
    const apiKey = readBearerToken(client.headers);
    if (!hasExplicitBaseUrl && apiKey) {
      const baseUrl = sdkModule.getDefaultBaseUrl(apiKey);
      if (baseUrl !== client.baseUrl) {
        client.baseUrl = baseUrl;
        client.ssrfPolicy = resolveEmbeddingProviderSsrFPolicy({
          provider: "voyage",
          api: providerConfig?.api ?? "openai-completions",
          baseUrl,
          allowPrivateNetwork: providerConfig?.request?.allowPrivateNetwork,
        });
      }
    }
    const wrapperVersion = resolveWrapperVersion();
    const sdk = new sdkModule.VoyageAIClient({
      // Authorization stays exactly as OpenClaw resolved it (it overrides the SDK's own);
      // the key only has to exist for the SDK's auth provider.
      apiKey: apiKey ?? "unused",
      baseUrl: client.baseUrl,
      headers: Object.fromEntries(
        Object.entries(client.headers).filter(([name]) => name.toLowerCase() !== "content-type"),
      ),
      fetch: createGuardedVoyageFetch(client),
      maxRetries: 0,
    });
    sdk.appendClientMetadata({ name: "openclaw", version: wrapperVersion });
    // The SDK has no Batch API (files and batches), so those REST calls keep the client headers
    // and add the two Voyage metadata headers the SDK adds to its own requests.
    const batchClient: RemoteEmbeddingClient = {
      ...client,
      headers: {
        ...Object.fromEntries(
          Object.entries(client.headers).filter(
            ([name]) => !VOYAGE_METADATA_HEADERS.has(name.toLowerCase()),
          ),
        ),
        "X-Voyage-Model": client.model,
        "X-Voyage-Wrapper": `openclaw/${wrapperVersion}`,
      },
    };
    const provider = createVoyageEmbeddingProvider({
      sdk,
      headers: client.headers,
      model: client.model,
      outputDimension,
      maxInputTokens: VOYAGE_MAX_INPUT_TOKENS[client.model],
      maxInputsPerRequest: VOYAGE_MAX_INPUTS_PER_REQUEST,
    });
    return {
      provider,
      runtime: {
        id: "voyage",
        cacheKeyData: {
          provider: "voyage",
          baseUrl: client.baseUrl,
          model: client.model,
          ...(outputDimension !== undefined ? { outputDimension } : {}),
          headers: sanitizeEmbeddingCacheHeaders(client.headers, ["authorization"]),
        },
        batchEmbed: async (batch) => {
          const byCustomId = await runVoyageEmbeddingBatches({
            ...batch,
            client: batchClient,
            outputDimension,
            requests: batch.chunks.map((chunk, index) => ({
              custom_id: String(index),
              body: { input: chunk.text },
            })),
          });
          return mapBatchEmbeddingsByIndex(byCustomId, batch.chunks.length);
        },
      },
    };
  },
};
