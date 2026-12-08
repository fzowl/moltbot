import { formatErrorMessage } from "openclaw/plugin-sdk/error-runtime";
import {
  extractEmbeddingUsage,
  withRemoteHttpResponse,
  type MemoryEmbeddingProvider,
  type RemoteEmbeddingClient,
} from "openclaw/plugin-sdk/memory-core-host-engine-embeddings";
import { createProviderHttpError } from "openclaw/plugin-sdk/provider-http";
import {
  readResponseTextPrefix,
  readResponseWithLimit,
} from "openclaw/plugin-sdk/response-limit-runtime";
import type { VoyageAIClient } from "voyageai";

type CallOptions = NonNullable<Parameters<MemoryEmbeddingProvider["embed"]>[1]>;

const ERROR_BODY_MAX_BYTES = 8 * 1024;
const RESPONSE_MAX_BYTES = 64 * 1024 * 1024;
// OpenClaw's memory retry loop and the caller's abort signal own retries and deadlines; the SDK
// only needs a finite ceiling and must not retry on its own. The SDK clears its timer only when
// fetch settles, so an aborted request keeps the timer (and a short-lived CLI) alive until then.
const REQUEST_TIMEOUT_SECONDS = 600;

/** Send the SDK's HTTP requests through OpenClaw's SSRF-guarded, proxy-aware remote fetch. */
export function createGuardedVoyageFetch(client: RemoteEmbeddingClient): typeof fetch {
  return async (input, init) => {
    try {
      return await withRemoteHttpResponse({
        url: input instanceof Request ? input.url : String(input),
        init,
        signal: init?.signal ?? undefined,
        ssrfPolicy: client.ssrfPolicy,
        fetchImpl: client.fetchImpl,
        resolveRequestHeaders: client.resolveRequestHeaders,
        onResponse: async (res) => {
          if (res.ok) {
            const bytes = await readResponseWithLimit(res, RESPONSE_MAX_BYTES, {
              onOverflow: ({ maxBytes }) =>
                new Error(`voyage embeddings response exceeds ${maxBytes} bytes`),
            });
            return new Response(new Uint8Array(bytes), {
              status: res.status,
              statusText: res.statusText,
              headers: res.headers,
            });
          }
          // Error bodies only feed the message, so they get the small provider-error cap. A cut
          // JSON body is relabeled as text: the SDK would otherwise fail to parse it and drop the
          // status the retry policy needs.
          const { text, truncated } = await readResponseTextPrefix(res, ERROR_BODY_MAX_BYTES);
          const headers = new Headers(res.headers);
          if (truncated) {
            headers.set("content-type", "text/plain");
          }
          return new Response(text, { status: res.status, statusText: res.statusText, headers });
        },
      });
    } catch (error) {
      if (init?.signal?.aborted) {
        throw error;
      }
      // The SDK keeps only a rejected fetch's message. Fold the cause chain into it so the memory
      // retry and batch-split policy still see `fetch failed | other side closed | UND_ERR_SOCKET`.
      throw Object.assign(new Error(formatErrorMessage(error)), { cause: error });
    }
  };
}

function invalidResponse(label: string, condition: string): Error {
  return Object.assign(new Error(`${label}: ${condition}`), { code: "INVALID_EMBEDDING_RESPONSE" });
}

/** Validate the SDK response and return vectors in request order. */
function readVectors(
  data: Array<{ embedding?: number[]; index?: number }> | undefined,
  expectedCount: number,
  label: string,
): number[][] {
  if (!Array.isArray(data)) {
    throw invalidResponse(label, "missing data array");
  }
  if (data.length !== expectedCount) {
    throw invalidResponse(label, `expected ${expectedCount} vectors, got ${data.length}`);
  }
  const vectors: number[][] = [];
  for (const [position, entry] of data.entries()) {
    const index = entry?.index ?? position;
    if (!Array.isArray(entry?.embedding) || entry.embedding.length === 0) {
      throw invalidResponse(label, `missing embedding array at position ${position}`);
    }
    if (!entry.embedding.every((value) => Number.isFinite(value))) {
      throw invalidResponse(label, `non-finite coordinate at position ${position}`);
    }
    if (!Number.isInteger(index) || index < 0 || index >= expectedCount || vectors[index]) {
      throw invalidResponse(label, `invalid index at position ${position}`);
    }
    vectors[index] = entry.embedding;
  }
  return vectors;
}

/** Turn an SDK HTTP error into the provider error the memory retry policy understands. */
async function toProviderError(
  error: unknown,
  label: string,
  headers: Record<string, string>,
  signal?: AbortSignal,
) {
  if (signal?.aborted) {
    return signal.reason ?? error;
  }
  // SAFETY: the SDK throws VoyageAIError (statusCode/body/rawResponse); the fields are probed below.
  const failure = error as {
    statusCode?: unknown;
    body?: unknown;
    rawResponse?: { headers?: Headers };
  } | null;
  if (typeof failure?.statusCode !== "number") {
    return error;
  }
  if (failure.statusCode < 400) {
    return invalidResponse(label, "malformed JSON response");
  }
  const body = typeof failure.body === "string" ? failure.body : JSON.stringify(failure.body ?? {});
  return await createProviderHttpError(
    new Response(body, { status: failure.statusCode, headers: failure.rawResponse?.headers }),
    label,
    { requestHeaders: headers, signal, maxBodyBytes: ERROR_BODY_MAX_BYTES },
  );
}

/** Embedding provider that sends every request through the official Voyage SDK client. */
export function createVoyageEmbeddingProvider(params: {
  sdk: VoyageAIClient;
  /** Request headers, so provider error text can redact echoed credentials. */
  headers: Record<string, string>;
  model: string;
  outputDimension?: number;
  maxInputTokens?: number;
  maxInputsPerRequest: number;
}): MemoryEmbeddingProvider {
  const { sdk, model, outputDimension } = params;
  const embedMany = async (input: string[], options?: CallOptions): Promise<number[][]> => {
    if (input.length === 0) {
      return [];
    }
    const label = `voyage embeddings failed (model: ${model}, batch size: ${input.length})`;
    let response;
    try {
      response = await sdk.embed(
        {
          model,
          input,
          inputType: options?.inputType === "query" ? "query" : "document",
          ...(outputDimension !== undefined ? { outputDimension } : {}),
        },
        {
          abortSignal: options?.signal,
          maxRetries: 0,
          timeoutInSeconds: REQUEST_TIMEOUT_SECONDS,
        },
      );
    } catch (error) {
      throw await toProviderError(error, label, params.headers, options?.signal);
    }
    const vectors = readVectors(response.data, input.length, label);
    options?.onUsage?.(
      extractEmbeddingUsage({ usage: { total_tokens: response.usage?.totalTokens } }),
    );
    return vectors;
  };

  return {
    id: "voyage",
    model,
    ...(params.maxInputTokens !== undefined ? { maxInputTokens: params.maxInputTokens } : {}),
    maxInputsPerRequest: params.maxInputsPerRequest,
    embed: async (input, options) => {
      const [vec] = await embedMany([typeof input === "string" ? input : input.text], options);
      return vec ?? [];
    },
    embedBatch: async (inputs, options) => {
      const texts = inputs.map((input) => (typeof input === "string" ? input : input.text));
      if (options?.inputType === "query") {
        return await Promise.all(
          texts.map(async (text) => (await embedMany([text], options))[0] ?? []),
        );
      }
      return await embedMany(texts, options);
    },
  };
}
