import assert from "node:assert/strict";
import { createServer, type IncomingHttpHeaders } from "node:http";
import { text } from "node:stream/consumers";
import { createDeferred } from "openclaw/plugin-sdk/extension-shared";
import { requestUrl } from "openclaw/plugin-sdk/test-env";
import { awaitGateBeforeSettlement, withinTest } from "openclaw/plugin-sdk/test-fixtures";
import { afterEach, expect, it, onTestFinished, vi } from "vitest";
import { listenOnLoopback } from "../test-support/hanging-loopback-server.js";
import { createStreamingResponse } from "../test-support/streaming-error-response.js";
import { runVoyageEmbeddingBatches } from "./embedding-batch.js";
import { voyageMemoryEmbeddingProviderAdapter } from "./memory-embedding-adapter.js";

type VoyageBatchOptions = Parameters<typeof runVoyageEmbeddingBatches>[0];
const batchResponses = {
  files: { id: "input-0" },
  batches: { id: "batch-0", status: "in_progress" },
  "batches/batch-0": { id: "batch-0", status: "completed", output_file_id: "output-0" },
  "files/output-0/content": {
    custom_id: "req-0",
    response: { status_code: 200, body: { data: [{ embedding: [1, 2] }] } },
  },
};

type BatchPath = keyof typeof batchResponses | "files/error-0/content";
function stubBatchFetch(overrides: Partial<Record<BatchPath, Response>> = {}) {
  const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
    const path = new URL(requestUrl(input)).pathname.replace(/^\/v1\//, "");
    assert(!["files", "batches"].includes(path) || init?.method === "POST");
    const response = Object.entries(overrides).find(([key]) => key === path)?.[1];
    const data = Object.entries(batchResponses).find(([key]) => key === path)?.[1];
    assert(response || data, `unexpected Voyage batch request: ${path}`);
    return response ?? Response.json(data);
  });
  vi.stubGlobal("fetch", fetchMock);
  return fetchMock;
}

function runBatch(overrides: Partial<VoyageBatchOptions> = {}) {
  return runVoyageEmbeddingBatches({
    client: {
      baseUrl: "https://api.voyageai.test/v1",
      headers: { authorization: "Bearer fixture-voyage" },
      model: "voyage-3",
    },
    agentId: "main",
    requests: [{ custom_id: "req-0", body: { input: "hello" } }],
    wait: true,
    pollIntervalMs: 1,
    timeoutMs: 60_000,
    concurrency: 1,
    ...overrides,
  });
}

async function serve(replies: Record<string, unknown>) {
  const received: [path: string, body: unknown][] = [];
  const headers: IncomingHttpHeaders[] = [];
  const server = createServer((request, response) => {
    void text(request)
      .then((body) => {
        const url = new URL(request.url ?? "", "http://localhost");
        assert.equal(url.search, `?${tenantQuery}`);
        assert.equal(request.headers.authorization, authorization);
        const path = url.pathname.replace(/^\/tenant\/v1\//, "");
        const json = request.headers["content-type"]?.includes("application/json");
        received.push([path, json && body ? JSON.parse(body) : undefined]);
        headers.push(request.headers);
        const result = replies[path];
        assert(result, `unexpected embedding endpoint: ${url.pathname}`);
        response.setHeader("content-type", "application/json");
        response.end(JSON.stringify(result));
      })
      .catch(() => response.destroy());
  });
  onTestFinished(() => server[Symbol.asyncDispose]());
  const port = await listenOnLoopback(server);
  return { baseUrl: `http://127.0.0.1:${port}/tenant/v1/?${tenantQuery}#local`, received, headers };
}

const tenantQuery = "api-version=2024-10-21&tenant=beta";
const authorization = "Bearer voyage-loopback-key";
const completedWithError = { ...batchResponses["batches/batch-0"], error_file_id: "error-0" };
const batchError = {
  custom_id: "req-0",
  response: { status_code: 500, message: "provider rejected request" },
};

afterEach(() => {
  vi.useRealTimers();
  vi.restoreAllMocks();
  vi.unstubAllGlobals();
});

it.each([
  ["batches/batch-0", 200, /voyage-batch-status: JSON response exceeds \d+ bytes/],
  [
    "files/error-0/content",
    200,
    /voyage batch batch-0 completed: error file unavailable: voyage batch error file content exceeds \d+ bytes/,
  ],
  ["batches/batch-0", 500, { name: "ProviderHttpError", status: 500, statusCode: 500 }],
] as const)("bounds %s streams with HTTP %i", async (stage, status, error) => {
  const streamed = createStreamingResponse({
    status,
    chunkCount: 20,
    chunkSize: 1024 * 1024,
    headers: { "content-type": "application/json" },
  });
  stubBatchFetch({
    [stage]: streamed.response,
    ...(stage === "files/error-0/content" ? { batches: Response.json(completedWithError) } : {}),
  });
  const expected = error instanceof RegExp ? { message: expect.stringMatching(error) } : error;
  await expect(runBatch()).rejects.toMatchObject(expected);
  expect(streamed.getReadCount()).toBeLessThan(20);
  expect(streamed.wasCanceled()).toBe(true);
});

it("preserves real default requests, grouping, and configured query parameters", async () => {
  const vectors = [
    [7, 11],
    [13, 17],
  ];
  const { baseUrl, received } = await serve({
    embeddings: {
      data: vectors.map((embedding, index) => ({ index, embedding })),
    },
  });
  const { provider } = await voyageMemoryEmbeddingProviderAdapter.create({
    config: {},
    provider: "voyage",
    model: "voyage/voyage-3",
    fallback: "none",
    remote: { baseUrl, apiKey: "voyage-loopback-key" },
  });
  assert(provider, "expected configured Voyage embedding provider");
  expect(provider.maxInputTokens).toBe(32000);
  await expect(provider.embedBatch([{ text: "first" }, "second"])).resolves.toEqual(vectors);
  expect(received).toEqual([
    ["embeddings", { model: "voyage-3", input: ["first", "second"], input_type: "document" }],
  ]);
});

it("sends the requested output dimension and documented limits for the default model", async () => {
  const { baseUrl, received } = await serve({
    embeddings: { data: [{ index: 0, embedding: [7, 11] }] },
  });
  const { provider } = await voyageMemoryEmbeddingProviderAdapter.create({
    config: {},
    provider: "voyage",
    model: "voyage-4-large",
    fallback: "none",
    dimensions: 512,
    remote: { baseUrl, apiKey: "voyage-loopback-key" },
  });
  assert(provider, "expected configured Voyage embedding provider");
  expect(provider.maxInputTokens).toBe(32000);
  expect(provider.maxInputsPerRequest).toBe(1000);
  await provider.embed("question", { inputType: "query" });
  expect(received).toEqual([
    [
      "embeddings",
      { model: "voyage-4-large", input: ["question"], input_type: "query", output_dimension: 512 },
    ],
  ]);
});

it("sends the requested output dimension in the batch request parameters", async () => {
  const { baseUrl, received } = await serve(batchResponses);
  await runBatch({
    outputDimension: 256,
    client: {
      baseUrl,
      headers: { Authorization: authorization },
      model: "voyage-4-large",
      ssrfPolicy: { allowedHostnames: ["127.0.0.1"] },
    },
  });
  assert(received[1], "expected batch submission request");
  expect(received[1][1]).toMatchObject({
    request_params: { model: "voyage-4-large", input_type: "document", output_dimension: 256 },
  });
});

it.each([
  ["an Atlas key", "al-fixture-key", {}, undefined, "https://ai.mongodb.com/v1"],
  ["a standard key", "pa-fixture-key", {}, undefined, "https://api.voyageai.com/v1"],
  [
    "an Atlas key with an explicit remote base URL",
    "al-fixture-key",
    {},
    "https://voyage.example/remote/v1",
    "https://voyage.example/remote/v1",
  ],
  [
    "an Atlas key with an explicit provider base URL",
    "al-fixture-key",
    { models: { providers: { voyage: { baseUrl: "https://voyage.example/provider/v1" } } } },
    undefined,
    "https://voyage.example/provider/v1",
  ],
] as const)(
  "selects the default host from the key for %s",
  async (_name, apiKey, config, baseUrl, expected) => {
    const { runtime } = await voyageMemoryEmbeddingProviderAdapter.create({
      config: config as never,
      provider: "voyage",
      model: "voyage-4-large",
      fallback: "none",
      remote: { apiKey, ...(baseUrl ? { baseUrl } : {}) },
    });
    expect(runtime?.cacheKeyData).toMatchObject({ baseUrl: expected });
  },
);

it("sends the SDK identity and Voyage metadata headers, keeping caller headers", async () => {
  const { baseUrl, received, headers } = await serve({
    embeddings: { data: [{ index: 0, embedding: [7, 11] }] },
    ...batchResponses,
    "files/output-0/content": {
      custom_id: "0",
      response: { status_code: 200, body: { data: [{ embedding: [1, 2] }] } },
    },
  });
  const { provider, runtime } = await voyageMemoryEmbeddingProviderAdapter.create({
    config: {},
    provider: "voyage",
    model: "voyage/voyage-4-lite",
    fallback: "none",
    // The SDK owns the model header; a caller value must not override it.
    remote: {
      baseUrl,
      apiKey: "voyage-loopback-key",
      headers: { "x-voyage-model": "other", "x-tenant": "beta" },
    },
  });
  assert(provider && runtime?.batchEmbed, "expected Voyage provider with batch support");
  await provider.embed("hello");
  await runtime.batchEmbed({
    chunks: [{ text: "hello" }],
    agentId: "main",
    wait: true,
    pollIntervalMs: 1,
    timeoutMs: 60_000,
    concurrency: 1,
  } as never);

  expect(received[0]?.[1]).toMatchObject({ model: "voyage-4-lite" });
  expect(received.length).toBeGreaterThan(1);
  for (const [index, sent] of headers.entries()) {
    expect(sent["x-voyage-model"]).toBe("voyage-4-lite");
    expect(sent["x-voyage-wrapper"]).toMatch(/^openclaw\/\S+$/u);
    expect(sent["x-tenant"]).toBe("beta");
    // Embeddings go through the SDK; the Batch API has no SDK support and uses plain REST.
    const userAgent = sent["user-agent"] ?? "";
    if (index === 0) {
      expect(userAgent).toMatch(/^voyageai-typescript\/\d/u);
    } else {
      expect(userAgent).not.toMatch(/^voyageai/u);
    }
  }
});

it("lets the SDK choose the Atlas host for al- keys on the wire", async () => {
  const fetchMock = vi.fn(async (_input: RequestInfo | URL) =>
    Response.json({ data: [{ index: 0, embedding: [7, 11] }], usage: { total_tokens: 3 } }),
  );
  vi.stubGlobal("fetch", fetchMock);
  const { provider } = await voyageMemoryEmbeddingProviderAdapter.create({
    config: {},
    provider: "voyage",
    model: "voyage-4-large",
    fallback: "none",
    remote: { apiKey: "al-fixture-key" },
  });
  assert(provider, "expected Voyage provider");
  const onUsage = vi.fn();
  await expect(provider.embed("hello", { onUsage })).resolves.toEqual([7, 11]);
  const [requested] = fetchMock.mock.calls[0] ?? [];
  assert(requested, "expected a fetch call");
  expect(requestUrl(requested)).toBe("https://ai.mongodb.com/v1/embeddings");
  expect(onUsage).toHaveBeenCalledWith({ promptTokens: 3, totalTokens: 3 });
});

it("reports Voyage API errors with status and detail", async () => {
  vi.stubGlobal(
    "fetch",
    vi.fn(async () =>
      Response.json(
        { detail: "Model nope is not supported." },
        { status: 400, headers: { "x-request-id": "req-1" } },
      ),
    ),
  );
  const { provider } = await voyageMemoryEmbeddingProviderAdapter.create({
    config: {},
    provider: "voyage",
    model: "nope",
    fallback: "none",
    remote: { apiKey: "pa-fixture-key" },
  });
  assert(provider, "expected Voyage provider");
  await expect(provider.embed("hello")).rejects.toMatchObject({
    status: 400,
    message: expect.stringContaining(
      "voyage embeddings failed (model: nope, batch size: 1) (400): Model nope is not supported.",
    ),
  });
});

it("keeps the status of an oversized JSON error body", async () => {
  vi.stubGlobal(
    "fetch",
    vi.fn(async () =>
      Response.json(
        { detail: "x".repeat(32 * 1024) },
        { status: 429, headers: { "retry-after": "2" } },
      ),
    ),
  );
  const { provider } = await voyageMemoryEmbeddingProviderAdapter.create({
    config: {},
    provider: "voyage",
    model: "voyage-4-large",
    fallback: "none",
    remote: { apiKey: "pa-fixture-key" },
  });
  assert(provider, "expected Voyage provider");
  await expect(provider.embed("hello")).rejects.toMatchObject({ status: 429 });
});

it("keeps the transport error cause in the message the retry policy reads", async () => {
  vi.stubGlobal(
    "fetch",
    vi.fn(async () => {
      throw new TypeError("fetch failed", {
        cause: Object.assign(new Error("other side closed"), { code: "UND_ERR_SOCKET" }),
      });
    }),
  );
  const { provider } = await voyageMemoryEmbeddingProviderAdapter.create({
    config: {},
    provider: "voyage",
    model: "voyage-4-large",
    fallback: "none",
    remote: { apiKey: "pa-fixture-key" },
  });
  assert(provider, "expected Voyage provider");
  await expect(provider.embed("hello")).rejects.toThrow(
    /fetch failed \| other side closed \| UND_ERR_SOCKET/u,
  );
});

it("refuses local Voyage models", async () => {
  await expect(
    voyageMemoryEmbeddingProviderAdapter.create({
      config: {},
      provider: "voyage",
      model: "voyage-4-nano",
      fallback: "none",
      remote: { apiKey: "pa-fixture-key" },
    }),
  ).rejects.toThrow("voyage-4-nano is a local model and is not served by the Voyage API");
});

it.each(["output", "error"] as const)("preserves real batch %s requests", async (kind) => {
  const { baseUrl, received } = await serve({
    ...batchResponses,
    ...(kind === "error" ? { "batches/batch-0": completedWithError } : {}),
    "files/error-0/content": batchError,
  });
  const result = runBatch({
    client: {
      baseUrl,
      headers: { Authorization: authorization },
      model: "voyage-3",
      ssrfPolicy: { allowedHostnames: ["127.0.0.1"] },
    },
  });
  if (kind === "output") {
    await expect(result).resolves.toEqual(new Map([["req-0", [1, 2]]]));
  } else {
    await expect(result).rejects.toThrow(
      "voyage batch batch-0 completed: provider rejected request",
    );
  }

  const paths = ["files", "batches", "batches/batch-0", `files/${kind}-0/content`];
  expect(received.map(([path]) => path)).toEqual(paths);
  assert(received[1], "expected batch submission request");
  expect(received[1][1]).toMatchObject({
    endpoint: "/v1/embeddings",
    request_params: { model: "voyage-3", input_type: "document" },
  });
});

it("clamps polling and avoids status fetch after expiry", async ({ signal }) => {
  vi.useFakeTimers();
  vi.setSystemTime(0);
  const fetchMock = stubBatchFetch();
  const nowSpy = vi.spyOn(performance, "now");
  const polling = createDeferred<void>();
  const result = runBatch({
    pollIntervalMs: 2_000,
    timeoutMs: 1_000,
    debug: (message) => {
      if (message === "memory embeddings: voyage batch created") {
        nowSpy.mockReturnValueOnce(0).mockReturnValue(500);
      }
      if (message.startsWith("voyage batch batch-0 in_progress; waiting ")) {
        polling.resolve();
      }
    },
  });
  const rejection = expect(result).rejects.toThrow("voyage batch batch-0 timed out after 1000ms");
  const settled = Promise.allSettled([result, rejection]);
  try {
    // The polling owner logs immediately before arming its wait; submission may span I/O turns.
    await withinTest(
      awaitGateBeforeSettlement(polling.promise, result, "Voyage batch settled before polling"),
      signal,
    );
    nowSpy.mockReturnValue(1_000);
    await vi.advanceTimersByTimeAsync(500);
    await withinTest(rejection, signal);
    expect(fetchMock.mock.calls.some(([url]) => requestUrl(url).endsWith("/batches/batch-0"))).toBe(
      false,
    );
  } finally {
    nowSpy.mockReturnValue(1_000);
    try {
      await vi.runOnlyPendingTimersAsync();
    } finally {
      await settled;
    }
  }
});
