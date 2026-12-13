/** Server-side proxy for the CosmicWatch FastAPI backend.
 *
 * When NEXT_PUBLIC_API_URL is a localhost address (local dev / sandbox preview),
 * the browser cannot reach the Python service directly — the fetch would execute
 * on the *visitor's* machine, not where the backend runs. This catch-all route
 * forwards requests server-side instead:
 *
 *   browser → /api/proxy/health  →  Next server  →  http://127.0.0.1:8000/health
 *
 * In production (NEXT_PUBLIC_API_URL is a hosted https URL) the client calls the
 * backend directly and this proxy is never used.
 *
 * Read-only passthrough for prediction + info endpoints; no training routes.
 */

const BACKEND = (process.env.API_URL ?? "http://127.0.0.1:8000").replace(/\/$/, "");

const ALLOWED = ["GET", "POST"] as const;

async function forward(request: Request, path: string[]) {
  if (!ALLOWED.includes(request.method as (typeof ALLOWED)[number])) {
    return Response.json({ detail: "Method not allowed by proxy." }, { status: 405 });
  }
  const target = `${BACKEND}/${path.join("/")}${new URL(request.url).search}`;
  let body: string | undefined;
  if (request.method === "POST") {
    body = await request.text();
    if (body.length > 5_000_000) {
      return Response.json({ detail: "Payload too large." }, { status: 413 });
    }
  }
  try {
    const res = await fetch(target, {
      method: request.method,
      headers: { "Content-Type": "application/json" },
      body,
      signal: AbortSignal.timeout(25_000),
      cache: "no-store",
    });
    const text = await res.text();
    return new Response(text, {
      status: res.status,
      headers: { "Content-Type": "application/json", "x-cosmicwatch-proxy": "1" },
    });
  } catch (err) {
    return Response.json(
      {
        detail: `The dashboard server could not reach the CosmicWatch API at ${BACKEND}. Start it with: uvicorn src.api.main:app --port 8000`,
      },
      { status: 502 },
    );
  }
}

type Ctx = { params: Promise<{ path?: string[] }> };

export async function GET(request: Request, ctx: Ctx) {
  const { path } = await ctx.params;
  return forward(request, path ?? []);
}

export async function POST(request: Request, ctx: Ctx) {
  const { path } = await ctx.params;
  return forward(request, path ?? []);
}
