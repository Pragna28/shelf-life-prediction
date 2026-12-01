const API_URL = (
  import.meta.env.VITE_API_URL || ""
).replace(/\/$/, "");

const sleep = ms =>
  new Promise(resolve => setTimeout(resolve, ms));

let wakePromise = null;
let lastHealthyAt = 0;
const HEALTH_TTL = 60000;

async function request(path, options = {}, timeout = 15000) {
  const controller = new AbortController();

  const timer = setTimeout(
    () => controller.abort(),
    timeout
  );

  try {
    const response = await fetch(`${API_URL}${path}`, {
      ...options,
      signal: controller.signal
    });

    const body = await response.json().catch(() => null);

    return {
      ok: response.ok,
      status: response.status,
      body
    };
  } finally {
    clearTimeout(timer);
  }
}

export function wakeBackend(force = false) {
  if (!API_URL) {
    return Promise.reject(
      new Error("Backend API URL is not configured.")
    );
  }

  if (wakePromise) return wakePromise;

  if (!force && Date.now() - lastHealthyAt < HEALTH_TTL) {
    return Promise.resolve(true);
  }

  wakePromise = (async () => {
    const deadline = Date.now() + 180000;

    while (Date.now() < deadline) {
      try {
        const response = await request(
          "/health", { cache: "no-store" }, Math.min(60000, Math.max(1, deadline - Date.now()))
        );

        if (
          response.ok &&
          response.body?.status === "ok" &&
          response.body?.vision_model_loaded === true
        ) {
          lastHealthyAt = Date.now();
          return true;
        }
      } catch {
        // Render may still be starting.
      }

      await sleep(2500);
    }

    throw new Error(
      "The AI server is taking longer than expected. Please try again."
    );
  })().finally(() => {
    wakePromise = null;
  });

  return wakePromise;
}

export async function requestPrediction(formData) {
  await wakeBackend();

  for (let attempt = 0; attempt < 2; attempt++) {
    let response;

    try {
      response = await request(
        "/predict",
        {
          method: "POST",
          body: formData
        },
        90000
      );
    } catch {
      if (attempt === 0) {
        await sleep(3000);
        await wakeBackend(true);
        continue;
      }

      throw new Error(
        "Connection interrupted. Please try again."
      );
    }

    if (
      [502, 503, 504].includes(response.status) &&
      attempt === 0
    ) {
      await sleep(3000);
      await wakeBackend(true);
      continue;
    }

    if (!response.ok) {
      throw new Error(
        typeof response.body?.detail === "string"
          ? response.body.detail
          : `Prediction failed (HTTP ${response.status}).`
      );
    }

    if (!response.body) {
      throw new Error("Invalid prediction response.");
    }

    return response.body;
  }
}
