let cachedEnabled: boolean | null = null;

/**
 * Checks whether server-side cloud Gemini AI is explicitly enabled (ENABLE_AI=true).
 * Defaults safely to false so shared apps consume 0 tokens.
 */
export async function isCloudAIEnabled(): Promise<boolean> {
  if (cachedEnabled !== null) return cachedEnabled;
  try {
    const res = await fetch('/api/ai/status');
    if (!res.ok) {
      cachedEnabled = false;
      return false;
    }
    const data = await res.json();
    cachedEnabled = Boolean(data?.enabled);
    return cachedEnabled;
  } catch {
    cachedEnabled = false;
    return false;
  }
}
