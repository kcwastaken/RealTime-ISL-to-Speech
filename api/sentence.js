const GEMINI_MODEL = "gemini-2.5-flash";

function fallbackSentence(words) {
  const joined = words.join(" ").trim();
  if (!joined) return "";
  const capitalized = joined.charAt(0).toUpperCase() + joined.slice(1);
  return /[.!?]$/.test(capitalized) ? capitalized : `${capitalized}.`;
}

function buildPrompt(words) {
  return (
    "You are an Indian Sign Language (ISL) translator. Convert the following sequence of recognized " +
    "ISL keywords into one fluent, natural, grammatically complete English sentence. " +
    "Infer missing pronouns, articles, and prepositions naturally.\n" +
    "Examples:\n" +
    "- ['Want', 'Water'] -> 'I want some water, please.'\n" +
    "- ['Where', 'Doctor'] -> 'Where is the doctor?'\n" +
    "- ['Help'] -> 'Can someone help me?'\n" +
    "- ['Doctor', 'Medicine'] -> 'The doctor gave medicine.'\n" +
    `Keywords: ${words.join(", ")}\n` +
    "Output ONLY the final English sentence, without quotation marks or explanations."
  );
}

function setCorsHeaders(res) {
  res.setHeader("Access-Control-Allow-Origin", "*");
  res.setHeader("Access-Control-Allow-Methods", "POST, OPTIONS");
  res.setHeader("Access-Control-Allow-Headers", "Content-Type");
}

module.exports = async function handler(req, res) {
  setCorsHeaders(res);

  if (req.method === "OPTIONS") {
    return res.status(204).end();
  }

  if (req.method !== "POST") {
    return res.status(405).json({ error: "Method not allowed" });
  }

  let body = req.body;
  if (typeof body === "string") {
    try {
      body = JSON.parse(body);
    } catch (_) {
      return res.status(400).json({ error: "Invalid JSON body" });
    }
  }

  const rawWords = Array.isArray(body?.words) ? body.words : [];
  const words = rawWords
    .map((w) => (typeof w === "string" ? w.trim() : ""))
    .filter(Boolean)
    .slice(0, 50);

  if (words.length === 0) {
    return res.status(400).json({ error: "Missing non-empty 'words' array" });
  }

  let sentence = "";
  const apiKey = process.env.GEMINI_API_KEY || process.env.GOOGLE_API_KEY;

  if (apiKey) {
    try {
      const endpoint = `https://generativelanguage.googleapis.com/v1beta/models/${GEMINI_MODEL}:generateContent`;
      const response = await fetch(endpoint, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          "x-goog-api-key": apiKey,
        },
        body: JSON.stringify({
          contents: [{ parts: [{ text: buildPrompt(words) }] }],
        }),
        signal: AbortSignal.timeout(8000),
      });

      if (response.ok) {
        const data = await response.json();
        const text = data?.candidates?.[0]?.content?.parts?.[0]?.text || "";
        sentence = text.trim().replace(/^["']+|["']+$/g, "");
      } else {
        console.error(`[Gemini] HTTP ${response.status}`);
      }
    } catch (err) {
      console.error("[Gemini] Request error:", err?.message || err);
    }
  }

  if (!sentence) {
    sentence = fallbackSentence(words);
  }

  return res.status(200).json({ sentence });
};
