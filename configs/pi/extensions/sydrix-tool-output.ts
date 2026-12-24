// Keeps what a tool returns small enough for the context of a local model.
//
// pi lets one result have 50 KB, about 15000 tokens. That is nearly all of a 16K context, and
// compaction cannot help, because it keeps the latest call together with its result. Here one
// result may take a quarter of the context, and those of one turn together three eighths. Only
// models of the provider "sydrix" are affected.
//
// To install it, copy this file to ~/.pi/agent/extensions/.
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";

const PROVIDER = "sydrix";
// Of UTF-8. English text and code have 3 to 4 bytes per token, Chinese has about 3.
const BYTES_PER_TOKEN = 3;
const LEAST_BYTES = 1500; // so that the model still sees what a further call returned

/** `text` cut to about `limit` bytes: the start of a file, both ends of anything else. */
export function shorten(text: string, limit: number, fromStart: boolean): string {
  const bytes = Buffer.from(text, "utf8");
  if (bytes.length <= limit) return text;
  const head = fromStart ? limit : Math.floor(limit / 3);
  const tail = limit - head;
  // A character that is cut in two decodes to U+FFFD at the seam.
  const start = bytes.subarray(0, head).toString("utf8").replace(/\uFFFD+$/, "");
  const end = tail > 0 ? bytes.subarray(bytes.length - tail).toString("utf8").replace(/^\uFFFD+/, "") : "";
  const hint = fromStart ? "read on with offset and limit" : "narrow the command, for example with grep or head";
  return `${start}\n\n[... ${bytes.length - limit} of ${bytes.length} bytes left out to fit the context; ${hint} ...]\n\n${end}`.trimEnd();
}

export default function (pi: ExtensionAPI) {
  let used = 0; // bytes of the results of this turn
  pi.on("turn_start", () => {
    used = 0;
  });
  pi.on("tool_result", (event, ctx) => {
    if (ctx.model?.provider !== PROVIDER) return;
    const context = ctx.model.contextWindow * BYTES_PER_TOKEN;
    let changed = false;
    const content = event.content.map((part) => {
      if (part.type !== "text") return part;
      const limit = Math.max(LEAST_BYTES, Math.min(context / 4, (context * 3) / 8 - used));
      const text = shorten(part.text, Math.floor(limit), event.toolName === "read");
      used += Buffer.byteLength(text, "utf8");
      changed ||= text !== part.text;
      return { ...part, text };
    });
    return changed ? { content } : undefined;
  });
}
