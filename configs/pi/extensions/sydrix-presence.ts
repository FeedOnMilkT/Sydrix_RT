// Tells the Sydrix server that pi is open, so that it frees the memory of the model once pi is gone.
//
// pi holds a connection to the server for as long as a model of the provider "sydrix" is chosen.
// macOS closes it with the process, so the server notices however pi ends: by /quit, with its
// window, or by a crash. `pi -p` holds none: it would unload the model after every single answer.
//
// To install it, copy this file to ~/.pi/agent/extensions/.
import http from "node:http";
import type { ExtensionAPI } from "@earendil-works/pi-coding-agent";

const PROVIDER = "sydrix";

export default function (pi: ExtensionAPI) {
  let held: http.ClientRequest | undefined;

  const leave = () => {
    held?.destroy();
    held = undefined;
  };
  const follow = (model: { provider: string; baseUrl: string } | undefined, interactive: boolean) => {
    if (!interactive || model?.provider !== PROVIDER) return leave();
    if (held) return;
    const url = new URL("/sydrix/presence", model.baseUrl);
    if (url.protocol !== "http:") return;
    const request = http.get(url, { agent: false }, (reply) => reply.resume());
    request.on("socket", (socket) => socket.unref()); // does not keep pi from ending
    request.on("error", () => {}); // no server yet: the next prompt tries again
    request.on("close", () => {
      if (held === request) held = undefined;
    });
    held = request;
  };

  pi.on("session_start", (_event, ctx) => follow(ctx.model, ctx.hasUI));
  pi.on("model_select", (event, ctx) => follow(event.model, ctx.hasUI));
  pi.on("turn_start", (_event, ctx) => follow(ctx.model, ctx.hasUI));
  pi.on("session_shutdown", leave);
}
