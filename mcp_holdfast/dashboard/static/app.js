"use strict";
// Text from tools is only ever set as textContent, never as HTML.

const $ = (selector, root = document) => root.querySelector(selector);
const token = $('meta[name="holdfast-token"]').content;
let show = "";
let last = "";

function el(tag, props = {}, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props)) {
    if (key === "data") Object.assign(node.dataset, value);
    else node[key] = value;
  }
  node.append(...children.filter((child) => child !== null && child !== undefined));
  return node;
}

function when(iso) {
  const time = new Date(iso);
  const today = new Date().toDateString() === time.toDateString();
  const options = { hour: "2-digit", minute: "2-digit", ...(today ? {} : { day: "numeric", month: "short" }) };
  return el("time", { dateTime: iso, title: time.toLocaleString() }, time.toLocaleString(undefined, options));
}

function box(label, text, extra = "") {
  return el("div", { className: "pair" }, el("span", {}, label), el("pre", { className: `text ${extra}`, tabIndex: -1 }, text));
}

function say(message) { $("#notice").textContent = message; }

async function act(action, body, button) {
  button.disabled = true;
  try {
    const response = await fetch(`/api/${action}`, {
      method: "POST",
      headers: { "Content-Type": "application/json", "X-Holdfast-Token": token },
      body: JSON.stringify(body),
    });
    say(response.ok ? "" : (await response.json()).error);
  } catch {
    say("The dashboard has stopped. Start it again, then reload this page.");
  }
  button.disabled = false;
  await refresh();
}

function heldCall(call) {
  const button = (label, action, className) => el("button", {
    className, textContent: label, data: { key: `${action} ${call.id}` },
    onclick: (event) => act(action, { id: call.id }, event.currentTarget),
  });
  return el("li", { className: "item" },
    el("div", { className: "body" },
      el("h3", { className: "id" }, call.tool),
      ...call.reasons.map((reason) => el("p", {}, `It ${reason}.`)),
      el("dl", {}, ...call.arguments.flatMap((argument) => [el("dt", {}, argument.name), el("dd", {}, argument.value)]))),
    el("div", { className: "actions" }, button("Allow once", "allow", ""), button("Refuse", "refuse", "")));
}

function confirmBlocked(tool) {
  const dialog = $("#confirm");
  $("h2", dialog).textContent = `Approve ${tool.shown_name}?`;
  $("p", dialog).textContent = "mcp-holdfast blocked it. The agent will read everything in it, including the parts listed here.";
  const reasons = tool.findings.filter((finding) => finding.blocks).map((finding) => finding.title);
  if (tool.changes.length) reasons.unshift("Changed since it was approved");
  $("ul", dialog).replaceChildren(...[...new Set(reasons)].map((reason) => el("li", {}, reason)));
  dialog.returnValue = "no";
  dialog.showModal();
  return new Promise((resolve) => {
    dialog.addEventListener("close", () => resolve(dialog.returnValue === "yes"), { once: true });
  });
}

function hiddenTool(tool) {
  const key = `${tool.server}/${tool.name}`;
  const approve = el("button", {
    textContent: "Approve", ariaLabel: `Approve ${key}`, data: { key: `approve ${key}` },
    onclick: async (event) => {
      const button = event.currentTarget;
      if (tool.blocked && !(await confirmBlocked(tool))) return;
      act("approve", { server: tool.server, name: tool.name, hash: tool.hash, force: tool.blocked }, button);
    },
  });
  const status = el("p", { className: `verdict ${tool.blocked ? "blocked" : "held"}` }, tool.blocked ? "Blocked" : "Needs approval");
  const changes = tool.changes.map((change) => el("div", { className: "compare" },
    box(`${change.where}, as you approved it`, change.before ?? "(nothing)"),
    box("As it is now", change.after ?? "(removed)", "new")));
  const findings = tool.findings.map((finding) => finding.evidence && finding.title.match(/message|comment|view/i)
    ? box(`${finding.title} in ${finding.where}. The agent would have read:`, finding.evidence, "reveal")
    : el("p", {}, `${finding.message[0].toUpperCase()}${finding.message.slice(1)}.`));
  return el("li", { className: "item" },
    el("div", { className: "body" },
      el("div", {}, el("h3", { className: "id" }, `${tool.server}/${tool.shown_name}`), status),
      ...(tool.changes.length ? changes : [el("p", {}, tool.description || "This tool has no description.")]),
      ...findings,
      tool.parameters.length ? el("details", { data: { key: `details ${key}` } },
        el("summary", {}, "Everything else in the definition"),
        el("div", { className: "stack" }, ...tool.parameters.map((part) => box(part.where, part.text)))) : null),
    el("div", { className: "actions" }, approve));
}

function historyRow(entry) {
  return el("tr", {},
    el("td", {}, when(entry.at)),
    el("td", { className: `verdict ${entry.group}` }, entry.decision),
    el("td", { className: "name" }, entry.tool),
    el("td", {}, entry.why));
}

function approvedTool(tool) {
  return el("li", { className: "item" },
    el("div", { className: "id" }, `${tool.server}/${tool.shown_name}`),
    el("div", { className: "actions" }, el("button", {
      textContent: "Take back", ariaLabel: `Take back approval of ${tool.server}/${tool.shown_name}`,
      data: { key: `revoke ${tool.server}/${tool.name}` },
      onclick: (event) => act("revoke", { server: tool.server, name: tool.name }, event.currentTarget),
    })));
}

function count(number, one, many) { return `${number} ${number === 1 ? one : many}`; }

function render(state) {
  // Keep the reader's place: open details, and the button that has focus.
  const open = new Set([...document.querySelectorAll("details[open]")].map((node) => node.dataset.key));
  const focused = document.activeElement?.dataset?.key;

  const parts = [];
  if (state.held.length) parts.push(count(state.held.length, "call", "calls"));
  if (state.tools.length) parts.push(count(state.tools.length, "tool", "tools"));
  const single = state.held.length + state.tools.length === 1;
  $("#lead").textContent = parts.length ? `${parts.join(" and ")} ${single ? "needs" : "need"} your decision` : "Nothing needs your decision";
  document.title = parts.length ? `(${state.held.length + state.tools.length}) mcp-holdfast` : "mcp-holdfast";
  $("#summary").textContent = `Tool calls in the last 24 hours: ${state.calls.allowed} allowed, ${state.calls.held} held and ${state.calls.blocked} blocked.`;

  for (const [id, items, draw] of [["held", state.held, heldCall], ["tools", state.tools, hiddenTool], ["approved", state.approved, approvedTool]]) {
    $(`#${id}`).hidden = !items.length;
    $(`#${id} ul`).replaceChildren(...items.map(draw));
  }
  $("#history tbody").replaceChildren(...state.history.map(historyRow));
  $("#history .scroll").hidden = !state.history.length;
  const empty = $("#history .empty");
  empty.hidden = state.history.length > 0;
  empty.textContent = show ? "No decisions of this kind yet." : "Decisions appear here once an agent connects to the gateway, or after mcp-holdfast scan.";

  for (const node of document.querySelectorAll("details")) node.open = open.has(node.dataset.key);
  if (focused) [...document.querySelectorAll("[data-key]")].find((node) => node.dataset.key === focused)?.focus();
}

async function refresh() {
  const wanted = show;
  try {
    const text = await (await fetch(`/api/state?show=${wanted}`)).text();
    if (wanted !== show) return;
    if ($("#notice").dataset.lost) { say(""); delete $("#notice").dataset.lost; }
    // Redrawing under an open dialog or for no reason would lose the reader's place.
    if (text === last || $("#confirm").open) return;
    render(JSON.parse(text));
    last = text;
  } catch {
    say("The dashboard has stopped. Start it again, then reload this page.");
    $("#notice").dataset.lost = "yes";
  }
}

// The marker behind the chosen filter. Its front edge leaves first and the back edge follows.
function pillGlide(group, active) {
  const pill = el("span", { className: "pill", ariaHidden: "true" });
  group.append(pill);
  let was = null;
  const place = () => {
    const on = active();
    const x = on.offsetLeft;
    if (was !== null) group.dataset.x = x < was ? "back" : "on";
    was = x;
    group.style.setProperty("--left", `${x}px`);
    group.style.setProperty("--right", `${group.clientWidth - x - on.offsetWidth}px`);
  };
  const jump = () => { // First paint and resize: no animation.
    delete group.dataset.ready;
    place();
    void pill.offsetWidth;
    group.dataset.ready = "";
  };
  jump();
  new ResizeObserver(jump).observe(group);
  return place;
}

const filters = $("#history fieldset");
$('input[value=""]', filters).checked = true;
const moveMarker = pillGlide(filters, () => $("input:checked", filters).parentElement);
for (const input of document.querySelectorAll('input[name="show"]')) {
  input.addEventListener("change", () => { show = input.value; moveMarker(); refresh(); });
}
refresh();
setInterval(() => { if (!document.hidden) refresh(); }, 2000);
document.addEventListener("visibilitychange", () => { if (!document.hidden) refresh(); });
