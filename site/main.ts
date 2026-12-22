const $ = (id: string) => document.getElementById(id)!;
const input = $("input") as HTMLTextAreaElement;
const run = $("run") as HTMLButtonElement;
const result = $("result"),
  legend = $("legend"),
  status = $("status");
const repo = import.meta.env.VITE_REPO;
if (repo) {
  ($("repo") as HTMLAnchorElement).href = repo;
  $("repo").hidden = false;
}
const examples = {
  English:
    "Please contact Emma Wilson at emma.wilson@example.org or +1 202-555-0147. Send the package to 123 Example Street, Springfield.",
  Indonesia:
    "Rizky Pratama bekerja di PT Nusantara Digital dan akan menghadiri konferensi teknologi di Bandung pada 12 Januari 2027.",
  Invoice:
    "Invoice INV-2026-104 was issued by PT Merah Putih to Daniel Lee for Rp 2.500.000, with a 10% discount. Payment is due on 31 December 2026. Server IP: 192.0.2.42.",
  Identity:
    "Nama: Dewi Lestari; NIK: 0000004501900001; tanggal lahir: 05-01-1990; NPWP: 00.000.000.0-000.000; rekening: 000123456789.",
};
let name = "base",
  id = 0;
type Entity = { start: number; end: number; type: string };
function render(entities: Entity[]) {
  const chars = [...input.value],
    types = new Set<string>();
  let pos = 0;
  result.replaceChildren();
  for (const { start, end, type } of entities) {
    types.add(type);
    const mark = document.createElement("mark");
    mark.textContent = chars.slice(start, end).join("");
    mark.dataset.type = type;
    mark.dataset.start = String(start);
    mark.dataset.end = String(end);
    mark.className = "c" + ([...types].indexOf(type) % 6);
    const label = document.createElement("b");
    label.textContent = type.replaceAll("_", " ");
    mark.append(label);
    result.append(chars.slice(pos, start).join(""), mark);
    pos = end;
  }
  result.append(chars.slice(pos).join(""));
  legend.textContent = entities.length
    ? entities.length +
      (entities.length === 1 ? " entity" : " entities") +
      " · " +
      types.size +
      (types.size === 1 ? " type" : " types")
    : "No entities detected";
}
function reset() {
  for (const button of $("samples").querySelectorAll("button")) {
    const label = button.textContent as keyof typeof examples;
    button.setAttribute(
      "aria-pressed",
      String(input.value === examples[label]),
    );
  }
  id++;
  status.textContent = legend.textContent = "";
  result.textContent = input.value.trim()
    ? "Analyze to see highlights."
    : "Enter text to begin.";
  run.disabled = !input.value.trim();
  $("size").textContent = input.value.length.toLocaleString() + " / 10,000";
}
function failed() {
  status.textContent = "";
  result.textContent =
    "Could not load the model. Check your connection and try Analyze again.";
  run.disabled = false;
}
let worker: Worker | undefined;
function analyze() {
  reset();
  if (run.disabled) return;
  run.disabled = true;
  status.textContent = "Analyzing…";
  result.textContent = "";
  if (!worker) {
    worker = new Worker(new URL("./inference.ts", import.meta.url), {
      type: "module",
    });
    worker.onerror = () => {
      worker?.terminate();
      worker = undefined;
      failed();
    };
    worker.onmessage = ({ data }) => {
      if (data.id !== id) return;
      if (data.error) return failed();
      render(data.entities);
      status.textContent = name + " · " + data.ms.toFixed(1) + " ms";
      run.disabled = false;
    };
  }
  worker.postMessage({
    root: new URL(".", document.baseURI).href,
    id,
    name,
    text: input.value,
  });
}
for (const [label, text] of Object.entries(examples)) {
  const button = document.createElement("button");
  button.textContent = label;
  button.onclick = () => {
    input.value = text;
    analyze();
  };
  $("samples").append(button);
}
for (const button of document.querySelectorAll("#models button")) {
  button.addEventListener("click", () => {
    name = button.textContent!.toLowerCase();
    for (const item of button.parentElement!.children)
      item.setAttribute("aria-pressed", String(item === button));
    analyze();
  });
}
$("clear").onclick = () => {
  input.value = "";
  reset();
  input.focus();
};
input.oninput = reset;
run.onclick = analyze;
input.value = examples.Indonesia;
analyze();
