const REPOSITORY = "nekoyukke/nano_cust";
const BRANCH = "main";
const API = `https://api.github.com/repos/${REPOSITORY}`;
const PYODIDE_URL = "https://cdn.jsdelivr.net/pyodide/v0.27.2/full/pyodide.mjs";

const source = document.querySelector("#source");
const output = document.querySelector("#output");
const lineNumbers = document.querySelector("#lineNumbers");
const examples = document.querySelector("#exampleSelect");
const repoStatus = document.querySelector("#repoStatus");
const runButton = document.querySelector("#runButton");
const checkButton = document.querySelector("#checkButton");
const forceType = document.querySelector("#forceType");
const statusDot = document.querySelector("#statusDot");

const welcome = `// nano_cust Playground\n// 「コンパイルして保存」を押すと Scratch 3 プロジェクト (.sb3) を作れます。\n\nsprite Main {\n    fn main() -> int {\n        Move(80, 40);\n        return 0;\n    }\n}\n`;
let pyodide;
let exampleSources = new Map([["welcome", welcome]]);

function setOutput(message, kind = "") {
  output.textContent = message;
  statusDot.className = `dot ${kind}`;
}
function updateLines() {
  const count = source.value.split("\n").length;
  lineNumbers.textContent = Array.from({ length: count }, (_, i) => i + 1).join("\n");
}
function setButtons(disabled) { runButton.disabled = disabled; checkButton.disabled = disabled; }
function githubHeaders() { return { Accept: "application/vnd.github+json" }; }

async function fetchJson(url) {
  const response = await fetch(url, { headers: githubHeaders() });
  if (!response.ok) throw new Error(`GitHub API: ${response.status} ${response.statusText}`);
  return response.json();
}

async function loadCompiler() {
  repoStatus.textContent = "GitHub からコンパイラを取得中…";
  const tree = await fetchJson(`${API}/git/trees/${BRANCH}?recursive=1`);
  const pythonFiles = tree.tree.filter((item) => item.type === "blob" && (item.path === "main.py" || item.path.startsWith("src/")) && item.path.endsWith(".py"));
  const samples = tree.tree.filter((item) => item.type === "blob" && item.path.startsWith("examples/") && item.path.endsWith(".nc"));
  if (!pythonFiles.some((file) => file.path === "main.py")) throw new Error("main.py がリポジトリに見つかりません。");

  // GitHub REST API の blob エンドポイントで、実行に必要な Python ソースを全て読む。
  const files = await Promise.all(pythonFiles.map(async (file) => {
    const blob = await fetchJson(`${API}/git/blobs/${file.sha}`);
    return [file.path, decodeURIComponent(escape(atob(blob.content.replace(/\n/g, ""))))];
  }));
  const sampleFiles = await Promise.all(samples.map(async (file) => {
    const blob = await fetchJson(`${API}/git/blobs/${file.sha}`);
    return [file.path, decodeURIComponent(escape(atob(blob.content.replace(/\n/g, ""))))];
  }));
  for (const [path, text] of sampleFiles) {
    const name = path.replace(/^examples\//, "").replace(/\.nc$/, "");
    exampleSources.set(name, text);
    examples.add(new Option(name, name));
  }

  repoStatus.textContent = "ブラウザ内ランタイムを起動中…";
  const { loadPyodide } = await import(PYODIDE_URL);
  pyodide = await loadPyodide();
  const workdir = "/home/pyodide/nano_cust_playground";
  if (!pyodide.FS.analyzePath(workdir).exists) pyodide.FS.mkdirTree(workdir);
  pyodide.FS.chdir(workdir);
  for (const [path, text] of files) {
    try {
      const parts = path.split("/");
      parts.pop();
      const directory = `${workdir}/${parts.join("/")}`;
      if (parts.length && !pyodide.FS.analyzePath(directory).exists) pyodide.FS.mkdirTree(directory);
      pyodide.FS.writeFile(path, text, { encoding: "utf8" });
    } catch (error) {
      throw new Error(`ファイル展開中に失敗: ${path} (${error.name || error})`);
    }
  }
  try { pyodide.runPython("import sys; sys.path.insert(0, '.')"); }
  catch (error) { throw new Error(`Python 初期化中に失敗: ${error.name || error}`); }
  repoStatus.textContent = `準備完了 · ${pythonFiles.length} ファイルを GitHub API から読込み`;
  setOutput("準備できました。\nコードを書いてコンパイルできます。", "ready");
  setButtons(false);
}

async function compile(checkOnly) {
  if (!pyodide) return;
  setButtons(true);
  setOutput(checkOnly ? "構文と型を確認中…" : "Scratch プロジェクトを生成中…");
  try {
    pyodide.FS.writeFile("playground.nc", source.value, { encoding: "utf8" });
    const result = await pyodide.runPythonAsync(`
import traceback
from pathlib import Path
from main import compile_source
try:
    generated = compile_source(Path("playground.nc"), Path("playground.sb3"), check_only=${checkOnly ? "True" : "False"}, force_type=${forceType.checked ? "True" : "False"})
    result = {"ok": True, "message": "構文・型チェックに成功しました。" if ${checkOnly ? "True" : "False"} else "Scratch プロジェクトを生成しました。"}
except Exception:
    result = {"ok": False, "message": traceback.format_exc()}
result
    `);
    const data = result.toJs({ dict_converter: Object.fromEntries });
    result.destroy?.();
    if (!data.ok) throw new Error(data.message);
    if (!checkOnly) {
      const bytes = pyodide.FS.readFile("playground.sb3");
      const link = document.createElement("a");
      link.href = URL.createObjectURL(new Blob([bytes], { type: "application/x.scratch.sb3" }));
      link.download = "nano_cust-project.sb3";
      link.click();
      setTimeout(() => URL.revokeObjectURL(link.href), 1000);
    }
    setOutput(`${data.message}\n\n${checkOnly ? "エラーは見つかりませんでした。" : "nano_cust-project.sb3 をダウンロードしました。"}`, "ready");
  } catch (error) {
    setOutput(`コンパイルできませんでした。\n\n${error.message.replace(/^Error:\s*/, "")}`, "error");
  } finally { setButtons(false); }
}

source.value = welcome;
updateLines();
source.addEventListener("input", updateLines);
source.addEventListener("scroll", () => { lineNumbers.scrollTop = source.scrollTop; });
source.addEventListener("keydown", (event) => {
  if (event.key === "Tab") { event.preventDefault(); const p = source.selectionStart; source.setRangeText("    ", p, source.selectionEnd, "end"); updateLines(); }
});
examples.addEventListener("change", () => { source.value = exampleSources.get(examples.value) || welcome; updateLines(); });
runButton.addEventListener("click", () => compile(false));
checkButton.addEventListener("click", () => compile(true));
loadCompiler().catch((error) => {
  console.error("nano_cust Playground initialization failed", error);
  repoStatus.textContent = "準備に失敗しました";
  const details = error instanceof Error
    ? (error.stack || error.message)
    : JSON.stringify(error, Object.getOwnPropertyNames(error), 2);
  setOutput(`コンパイラを読み込めませんでした。\n\n${details}`, "error");
});
