// Runs the models of a request in a browser that Playwright starts. The script is
// read from standard input: Node.js then looks for playwright and onnxruntime-web
// in the working directory of the user.
import fs from "node:fs/promises";
import http from "node:http";
import path from "node:path";
import process from "node:process";
import { fileURLToPath } from "node:url";

const PAGE = `<!doctype html>
<html>
  <head><meta charset="utf-8"><title>jax2onnx</title></head>
  <body>
    <script type="module">
      import * as ort from "/ort/ort.wasm.min.mjs";
      import { runModel } from "/session.mjs";

      ort.env.wasm.numThreads = 1;
      ort.env.wasm.wasmPaths = "/ort/";
      window.runtimeVersion = ort.env.versions.web;
      window.runModel = async (index) => {
        const request = await (await fetch("/models/" + index + ".json")).json();
        const model = await (await fetch("/models/" + index + ".onnx")).arrayBuffer();
        return runModel(ort, new Uint8Array(model), request);
      };
    </script>
  </body>
</html>`;

const CONTENT_TYPES = {
  ".html": "text/html; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".mjs": "text/javascript; charset=utf-8",
  ".wasm": "application/wasm",
};

const [sessionModule, requestPath, answerPath, browserName] = process.argv.slice(2);

async function startServer(models) {
  const runtimeFiles = path.dirname(
    fileURLToPath(import.meta.resolve("onnxruntime-web/wasm")),
  );

  async function content(route) {
    if (route === "/") {
      return [".html", PAGE];
    }
    if (route === "/session.mjs") {
      return [".mjs", await fs.readFile(fileURLToPath(sessionModule))];
    }
    const { dir, base, name, ext } = path.posix.parse(route);
    if (dir === "/ort") {
      return [ext, await fs.readFile(path.join(runtimeFiles, base))];
    }
    if (dir === "/models" && models[name]) {
      const { path: modelPath, ...request } = models[name];
      return ext === ".onnx"
        ? [ext, await fs.readFile(modelPath)]
        : [ext, JSON.stringify(request)];
    }
    return [null, null];
  }

  const server = http.createServer(async (request, response) => {
    try {
      const { pathname } = new URL(request.url, "http://localhost");
      const [type, body] = await content(pathname);
      response.writeHead(body === null ? 404 : 200, {
        "Content-Type": CONTENT_TYPES[type] ?? "application/octet-stream",
      });
      response.end(body ?? "");
    } catch (error) {
      response.writeHead(500);
      response.end(String(error));
    }
  });
  await new Promise((resolve) => server.listen(0, "127.0.0.1", resolve));
  return server;
}

async function launchBrowser(playwright) {
  // Google Chrome and Microsoft Edge are channels of Chromium in Playwright.
  if (browserName === "chrome" || browserName === "msedge") {
    return playwright.chromium.launch({ channel: browserName });
  }
  const args = browserName === "chromium" ? ["--disable-dev-shm-usage"] : [];
  return playwright[browserName].launch({ args });
}

async function openPage(browser, address) {
  const page = await browser.newPage();
  const messages = [];
  page.on("pageerror", (error) => messages.push(error.message));
  await page.goto(address);
  try {
    await page.waitForFunction(() => window.runModel !== undefined, null, {
      timeout: 30_000,
    });
  } catch (error) {
    throw new Error([error.message, ...messages].join("\n"));
  }
  return page;
}

async function main() {
  const playwright = await import("playwright");
  const { models } = JSON.parse(await fs.readFile(requestPath, "utf8"));
  const server = await startServer(models);
  const address = `http://127.0.0.1:${server.address().port}/`;
  let browser;
  try {
    browser = await launchBrowser(playwright);
    const firstPage = await openPage(browser, address);
    const versions = {
      "onnxruntime-web": await firstPage.evaluate(() => window.runtimeVersion),
      [browserName]: browser.version(),
    };
    await firstPage.close();
    const answers = [];
    for (let index = 0; index < models.length; index += 1) {
      // A page of its own keeps a failure of the runtime away from the next model.
      const page = await openPage(browser, address);
      try {
        const runs = await page.evaluate((number) => window.runModel(number), index);
        answers.push({ runs });
      } catch (error) {
        answers.push({ error: error?.message ?? String(error) });
      }
      await page.close();
    }
    await fs.writeFile(answerPath, JSON.stringify({ versions, answers }));
  } finally {
    await browser?.close();
    server.close();
    server.closeAllConnections();
  }
}

main().catch((error) => {
  console.error(error?.message ?? String(error));
  process.exitCode = 1;
});
