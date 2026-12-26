// Runs the models of a request in Node.js. The script is read from standard input:
// Node.js then looks for onnxruntime-web in the working directory of the user.
import fs from "node:fs/promises";
import process from "node:process";

const [sessionModule, requestPath, answerPath] = process.argv.slice(2);

async function main() {
  const ort = await import("onnxruntime-web/wasm");
  const { runModel } = await import(sessionModule);
  const { models } = JSON.parse(await fs.readFile(requestPath, "utf8"));

  ort.env.wasm.numThreads = 1;
  const answers = [];
  for (const model of models) {
    try {
      const file = await fs.readFile(model.path);
      answers.push({ runs: await runModel(ort, file, model) });
    } catch (error) {
      answers.push({ error: error?.message ?? String(error) });
    }
  }
  const versions = {
    "onnxruntime-web": ort.env.versions.web,
    "Node.js": process.versions.node,
  };
  await fs.writeFile(answerPath, JSON.stringify({ versions, answers }));
}

main().catch((error) => {
  console.error(error?.message ?? String(error));
  process.exitCode = 1;
});
