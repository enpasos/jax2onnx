// Runs a model in ONNX Runtime Web, in Node.js as well as in the page of a browser.
// The arrays of a request and of its answer are base64 texts of their bytes.

const ARRAYS = {
  bool: Uint8Array,
  float16: Uint16Array,
  float32: Float32Array,
  float64: Float64Array,
  int8: Int8Array,
  int16: Int16Array,
  int32: Int32Array,
  int64: BigInt64Array,
  uint8: Uint8Array,
  uint16: Uint16Array,
  uint32: Uint32Array,
  uint64: BigUint64Array,
};

function fromBase64(text) {
  return Uint8Array.from(atob(text), (character) => character.charCodeAt(0));
}

function toBase64(array) {
  const bytes = new Uint8Array(array.buffer, array.byteOffset, array.byteLength);
  let characters = "";
  // A function takes a limited number of arguments.
  for (let start = 0; start < bytes.length; start += 8192) {
    characters += String.fromCharCode(...bytes.subarray(start, start + 8192));
  }
  return btoa(characters);
}

// Without `optimize`, the model runs node by node as it was exported.
function sessionOptions(optimize) {
  const options = { executionProviders: ["wasm"] };
  if (!optimize) {
    options.graphOptimizationLevel = "disabled";
    options.enableMemPattern = false;
  }
  return options;
}

export async function runModel(ort, model, { feeds, optimize }) {
  const session = await ort.InferenceSession.create(model, sessionOptions(optimize));
  try {
    const answers = [];
    for (const feed of feeds) {
      const inputs = {};
      for (const { name, type, dims, data } of feed) {
        const values = new ARRAYS[type](fromBase64(data).buffer);
        inputs[name] = new ort.Tensor(type, values, dims);
      }
      const outputs = await session.run(inputs);
      answers.push(
        session.outputNames.map((name) => {
          const { type, dims, data } = outputs[name];
          return { name, type, dims, data: toBase64(data) };
        }),
      );
    }
    return answers;
  } finally {
    await session.release();
  }
}
