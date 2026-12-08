import { analyse, decode } from "./logic.mjs";

const ortDirectory = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.23.2/dist/";
const modelDirectory =
  "https://huggingface.co/niketKorgaonkar/helmetwatch/resolve/aeb6215d5da723db861779e3a5492dd24a10f6a3/";
const size = 1280;
const canvas = new OffscreenCanvas(size, size);
const ctx = canvas.getContext("2d", { willReadFrequently: true });
let loading;

async function load() {
  const [ort, metadata, weights] = await Promise.all([
    import(ortDirectory + "ort.wasm.min.mjs"),
    fetch(modelDirectory + "class_thresholds.json"),
    fetch(modelDirectory + "best.onnx")
  ]);
  if (!metadata.ok || !weights.ok) throw new Error("Could not download the public model and thresholds.");
  const config = await metadata.json();
  const thresholds = ["person", "helmet", "no_helmet"].map(label => config.thresholds?.[label]);
  if (config.imgsz !== size || !thresholds.every(n => Number.isFinite(n) && n > 0 && n < 1)) {
    throw new Error("The published thresholds do not match the expected model.");
  }
  ort.env.wasm.numThreads = 1;
  ort.env.wasm.wasmPaths = ortDirectory;
  const session = await ort.InferenceSession.create(await weights.arrayBuffer(), { executionProviders: ["wasm"] });
  return { ort, session, thresholds };
}

self.onmessage = async ({ data: bitmap }) => {
  try {
    loading ??= load().catch(error => {
      loading = undefined;
      throw error;
    });
    const { ort, session, thresholds } = await loading;
    const { width, height } = bitmap;
    const gain = Math.min(size / width, size / height);
    const scaledWidth = Math.round(width * gain), scaledHeight = Math.round(height * gain);
    const left = Math.floor((size - scaledWidth) / 2), top = Math.floor((size - scaledHeight) / 2);
    ctx.fillStyle = "rgb(114,114,114)";
    ctx.fillRect(0, 0, size, size);
    ctx.drawImage(bitmap, left, top, scaledWidth, scaledHeight);
    const pixels = ctx.getImageData(0, 0, size, size).data;
    const plane = size * size, tensor = new Float32Array(3 * plane);
    for (let i = 0; i < plane; i++) {
      tensor[i] = pixels[4 * i] / 255;
      tensor[plane + i] = pixels[4 * i + 1] / 255;
      tensor[2 * plane + i] = pixels[4 * i + 2] / 255;
    }
    const input = new ort.Tensor("float32", tensor, [1, 3, size, size]);
    const result = await session.run({ [session.inputNames[0]]: input });
    const output = result[session.outputNames[0]];
    try {
      self.postMessage({ workers: analyse(decode(output, width, height, gain, left, top), thresholds) });
    } finally {
      input.dispose();
      output.dispose();
    }
  } catch (error) {
    self.postMessage({ error: error?.message || String(error) });
  } finally {
    bitmap.close();
  }
};
