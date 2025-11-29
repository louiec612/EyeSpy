const MODEL_URL = "best.onnx";
const LABELS_URL = "labels.json";
const IMG_SIZE = 320;
const CONF_THRESHOLD = 0.25;

let session = null;
let labels = null;

async function loadModel() {
  session = await ort.InferenceSession.create(MODEL_URL);
  console.log("Model loaded");

  const res = await fetch(LABELS_URL);
  labels = await res.json();
  console.log("Labels:", labels);
}

function preprocessImageToTensor(img) {
  const canvas = document.getElementById("canvas");
  const ctx = canvas.getContext("2d");

  canvas.width = IMG_SIZE;
  canvas.height = IMG_SIZE;

  // Draw and resize image to 320x320
  ctx.drawImage(img, 0, 0, IMG_SIZE, IMG_SIZE);

  const imageData = ctx.getImageData(0, 0, IMG_SIZE, IMG_SIZE);
  const { data } = imageData; // RGBA

  const tensorData = new Float32Array(1 * 3 * IMG_SIZE * IMG_SIZE);

  let idxR = 0;
  let idxG = IMG_SIZE * IMG_SIZE;
  let idxB = 2 * IMG_SIZE * IMG_SIZE;

  for (let i = 0, p = 0; i < data.length; i += 4, p++) {
    const r = data[i] / 255.0;
    const g = data[i + 1] / 255.0;
    const b = data[i + 2] / 255.0;

    tensorData[idxR++] = r;
    tensorData[idxG++] = g;
    tensorData[idxB++] = b;
  }

  const inputTensor = new ort.Tensor(
    "float32",
    tensorData,
    [1, 3, IMG_SIZE, IMG_SIZE]
  );

  return inputTensor;
}

function drawBoxes(detections, imgOriginalWidth, imgOriginalHeight) {
  const canvas = document.getElementById("canvas");
  const ctx = canvas.getContext("2d");

  // Clear and draw image again
  // The image is already drawn resized to 320x320, so we'll draw boxes on that
  ctx.lineWidth = 2;
  ctx.font = "14px Arial";

  detections.forEach(det => {
    const [x1, y1, x2, y2, score, cls] = det;
    if (score < CONF_THRESHOLD) return;

    const w = x2 - x1;
    const h = y2 - y1;

    ctx.strokeRect(x1, y1, w, h);

    const className = labels[Math.round(cls)] || `cls ${cls}`;
    const text = `${className} ${(score * 100).toFixed(1)}%`;

    const textWidth = ctx.measureText(text).width;
    const textHeight = 16;

    ctx.fillRect(x1, y1 - textHeight, textWidth + 4, textHeight);
    ctx.fillStyle = "#000000";
    ctx.fillText(text, x1 + 2, y1 - 4);
    ctx.fillStyle = "#000000";
  });
}

async function runInferenceOnImage(img) {
  if (!session) {
    await loadModel();
  }

  const inputTensor = preprocessImageToTensor(img);

  const inputName = session.inputNames[0];
  const feeds = {};
  feeds[inputName] = inputTensor;

  const results = await session.run(feeds);

  const outputName = session.outputNames[0];
  const output = results[outputName];

  console.log("Raw output:", output);

  // Basic assumption: output is [1, num_boxes, 6] or [num_boxes, 6]
  const data = output.data;
  const dims = output.dims;

  let numBoxes, stride;
  if (dims.length === 3) {
    // [1, num_boxes, 6]
    numBoxes = dims[1];
    stride = dims[2];
  } else if (dims.length === 2) {
    // [num_boxes, 6]
    numBoxes = dims[0];
    stride = dims[1];
  } else {
    console.warn("Unexpected output shape:", dims);
    return;
  }

  const detections = [];
  for (let i = 0; i < numBoxes; i++) {
    const base = i * stride;
    const x1 = data[base + 0];
    const y1 = data[base + 1];
    const x2 = data[base + 2];
    const y2 = data[base + 3];
    const score = data[base + 4];
    const cls = data[base + 5];

    detections.push([x1, y1, x2, y2, score, cls]);
  }

  console.log("Parsed detections:", detections.slice(0, 5));
  drawBoxes(detections);
}

document.getElementById("imageInput").addEventListener("change", (e) => {
  const file = e.target.files[0];
  if (!file) return;

  const img = new Image();
  img.onload = () => {
    const canvas = document.getElementById("canvas");
    const ctx = canvas.getContext("2d");
    canvas.width = IMG_SIZE;
    canvas.height = IMG_SIZE;
    ctx.drawImage(img, 0, 0, IMG_SIZE, IMG_SIZE);

    runInferenceOnImage(img);
  };
  img.src = URL.createObjectURL(file);
});

// kick off model + labels loading
loadModel();
