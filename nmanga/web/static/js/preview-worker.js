// Off-main-thread, high-quality downscale. The browser's own resampler is used so no WASM ships.

// Each page is decoded once and kept, because zooming resamples the same bitmap many times.
const sources = new Map();

async function native(pane, key, blob) {
  const cached = sources.get(pane);
  if (cached && cached.key === key) return cached.bitmap;
  cached?.bitmap.close?.();
  const bitmap = await createImageBitmap(blob);
  sources.set(pane, { key, bitmap });
  return bitmap;
}

self.onmessage = async (event) => {
  const { token, pane, key, blob, width, height, clear } = event.data;
  if (clear) {
    for (const cached of sources.values()) cached.bitmap.close?.();
    sources.clear();
    return;
  }
  try {
    const source = await native(pane, key, blob);
    const bitmap = await createImageBitmap(source, {
      resizeWidth: width,
      resizeHeight: height,
      resizeQuality: "high",
    });
    self.postMessage({ token, pane, bitmap }, [bitmap]);
  } catch {
    self.postMessage({ token, pane, bitmap: null });
  }
};
