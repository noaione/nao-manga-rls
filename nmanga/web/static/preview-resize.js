// Off-main-thread, high-quality downscale. The browser's own resampler is used so no WASM ships.

self.onmessage = async (event) => {
  const { token, pane, blob, width, height } = event.data;
  try {
    const bitmap = await createImageBitmap(blob, {
      resizeWidth: width,
      resizeHeight: height,
      resizeQuality: "high",
    });
    self.postMessage({ token, pane, bitmap }, [bitmap]);
  } catch {
    self.postMessage({ token, pane, bitmap: null });
  }
};
