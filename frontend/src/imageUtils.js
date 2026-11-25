export async function compressImage(
  file,
  maxDimension = 800,
  quality = 0.75
) {
  if (!file || !file.type.startsWith("image/")) {
    throw new Error("Please select a valid image.");
  }

  if (file.size > 30 * 1024 * 1024) {
    throw new Error("Original image exceeds 30 MB.");
  }

  const url = URL.createObjectURL(file);
  const img = new Image();
  const canvas = document.createElement("canvas");

  try {
    img.src = url;
    await img.decode();

    const scale = Math.min(
      1,
      maxDimension / Math.max(
        img.naturalWidth,
        img.naturalHeight
      )
    );

    canvas.width = Math.max(
      1, Math.round(img.naturalWidth * scale)
    );

    canvas.height = Math.max(
      1, Math.round(img.naturalHeight * scale)
    );

    const ctx = canvas.getContext("2d");

    if (!ctx) {
      throw new Error("Image compression unavailable.");
    }

    ctx.fillStyle = "#ffffff";
    ctx.fillRect(
      0, 0, canvas.width, canvas.height
    );

    ctx.drawImage(
      img, 0, 0, canvas.width, canvas.height
    );

    const blob = await new Promise(
      (resolve, reject) => {
        canvas.toBlob(
          result => result
            ? resolve(result)
            : reject(new Error("Compression failed.")),
          "image/jpeg",
          quality
        );
      }
    );

    if (blob.size > 1024 * 1024) {
      throw new Error("Compressed image exceeds 1 MB.");
    }

    console.log(
      "Image compressed:",
      Math.round(file.size / 1024), "KB →",
      Math.round(blob.size / 1024), "KB"
    );

    return new File(
      [blob],
      "produce.jpg",
      { type: "image/jpeg" }
    );

  } finally {
    URL.revokeObjectURL(url);
    img.removeAttribute("src");
    canvas.width = 0;
    canvas.height = 0;
  }
}
