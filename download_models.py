"""Phase 4: download the two face models (about 37 MB in total) into models\\weights.
Run once:  python download_models.py
"""
import sys
import urllib.request

import config

COMMIT = "fd2da740ebc6d0fe489d86cb55133148978cd82e"
ZOO = f"https://github.com/opencv/opencv_zoo/raw/{COMMIT}/models"

# (file, [download links to try in order], minimum believable size in bytes)
MODELS = [
    (config.YUNET_PATH,
     [f"{ZOO}/face_detection_yunet/face_detection_yunet_2023mar.onnx",
      "https://huggingface.co/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx"],
     100_000),
    (config.SFACE_PATH,
     [f"{ZOO}/face_recognition_sface/face_recognition_sface_2021dec.onnx",
      "https://huggingface.co/opencv/face_recognition_sface/resolve/main/face_recognition_sface_2021dec.onnx"],
     30_000_000),
]


def download(url, target, min_size):
    request = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    tmp = target.with_suffix(".part")
    with urllib.request.urlopen(request, timeout=60) as response, open(tmp, "wb") as out:
        total = int(response.headers.get("Content-Length") or 0)
        done = 0
        while True:
            chunk = response.read(1024 * 256)
            if not chunk:
                break
            out.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r  {done / 1e6:5.1f} / {total / 1e6:.1f} MB", end="", flush=True)
    print()
    if tmp.stat().st_size < min_size:
        tmp.unlink()
        raise IOError("downloaded file is too small (probably an error page, not the model)")
    tmp.replace(target)


def main():
    config.WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)
    failed = False
    for target, urls, min_size in MODELS:
        if target.exists() and target.stat().st_size >= min_size:
            print(f"Already there: {target.name}")
            continue
        print(f"Downloading {target.name} ...")
        for url in urls:
            try:
                download(url, target, min_size)
                print("  OK")
                break
            except Exception as exc:
                print(f"  failed ({exc}); trying the next link...")
        else:
            failed = True
            print(f"[ERROR] Could not download {target.name}.\n"
                  f"  Download it in your browser from https://github.com/opencv/opencv_zoo "
                  f"(models folder) and save it as:\n  {target}")
    if failed:
        sys.exit(1)
    print("\nAll models are ready.")


if __name__ == "__main__":
    main()
