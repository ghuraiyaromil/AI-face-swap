import urllib.request
import os
import zipfile

def download_file(url, filepath):
    print(f"Downloading {url} to {filepath}...")
    urllib.request.urlretrieve(url, filepath)
    print("Download completed!")

if __name__ == "__main__":
    inswapper_path = "inswapper_128.onnx"
    if not os.path.exists(inswapper_path):
        download_file(
            "https://github.com/facefusion/facefusion-assets/releases/download/models/inswapper_128.onnx",
            inswapper_path
        )
    else:
        print("inswapper_128.onnx already exists.")
        
    print("All necessary models are downloaded (insightface will auto-download buffalo_l upon first run).")
