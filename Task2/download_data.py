from beir import util
import pathlib
import os


def main():
    out_dir = os.path.join(pathlib.Path(__file__).parent.absolute(), "datasets")
    url = (
        "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"
    )
    data_path = util.download_and_unzip(url, out_dir)
    print(f"Dataset downloaded to {data_path}")


if __name__ == "__main__":
    main()
