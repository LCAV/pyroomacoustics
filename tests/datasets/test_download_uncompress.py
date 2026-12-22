import ssl

from pyroomacoustics.datasets.utils import download_uncompress

test_url = "https://github.com/LCAV/pyroomacoustics/archive/master.tar.gz"
extracted_name = "pyroomacoustics-master"


def test_download_uncompress(tmp_path):
    context = ssl._create_unverified_context()
    download_uncompress(test_url, path=str(tmp_path), context=context)
    assert (tmp_path / extracted_name).is_dir()


if __name__ == "__main__":
    import tempfile

    with tempfile.TemporaryDirectory() as tmpdir:
        download_uncompress(
            test_url, path=tmpdir, context=ssl._create_unverified_context()
        )
