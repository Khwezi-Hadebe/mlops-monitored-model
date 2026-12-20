import io
import zipfile
from pathlib import Path

from bank_mlops import download


def zip_bytes(members: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        for name, content in members.items():
            archive.writestr(name, content)
    return buffer.getvalue()


def test_extract_csv_reads_the_nested_member() -> None:
    inner = zip_bytes({download.CSV_MEMBER: b"a;b\n1;2\n", "bank-additional/other.csv": b"x"})
    outer = zip_bytes({download.INNER_ZIP: inner, "bank.zip": b"ignored"})
    assert download.extract_csv(outer) == b"a;b\n1;2\n"


def test_existing_file_is_not_downloaded_again(tmp_path: Path) -> None:
    target = tmp_path / download.RAW_FILENAME
    target.write_text("cached")
    # An unroutable URL proves no request is made when the file already exists.
    assert download.download_dataset(tmp_path, url="http://invalid.invalid") == target
    assert target.read_text() == "cached"
