import pandas as pd

from medpfn.cli import main


def test_cli_roundtrip_and_no_clobber(tmp_path, table, fake_score):
    source, output = tmp_path / "train.csv", tmp_path / "synthetic.csv"
    table.to_csv(source, index=False)
    original = source.read_bytes()
    args = [
        "generate",
        "--input",
        str(source),
        "--output",
        str(output),
        "--target",
        "outcome",
        "--rows",
        "8",
        "--steps",
        "2",
        "--device",
        "cpu",
        "--quiet",
    ]
    assert main(args) == 0
    result = pd.read_csv(output)
    assert result.shape == (8, table.shape[1])
    saved = output.read_bytes()
    assert main(args) == 1
    assert output.read_bytes() == saved and source.read_bytes() == original
    assert main(args + ["--overwrite"]) == 0
    same_path = [
        "generate",
        "--input",
        str(source),
        "--output",
        str(source),
        "--target",
        "outcome",
        "--rows",
        "2",
        "--overwrite",
    ]
    assert main(same_path) == 1
    assert source.read_bytes() == original


def test_cli_bad_input_never_creates_output(tmp_path, table, fake_score):
    source, output = tmp_path / "train.csv", tmp_path / "synthetic.csv"
    table.to_csv(source, index=False)
    args = [
        "generate",
        "--input",
        str(source),
        "--output",
        str(output),
        "--target",
        "outcome",
        "--rows",
        "2",
        "--drop-column",
        "absent",
        "--quiet",
    ]
    assert main(args) == 1 and not output.exists()


def test_doctor(capsys):
    assert main(["doctor"]) == 0
    assert "TabPFN v2.5" in capsys.readouterr().out
