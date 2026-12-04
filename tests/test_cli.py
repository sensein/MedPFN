import json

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


def test_doctor_reports_missing_optional_backbones(capsys, monkeypatch):
    from importlib.metadata import PackageNotFoundError

    def missing(name):
        raise PackageNotFoundError(name)

    monkeypatch.setattr("medpfn.cli.version", missing)
    assert main(["doctor"]) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["tabpfn_package"] is None and report["tabicl_package"] is None


def test_cli_scorer_by_registered_name(tmp_path, table, monkeypatch):
    import pytest
    import torch

    from medpfn import available_scorers, register_scorer

    class Zero:
        def fit(self, x, y, *, device, seed):
            return self

        def gradient(self, x, y):
            return torch.zeros_like(x)

        def parameters(self):
            return iter(())

    monkeypatch.setattr("medpfn.scorers._REGISTRY", dict(available_scorers()))
    register_scorer("zero", lambda checkpoint=None: Zero())
    source, output = tmp_path / "train.csv", tmp_path / "synthetic.csv"
    table.to_csv(source, index=False)
    args = ["generate", "--input", str(source), "--output", str(output), "--target", "outcome"]
    args += ["--rows", "4", "--steps", "1", "--device", "cpu", "--quiet"]
    assert main(args + ["--scorer", "zero"]) == 0
    assert len(pd.read_csv(output)) == 4
    with pytest.raises(SystemExit):
        main(args + ["--scorer", "absent", "--overwrite"])
