import math
import re
import subprocess
import sys

from streamlit.testing.v1 import AppTest


def test_cli_predict_creates_missing_output_directory(
    project_root, sample_rows, tmp_path
):
    input_path = tmp_path / "small-input.csv"
    output_path = tmp_path / "new" / "nested" / "predictions.csv"
    sample_rows.head(2).to_csv(input_path, index=False)

    result = subprocess.run(
        [
            sys.executable,
            "cli.py",
            "predict",
            "--input",
            str(input_path),
            "--output",
            str(output_path),
        ],
        cwd=project_root,
        text=True,
        capture_output=True,
        timeout=120,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert output_path.is_file()
    assert "Wrote:" in result.stdout


def test_streamlit_trains_with_finite_rmse(project_root):
    app = AppTest.from_file(project_root / "app.py")
    app.run(timeout=120)
    assert not app.exception

    app.slider[0].set_value(3)
    app.slider[1].set_value(100)
    app.button[0].click().run(timeout=180)

    assert not app.exception
    messages = [element.value for element in app.success]
    rmse_messages = [message for message in messages if "CV RMSE" in message]
    assert rmse_messages
    match = re.search(r"CV RMSE:\s*\*\*([0-9.]+)", rmse_messages[0])
    assert match, rmse_messages[0]
    assert math.isfinite(float(match.group(1)))
