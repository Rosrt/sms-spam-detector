from src.model import load


def test_load_removes_duplicates_and_encodes_labels(tmp_path):
    p = tmp_path / "s.tsv"
    p.write_text("ham\thi\nham\thi\nspam\twin cash\n")
    df = load(p)
    assert df.spam.tolist() == [0, 1]
