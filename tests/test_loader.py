from pathlib import Path

from buildingclassifier.utils.image_utils import load_locations_from_data_dir


def _touch(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"test")


def test_loader_groups_by_location(tmp_path: Path) -> None:
    _touch(tmp_path / "loc_001" / "2019_front.jpg")
    _touch(tmp_path / "loc_001" / "2021_side.png")
    _touch(tmp_path / "loc_002" / "2018_view.jpeg")

    dataset = load_locations_from_data_dir(tmp_path)

    assert len(dataset) == 2
    assert dataset[0].location_id == "loc_001"
    assert len(dataset[0].images) == 2
    assert dataset[1].location_id == "loc_002"
    assert dataset[1].images[0].year == 2018
