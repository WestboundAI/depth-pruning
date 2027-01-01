"""The YOLO example's data: the config that ships with Ultralytics, and COCO's download, without downloads."""
from pathlib import Path
from types import SimpleNamespace

import pytest

pytest.importorskip('ultralytics')
from Yolov.utils import dataset_utils  # noqa: E402


def test_the_default_data_is_the_coco_config_that_ships_with_ultralytics():
    assert dataset_utils.COCO_YAML == 'coco.yaml'
    assert not list(Path(dataset_utils.__file__).parents[1].rglob('*.yaml'))


@pytest.fixture
def coco_fetch(monkeypatch, tmp_path):
    """Stand-ins for Ultralytics' dataset check and downloader; COCO starts out missing."""
    state = SimpleNamespace(found=False, appears_after=2, checks=[], downloads=[])

    def check(dataset, autodownload=True):
        state.checks.append((dataset, autodownload))
        if not state.found:
            raise FileNotFoundError(f'{dataset} images not found')
        return {}

    def download(url, dir, **options):
        state.downloads.append((Path(url).name, Path(dir)))
        state.found = len(state.downloads) >= state.appears_after

    monkeypatch.setattr('ultralytics.data.utils.check_det_dataset', check)
    monkeypatch.setattr('ultralytics.utils.downloads.download', download)
    monkeypatch.setattr('ultralytics.utils.DATASETS_DIR', tmp_path)
    monkeypatch.chdir(tmp_path)
    return state


def test_coco_yaml_fetches_only_val2017_when_coco_is_missing(coco_fetch, tmp_path):
    assert dataset_utils.resolve_data_yaml('coco.yaml') == 'coco.yaml'
    assert coco_fetch.downloads == [('coco2017labels.zip', tmp_path),
                                    ('val2017.zip', tmp_path / 'coco' / 'images')]
    # Ultralytics is never left to download: its own coco.yaml script also fetches train and test.
    assert coco_fetch.checks == [('coco.yaml', False), ('coco.yaml', False)]


def test_coco_yaml_downloads_nothing_once_ultralytics_finds_the_split(coco_fetch):
    coco_fetch.found = True
    assert dataset_utils.resolve_data_yaml('coco.yaml') == 'coco.yaml'
    assert coco_fetch.downloads == [] and coco_fetch.checks == [('coco.yaml', False)]


def test_fetch_that_leaves_coco_missing_raises(coco_fetch):
    coco_fetch.appears_after = 3
    with pytest.raises(FileNotFoundError):
        dataset_utils.resolve_data_yaml('coco.yaml')
    assert len(coco_fetch.downloads) == 2 and not any(auto for _, auto in coco_fetch.checks)


def test_other_datasets_and_own_files_skip_the_coco_fetch(coco_fetch, tmp_path):
    assert dataset_utils.resolve_data_yaml('coco128.yaml') == 'coco128.yaml'
    own = tmp_path / 'coco.yaml'  # the working directory's own file wins, as it does in Ultralytics
    own.write_text('path: elsewhere\n')
    assert dataset_utils.resolve_data_yaml('coco.yaml') == str(own.resolve())
    assert coco_fetch.checks == [] and coco_fetch.downloads == []
