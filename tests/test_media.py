from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from wandb_migrate.media import (
    IncrementalTableReplay,
    collect_media_paths,
    download_run_media_files,
    normalize_media_for_compare,
    rebuild_media_values,
    strip_media_placeholders,
    verify_media_content,
)
from wandb_migrate.models import CloneSpec, ProjectRef
from wandb_migrate.runs import (
    RunBundleExporter,
    RunExportOptions,
    RunParityVerifier,
    _import_run,
)


IMAGE_PLACEHOLDER = {
    "_type": "image-file",
    "path": "media/images/pred_0_abc.png",
    "sha256": "aa" * 32,
    "size": 128,
    "format": "png",
    "width": 2,
    "height": 2,
}


def test_media_download_prefers_run_files_listing(tmp_path) -> None:
    payloads = {
        "media/images/a.png": b"aaa",
        "media/images/b.png": b"bbb",
    }

    def make_handle(name: str) -> SimpleNamespace:
        def download(root: str, replace: bool) -> None:  # noqa: ARG001
            dest = Path(root) / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(payloads[name])

        return SimpleNamespace(name=name, download=download)

    def fail_file_lookup(_path: str) -> Any:
        raise AssertionError("run.file() per-path query should not be used")

    run = SimpleNamespace(
        files=lambda: [make_handle(name) for name in payloads],
        file=fail_file_lookup,
    )

    entries = download_run_media_files(
        run, ["media/images/b.png", "media/images/a.png"], tmp_path
    )

    assert [entry["path"] for entry in entries] == [
        "media/images/b.png",
        "media/images/a.png",
    ]
    assert all(entry["status"] == "downloaded" for entry in entries)
    assert (tmp_path / "media/images/a.png").read_bytes() == b"aaa"
    assert (tmp_path / "media/images/b.png").read_bytes() == b"bbb"


def test_media_download_falls_back_to_per_path_lookup(tmp_path) -> None:
    def download(root: str, replace: bool) -> None:  # noqa: ARG001
        dest = Path(root) / "media/images/pred.png"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"x")

    handle = SimpleNamespace(name="media/images/pred.png", download=download)
    run = SimpleNamespace(file=lambda _path: handle)

    entries = download_run_media_files(
        run, ["media/images/pred.png", "media/images/missing.png"], tmp_path
    )

    assert entries[0]["status"] == "downloaded"
    assert entries[1]["status"] == "error"


def test_media_download_workers_one_stays_serial(tmp_path, monkeypatch) -> None:
    def download(root: str, replace: bool) -> None:  # noqa: ARG001
        dest = Path(root) / "media/images/pred.png"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(b"x")

    handle = SimpleNamespace(name="media/images/pred.png", download=download)
    run = SimpleNamespace(file=lambda _path: handle)

    def no_pool(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("workers=1 should not open a pool")

    monkeypatch.setattr("wandb_migrate.media.ThreadPoolExecutor", no_pool)

    entries = download_run_media_files(
        run,
        ["media/images/pred.png", "media/images/pred.png"],
        tmp_path,
        workers=1,
    )
    assert [entry["status"] for entry in entries] == ["downloaded", "downloaded"]


def test_partition_media_download_escalates_server_pressure(tmp_path) -> None:
    error = RuntimeError("HTTP 429 Too Many Requests")
    error.response = SimpleNamespace(  # type: ignore[attr-defined]
        status_code=429, headers={"Retry-After": "5"}
    )
    handle = SimpleNamespace(
        name="media/images/pred.png",
        download=lambda **_kwargs: (_ for _ in ()).throw(error),
    )
    run = SimpleNamespace(file=lambda _path: handle)

    with pytest.raises(RuntimeError, match="HTTP 429"):
        download_run_media_files(
            run,
            ["media/images/pred.png"],
            tmp_path,
            stop_on_server_pressure=True,
        )

    entries = download_run_media_files(
        run, ["media/images/pred.png"], tmp_path
    )
    assert entries[0]["status"] == "error"


def test_table_artifact_media_escalates_server_pressure(tmp_path) -> None:
    from wandb_migrate.media import stage_table_artifact_media

    error = RuntimeError("HTTP 429 Too Many Requests")
    error.response = SimpleNamespace(  # type: ignore[attr-defined]
        status_code=429, headers={"Retry-After": "5"}
    )
    artifact = SimpleNamespace(
        type="run_table",
        name="run-r1-preds:v0",
        manifest=SimpleNamespace(
            entries={
                "preds.table.json": object(),
                "media/images/cell.png": object(),
            }
        ),
        download=lambda **_kwargs: (_ for _ in ()).throw(error),
    )
    run = SimpleNamespace(id="r1", logged_artifacts=lambda: [artifact])
    placeholders = {"preds": "media/table/preds_0_a.table.json"}

    with pytest.raises(RuntimeError, match="HTTP 429"):
        stage_table_artifact_media(
            run,
            placeholders,
            tmp_path,
            stop_on_server_pressure=True,
        )

    entries = stage_table_artifact_media(run, placeholders, tmp_path)
    assert entries[0]["status"] == "error"


def test_table_artifact_listing_escalates_server_pressure(tmp_path) -> None:
    from wandb_migrate.media import stage_table_artifact_media

    error = RuntimeError("HTTP 503 Service Unavailable")
    error.response = SimpleNamespace(  # type: ignore[attr-defined]
        status_code=503, headers={"Retry-After": "5"}
    )
    run = SimpleNamespace(
        id="r1",
        logged_artifacts=lambda: (_ for _ in ()).throw(error),
    )
    placeholders = {"preds": "media/table/preds_0_a.table.json"}

    with pytest.raises(RuntimeError, match="HTTP 503"):
        stage_table_artifact_media(
            run,
            placeholders,
            tmp_path,
            stop_on_server_pressure=True,
        )

    assert stage_table_artifact_media(run, placeholders, tmp_path) == []


def test_collect_media_paths_finds_single_batched_and_nested() -> None:
    row = {
        "img": IMAGE_PLACEHOLDER,
        "batch": {
            "_type": "images/separated",
            "count": 2,
            "filenames": ["media/images/b_0_x.png", "media/images/b_0_y.png"],
        },
        "nested": {"inner": {"_type": "html-file", "path": "media/html/page.html"}},
        "scalar": 1.5,
        "not_media": {"path": "checkpoints/model.pt"},
    }

    assert collect_media_paths(row) == {
        "media/images/pred_0_abc.png",
        "media/images/b_0_x.png",
        "media/images/b_0_y.png",
        "media/html/page.html",
    }


def test_normalize_media_for_compare_drops_volatile_keys_only() -> None:
    expected = dict(IMAGE_PLACEHOLDER)
    actual = dict(IMAGE_PLACEHOLDER, path="media/images/pred_0_zzz.png")
    actual["artifact_path"] = "wandb-client-artifact://x/y"

    assert normalize_media_for_compare(expected) == normalize_media_for_compare(actual)
    # non-media dicts keep their path key
    plain = {"path": "checkpoints/model.pt", "loss": 1.0}
    assert normalize_media_for_compare(plain) == plain


def test_normalize_media_for_compare_drops_table_digest_but_keeps_shape() -> None:
    expected = {
        "_type": "table-file",
        "path": "media/table/t_0_a.table.json",
        "sha256": "aa" * 32,
        "size": 100,
        "ncols": 2,
        "nrows": 3,
    }
    actual = dict(expected, path="media/table/t_0_b.table.json", sha256="bb" * 32, size=101)
    mismatched = dict(actual, nrows=4)

    assert normalize_media_for_compare(expected) == normalize_media_for_compare(actual)
    assert normalize_media_for_compare(expected) != normalize_media_for_compare(mismatched)


def test_strip_media_placeholders_removes_media_and_keeps_scalars() -> None:
    summary = {
        "img": IMAGE_PLACEHOLDER,
        "acc": 0.9,
        "nested": {"table": {"_type": "table-file", "path": "media/table/t.json"}, "n": 3},
        "gallery": [IMAGE_PLACEHOLDER, IMAGE_PLACEHOLDER],
    }

    assert strip_media_placeholders(summary) == {"acc": 0.9, "nested": {"n": 3}}


class _RecordingMedia:
    def __init__(self, *args, **kwargs) -> None:
        self.args = args
        self.kwargs = kwargs


class FakeImage(_RecordingMedia):
    pass


class FakeTable(_RecordingMedia):
    def add_data(self, *row: Any) -> None:
        self.kwargs.setdefault("data", []).append(list(row))


class FakeHistogram(_RecordingMedia):
    pass


class FakeAudio(_RecordingMedia):
    pass


class FakeVideo(_RecordingMedia):
    pass


class FakeHtml(_RecordingMedia):
    pass


class FakeMolecule(_RecordingMedia):
    pass


class FakeObject3D(_RecordingMedia):
    pass


class FakeBokeh(_RecordingMedia):
    pass


class FakeImageMask(_RecordingMedia):
    def __init__(self, val, key="") -> None:
        super().__init__(val, key=key)
        self.val = val
        self.key = key


class FakeBoundingBoxes2D(_RecordingMedia):
    def __init__(self, val, key="") -> None:
        super().__init__(val, key=key)
        self.val = val
        self.key = key


class FakeSpan(_RecordingMedia):
    pass


class FakeTraceTree(_RecordingMedia):
    pass


class FakeClasses(_RecordingMedia):
    def __init__(self, class_set) -> None:
        super().__init__(class_set)
        self._class_set = class_set


class FakeGraphNode:
    def __init__(self) -> None:
        self._attributes: dict[str, Any] = {"name": None}

    @property
    def id(self):
        return self._attributes.get("id")


class FakeGraph:
    def __init__(self, format: str = "keras") -> None:
        self.format = format
        self.nodes: list[FakeGraphNode] = []
        self.nodes_by_id: dict[Any, FakeGraphNode] = {}
        self.edges: list[tuple[FakeGraphNode, FakeGraphNode]] = []

    def add_node(self, node: FakeGraphNode) -> FakeGraphNode:
        self.nodes.append(node)
        self.nodes_by_id[node.id] = node
        return node

    def add_edge(self, from_node: FakeGraphNode, to_node: FakeGraphNode):
        edge = (from_node, to_node)
        self.edges.append(edge)
        return edge


def _install_fake_wandb(monkeypatch, **extra) -> SimpleNamespace:
    data_types = SimpleNamespace(
        Bokeh=FakeBokeh,
        ImageMask=FakeImageMask,
        BoundingBoxes2D=FakeBoundingBoxes2D,
        Classes=FakeClasses,
    )
    fake = SimpleNamespace(
        Image=FakeImage,
        Table=FakeTable,
        Histogram=FakeHistogram,
        Audio=FakeAudio,
        Video=FakeVideo,
        Html=FakeHtml,
        Molecule=FakeMolecule,
        Object3D=FakeObject3D,
        Classes=FakeClasses,
        data_types=data_types,
        **extra,
    )
    monkeypatch.setitem(sys.modules, "wandb", fake)
    monkeypatch.setitem(sys.modules, "wandb.data_types", data_types)
    # media.py imports these submodules by full dotted path, which resolves
    # straight from sys.modules without touching the fake parent package.
    monkeypatch.setitem(
        sys.modules,
        "wandb.sdk.data_types.trace_tree",
        SimpleNamespace(Span=FakeSpan, WBTraceTree=FakeTraceTree),
    )
    monkeypatch.setitem(
        sys.modules,
        "wandb.sdk.data_types.graph",
        SimpleNamespace(Graph=FakeGraph, Node=FakeGraphNode),
    )
    return fake


def test_rebuild_media_values_rebuilds_known_types(monkeypatch, tmp_path) -> None:
    _install_fake_wandb(monkeypatch)
    files_root = tmp_path / "files"
    image_path = files_root / "media/images/pred_0_abc.png"
    image_path.parent.mkdir(parents=True)
    image_path.write_bytes(b"png-bytes")
    table_path = files_root / "media/table/t_0_a.table.json"
    table_path.parent.mkdir(parents=True)
    table_path.write_text(json.dumps({"columns": ["a"], "data": [[1]]}))

    row = {
        "img": dict(IMAGE_PLACEHOLDER, caption="hello"),
        "table": {"_type": "table-file", "path": "media/table/t_0_a.table.json"},
        "hist": {"_type": "histogram", "values": [1, 2], "bins": [0, 1, 2]},
        "loss": 0.5,
    }

    converted, unresolved = rebuild_media_values(row, files_root)

    assert unresolved == []
    assert isinstance(converted["img"], FakeImage)
    assert converted["img"].args == (str(image_path),)
    assert converted["img"].kwargs == {"caption": "hello"}
    assert isinstance(converted["table"], FakeTable)
    assert converted["table"].kwargs == {"columns": ["a"], "data": [[1]]}
    assert isinstance(converted["hist"], FakeHistogram)
    assert converted["hist"].kwargs == {"np_histogram": ([1, 2], [0, 1, 2])}
    assert converted["loss"] == 0.5


def test_rebuild_media_values_keeps_placeholder_when_bytes_missing(
    monkeypatch, tmp_path
) -> None:
    _install_fake_wandb(monkeypatch)

    row = {"img": IMAGE_PLACEHOLDER}
    converted, unresolved = rebuild_media_values(row, tmp_path / "files")

    assert converted == row
    assert unresolved == ["image-file:media/images/pred_0_abc.png"]


def test_rebuild_media_values_rebuilds_batched_images(monkeypatch, tmp_path) -> None:
    _install_fake_wandb(monkeypatch)
    files_root = tmp_path / "files"
    for name in ("b_0_x.png", "b_0_y.png"):
        path = files_root / "media/images" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"png")

    row = {
        "batch": {
            "_type": "images/separated",
            "count": 2,
            "filenames": ["media/images/b_0_x.png", "media/images/b_0_y.png"],
            "captions": ["one", "two"],
        }
    }

    converted, unresolved = rebuild_media_values(row, files_root)

    assert unresolved == []
    assert [img.kwargs["caption"] for img in converted["batch"]] == ["one", "two"]


def test_rebuild_media_values_rebuilds_image_with_masks_and_boxes(
    monkeypatch, tmp_path
) -> None:
    _install_fake_wandb(monkeypatch)
    files_root = tmp_path / "files"
    image_path = files_root / "media/images/img.png"
    image_path.parent.mkdir(parents=True)
    image_path.write_bytes(b"png-bytes")

    mask_path = files_root / "media/images/mask/m.mask.png"
    mask_path.parent.mkdir(parents=True)
    mask_path.write_bytes(b"mask-bytes")

    box_path = files_root / "media/metadata/boxes2D/b.boxes2D.json"
    box_path.parent.mkdir(parents=True)
    box_path.write_text(
        json.dumps(
            {
                "box_data": [
                    {
                        "position": {"minX": 0.1, "maxX": 0.5, "minY": 0.1, "maxY": 0.5},
                        "class_id": 1,
                    }
                ],
                "class_labels": {1: "car"},
            }
        )
    )

    row = {
        "pred": {
            "_type": "image-file",
            "path": "media/images/img.png",
            "masks": {
                "ground_truth": {
                    "_type": "mask",
                    "path": "media/images/mask/m.mask.png",
                }
            },
            "boxes": {
                "preds": {
                    "_type": "boxes2D",
                    "path": "media/metadata/boxes2D/b.boxes2D.json",
                }
            },
        }
    }
    overlay_singletons = {
        "mask/class_labels": {
            "pred_wandb_delimeter_ground_truth": {
                "type": "mask/class_labels",
                "key": "pred_wandb_delimeter_ground_truth",
                "value": {0: "bg", 1: "structure"},
            }
        }
    }

    converted, unresolved = rebuild_media_values(
        row, files_root, overlay_singletons=overlay_singletons
    )

    assert unresolved == []
    img = converted["pred"]
    assert isinstance(img, FakeImage)
    assert "masks" in img.kwargs and "boxes" in img.kwargs
    mask = img.kwargs["masks"]["ground_truth"]
    assert isinstance(mask, FakeImageMask)
    assert mask.val["path"] == str(mask_path)
    assert mask.val["class_labels"] == {0: "bg", 1: "structure"}
    box = img.kwargs["boxes"]["preds"]
    assert isinstance(box, FakeBoundingBoxes2D)
    # JSON stringifies class ids; they must come back as ints because the
    # real BoundingBoxes2D validator rejects string keys.
    assert box.val["class_labels"] == {1: "car"}
    assert len(box.val["box_data"]) == 1


def test_rebuild_boxes_against_real_sdk_accepts_json_class_labels(tmp_path) -> None:
    """The exported .boxes2D.json has string class ids; the real SDK must accept the rebuild."""
    from wandb.data_types import BoundingBoxes2D

    from wandb_migrate.media import _rebuild_boxes

    files_root = tmp_path / "files"
    box_path = files_root / "media/metadata/boxes2D/b.boxes2D.json"
    box_path.parent.mkdir(parents=True)
    # Exactly what the SDK writes: class_labels keys stringified by JSON.
    box_path.write_text(
        '{"box_data":[{"position":{"minX":0.1,"maxX":0.5,"minY":0.1,"maxY":0.5},'
        '"class_id":1}],"class_labels":{"1":"car"}}'
    )

    degraded: list[str] = []
    boxes = _rebuild_boxes(
        {"preds": {"_type": "boxes2D", "path": "media/metadata/boxes2D/b.boxes2D.json"}},
        files_root,
        degraded=degraded,
    )

    assert degraded == []
    assert boxes is not None and isinstance(boxes["preds"], BoundingBoxes2D)
    assert boxes["preds"]._class_labels == {1: "car"}
    # verify-runs byte-compares the box file (sha256/size), so the file the
    # SDK re-serializes for the target must equal the source file.
    assert Path(boxes["preds"]._path).read_bytes() == box_path.read_bytes()


def test_rebuild_boxes_against_real_sdk_uses_singleton_labels(tmp_path) -> None:
    from wandb_migrate.media import _rebuild_boxes

    files_root = tmp_path / "files"
    box_path = files_root / "media/metadata/boxes2D/b.boxes2D.json"
    box_path.parent.mkdir(parents=True)
    # No class_labels in the file: fall back to the config singleton, whose
    # keys are also JSON strings.
    box_path.write_text(
        '{"box_data":[{"position":{"minX":0.1,"maxX":0.5,"minY":0.1,"maxY":0.5},'
        '"class_id":2}]}'
    )
    singletons = {
        "bounding_box/class_labels": {
            "img_wandb_delimeter_preds": {"value": {"2": "truck"}}
        }
    }

    boxes = _rebuild_boxes(
        {"preds": {"_type": "boxes2D", "path": "media/metadata/boxes2D/b.boxes2D.json"}},
        files_root,
        overlay_singletons=singletons,
    )

    assert boxes is not None
    assert boxes["preds"]._class_labels == {2: "truck"}
    # The recovered labels must not be written into the target file: the
    # source file had none, and verify-runs byte-compares the two.
    assert Path(boxes["preds"]._path).read_bytes() == box_path.read_bytes()


def test_rebuild_boxes_keeps_default_labels_out_of_the_file(tmp_path) -> None:
    """A source without labels and no singleton keeps the SDK defaults, file unchanged."""
    from wandb_migrate.media import _rebuild_boxes

    files_root = tmp_path / "files"
    box_path = files_root / "media/metadata/boxes2D/b.boxes2D.json"
    box_path.parent.mkdir(parents=True)
    box_path.write_text(
        '{"box_data":[{"position":{"minX":0.1,"maxX":0.5,"minY":0.1,"maxY":0.5},'
        '"class_id":3}]}'
    )

    boxes = _rebuild_boxes(
        {"preds": {"_type": "boxes2D", "path": "media/metadata/boxes2D/b.boxes2D.json"}},
        files_root,
        overlay_singletons={},
    )

    assert boxes is not None
    assert boxes["preds"]._class_labels == {3: "class_3"}
    assert Path(boxes["preds"]._path).read_bytes() == box_path.read_bytes()


def test_rebuild_image_drops_missing_overlay_but_keeps_image(monkeypatch, tmp_path) -> None:
    """A missing mask/box file must not turn the image into a dead placeholder."""
    _install_fake_wandb(monkeypatch)
    files_root = tmp_path / "files"
    image_path = files_root / "media/images/img.png"
    image_path.parent.mkdir(parents=True)
    image_path.write_bytes(b"png-bytes")

    row = {
        "pred": {
            "_type": "image-file",
            "path": "media/images/img.png",
            "masks": {
                "ground_truth": {"_type": "mask", "path": "media/images/mask/missing.mask.png"}
            },
            "boxes": {
                "preds": {"_type": "boxes2D", "path": "media/metadata/boxes2D/missing.json"}
            },
        }
    }
    degraded: list[str] = []

    converted, unresolved = rebuild_media_values(
        row, files_root, degraded_overlays=degraded
    )

    # The image still rebuilds and re-logs (previously the whole placeholder
    # would have been kept raw, i.e. a dead source reference).
    assert unresolved == []
    img = converted["pred"]
    assert isinstance(img, FakeImage)
    assert img.args == (str(image_path),)
    assert "masks" not in img.kwargs and "boxes" not in img.kwargs
    assert sorted(degraded) == [
        "boxes[preds]:media/metadata/boxes2D/missing.json (no local bytes)",
        "mask[ground_truth]:media/images/mask/missing.mask.png (no local bytes)",
    ]


def test_rebuild_batched_images_keeps_batch_when_one_overlay_missing(
    monkeypatch, tmp_path
) -> None:
    _install_fake_wandb(monkeypatch)
    files_root = tmp_path / "files"
    for name in ("b_0.png", "b_1.png"):
        path = files_root / "media/images" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"png")
    mask_path = files_root / "media/images/mask/ok.mask.png"
    mask_path.parent.mkdir(parents=True, exist_ok=True)
    mask_path.write_bytes(b"mask")

    row = {
        "batch": {
            "_type": "images/separated",
            "count": 2,
            "filenames": ["media/images/b_0.png", "media/images/b_1.png"],
            "all_masks": [
                {"gt": {"_type": "mask", "path": "media/images/mask/ok.mask.png"}},
                {"gt": {"_type": "mask", "path": "media/images/mask/gone.mask.png"}},
            ],
        }
    }
    degraded: list[str] = []

    converted, unresolved = rebuild_media_values(row, files_root, degraded_overlays=degraded)

    assert unresolved == []
    imgs = converted["batch"]
    assert len(imgs) == 2
    assert "masks" in imgs[0].kwargs
    assert "masks" not in imgs[1].kwargs
    assert degraded == ["mask[gt]:media/images/mask/gone.mask.png (no local bytes)"]


def test_find_class_labels_refuses_ambiguous_suffix_match() -> None:
    from wandb_migrate.media import _find_class_labels

    singletons = {
        "mask/class_labels": {
            "train/pred_wandb_delimeter_gt": {"value": {"0": "bg", "1": "cat"}},
            "val/pred_wandb_delimeter_gt": {"value": {"0": "bg", "1": "dog"}},
            "other_wandb_delimeter_boxes": {"value": {"0": "x"}},
        }
    }
    # Two media keys disagree on `gt`: a guess could publish the wrong class
    # map, so nothing is returned.
    assert _find_class_labels("gt", "mask/class_labels", singletons) is None
    # Agreeing duplicates are fine, and keys come back as ints.
    singletons["mask/class_labels"]["val/pred_wandb_delimeter_gt"]["value"] = {
        "0": "bg",
        "1": "cat",
    }
    assert _find_class_labels("gt", "mask/class_labels", singletons) == {0: "bg", 1: "cat"}


def test_find_class_labels_matches_exact_parent_key() -> None:
    from wandb_migrate.media import _find_class_labels

    singletons = {
        "mask/class_labels": {
            "train/pred_wandb_delimeter_gt": {"value": {"0": "bg", "1": "cat"}},
            "val/pred_wandb_delimeter_gt": {"value": {"0": "bg", "1": "dog"}},
        }
    }
    # Ambiguous without parent key:
    assert _find_class_labels("gt", "mask/class_labels", singletons) is None
    # Resolves accurately when parent key is provided:
    assert _find_class_labels(
        "gt", "mask/class_labels", singletons, parent_key="train/pred"
    ) == {0: "bg", 1: "cat"}
    assert _find_class_labels(
        "gt", "mask/class_labels", singletons, parent_key="val/pred"
    ) == {0: "bg", 1: "dog"}


def test_rebuild_masks_falls_back_to_mask_pixel_values_when_no_class_labels(tmp_path) -> None:
    import numpy as np
    from PIL import Image as PILImage
    from wandb_migrate.media import _rebuild_masks

    files_root = tmp_path / "files"
    mask_path = files_root / "media/images/mask/m.mask.png"
    mask_path.parent.mkdir(parents=True, exist_ok=True)

    arr = np.array([[0, 1], [2, 3]], dtype=np.uint8)
    PILImage.fromarray(arr, mode="L").save(mask_path)

    rebuilt = _rebuild_masks(
        {"gt": {"path": "media/images/mask/m.mask.png"}},
        files_root,
        overlay_singletons={},
    )
    assert rebuilt is not None
    mask_obj = rebuilt["gt"]
    assert hasattr(mask_obj, "_val")
    assert mask_obj._val["class_labels"] == {0: "class_0", 1: "class_1", 2: "class_2", 3: "class_3"}



def test_rebuild_media_values_rebuilds_batched_images_with_masks_and_boxes(
    monkeypatch, tmp_path
) -> None:
    _install_fake_wandb(monkeypatch)
    files_root = tmp_path / "files"
    for name in ("b_0.png", "b_1.png"):
        path = files_root / "media/images" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"png")

    mask_path = files_root / "media/images/mask/m.mask.png"
    mask_path.parent.mkdir(parents=True, exist_ok=True)
    mask_path.write_bytes(b"mask-bytes")

    row = {
        "batch": {
            "_type": "images/separated",
            "count": 2,
            "filenames": ["media/images/b_0.png", "media/images/b_1.png"],
            "all_masks": [
                {
                    "ground_truth": {
                        "_type": "mask",
                        "path": "media/images/mask/m.mask.png",
                        "class_labels": {0: "bg", 1: "tumor"},
                    }
                },
                None,
            ],
            "all_boxes": [None, None],
        }
    }

    converted, unresolved = rebuild_media_values(row, files_root)

    assert unresolved == []
    imgs = converted["batch"]
    assert len(imgs) == 2
    assert "masks" in imgs[0].kwargs
    assert imgs[0].kwargs["masks"]["ground_truth"].val["class_labels"] == {0: "bg", 1: "tumor"}
    assert "masks" not in imgs[1].kwargs


def test_rebuild_table_reconstructs_media_cells(monkeypatch, tmp_path) -> None:
    _install_fake_wandb(monkeypatch)
    files_root = tmp_path / "files"
    image_path = files_root / "media/images/cell_abc.png"
    image_path.parent.mkdir(parents=True)
    image_path.write_bytes(b"png-bytes")
    # The full table.json staged from the run_table artifact: its image column
    # holds real image-file placeholders, not the run-file "Image" string.
    table_path = files_root / "media/table/preds_0_a.table.json"
    table_path.parent.mkdir(parents=True)
    table_path.write_text(
        json.dumps(
            {
                "columns": ["id", "image"],
                "data": [
                    [
                        "0",
                        {
                            "_type": "image-file",
                            "path": "media/images/cell_abc.png",
                            "format": "png",
                        },
                    ]
                ],
            }
        )
    )
    row = {"preds": {"_type": "table-file", "path": "media/table/preds_0_a.table.json"}}

    converted, unresolved = rebuild_media_values(row, files_root)

    assert unresolved == []
    table = converted["preds"]
    assert isinstance(table, FakeTable)
    assert table.kwargs["columns"] == ["id", "image"]
    assert table.kwargs["data"][0][0] == "0"
    cell = table.kwargs["data"][0][1]
    assert isinstance(cell, FakeImage)
    assert cell.args == (str(image_path),)


def test_rebuild_table_missing_cell_bytes_keeps_placeholder(
    monkeypatch, tmp_path
) -> None:
    _install_fake_wandb(monkeypatch)
    files_root = tmp_path / "files"
    table_path = files_root / "media/table/preds_0_a.table.json"
    table_path.parent.mkdir(parents=True)
    table_path.write_text(
        json.dumps(
            {
                "columns": ["id", "image"],
                "data": [
                    [
                        "0",
                        {
                            "_type": "image-file",
                            "path": "media/images/missing.png",
                            "format": "png",
                        },
                    ]
                ],
            }
        )
    )
    row = {"preds": {"_type": "table-file", "path": "media/table/preds_0_a.table.json"}}

    converted, unresolved = rebuild_media_values(row, files_root)

    # One missing cell byte fails the whole table so the raw placeholder is kept
    # rather than logging a table with holes.
    assert converted == row
    assert unresolved == ["table-file:media/table/preds_0_a.table.json"]


def test_stage_table_artifact_media_overlays_full_table(tmp_path) -> None:
    from wandb_migrate.media import stage_table_artifact_media

    files_root = tmp_path / "files"
    # The degraded run-file copy already staged by download_run_media_files.
    degraded = files_root / "media/table/preds_1_deg.table.json"
    degraded.parent.mkdir(parents=True)
    degraded.write_text(
        json.dumps({"columns": ["id", "image"], "data": [["0", "Image"]]})
    )

    class FakeManifest:
        entries = {"preds.table.json": object(), "media/images/cell.png": object()}

    class FakeArtifact:
        type = "run_table"
        name = "run-r1-preds:v0"
        manifest = FakeManifest()

        def download(self, root):
            root = Path(root)
            (root / "media/images").mkdir(parents=True, exist_ok=True)
            (root / "media/images/cell.png").write_bytes(b"png-bytes")
            (root / "preds.table.json").write_text(
                json.dumps(
                    {
                        "columns": ["id", "image"],
                        "data": [
                            [
                                "0",
                                {
                                    "_type": "image-file",
                                    "path": "media/images/cell.png",
                                    "format": "png",
                                },
                            ]
                        ],
                    }
                )
            )
            return str(root)

    class FakeRun:
        id = "r1"

        def logged_artifacts(self):
            return [FakeArtifact()]

    entries = stage_table_artifact_media(
        FakeRun(), {"preds": "media/table/preds_1_deg.table.json"}, files_root
    )

    # The degraded run-file table is replaced by the artifact's full table.
    full = json.loads(degraded.read_text())
    assert full["data"][0][1]["_type"] == "image-file"
    # The referenced image bytes land where import resolves them.
    assert (files_root / "media/images/cell.png").read_bytes() == b"png-bytes"
    statuses = {e["path"]: e["status"] for e in entries}
    assert statuses["media/table/preds_1_deg.table.json"] == "downloaded"
    assert statuses["media/images/cell.png"] == "downloaded"


_TABLE_PATH = "media/table/bigtable_40_x.table.json"


def _plain_table_artifact(name: str, rows: int, marker: int = 2) -> type:
    """A run_table artifact with no media holding a ``rows``-row table."""

    class FakeArtifact:
        type = "run_table"
        manifest = SimpleNamespace(entries={"t.table.json": object()})

        def download(self, root):
            root = Path(root)
            (root / "t.table.json").write_text(
                json.dumps({"data": [[i, i * marker] for i in range(rows)]})
            )
            return str(root)

    FakeArtifact.name = name
    return FakeArtifact


def _write_run_table(files_root, rows: int, path: str = _TABLE_PATH) -> None:
    f = files_root / path
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps({"data": [[i, i] for i in range(rows)]}))


def _rows(files_root, path: str = _TABLE_PATH) -> int:
    return len(json.loads((files_root / path).read_text())["data"])


def _stage(files_root, artifacts, refs=None, placeholders=None, **kw):
    """Stage placeholders against a fake run's run_table artifacts."""
    from wandb_migrate.media import stage_table_artifact_media

    run = SimpleNamespace(id="r1", logged_artifacts=lambda: [a() for a in artifacts])
    return stage_table_artifact_media(
        run,
        placeholders or {"bigtable": _TABLE_PATH},
        files_root,
        table_artifact_refs=refs,
        **kw,
    )


def _stub_refs(monkeypatch, by_ref: dict, artifacts: dict):
    """Patch the ref boundary: ref -> qualified name -> artifact instance."""
    from wandb_migrate import media as media_mod

    monkeypatch.setattr(media_mod, "_resolve_table_artifact_ref", by_ref.get)
    requested = []

    def _artifact(name):
        requested.append(name)
        return artifacts[name]

    import wandb

    monkeypatch.setattr(
        wandb, "Api", lambda **kw: SimpleNamespace(artifact=_artifact)
    )
    return requested


def _v0(monkeypatch, tmp_path, copy: str):
    """Build the suspect-copy fixture; return (files_root, refs, requested, v0)."""
    files_root = tmp_path / "files"
    if copy == "below-cap":
        _write_run_table(files_root, 5)
    elif copy == "cap":
        _write_run_table(files_root, 10_000)
    elif copy == "missing":
        files_root.mkdir(parents=True)
    else:
        bad = files_root / _TABLE_PATH
        bad.parent.mkdir(parents=True)
        bad.write_text(copy)
    v0 = _plain_table_artifact("run-r1-bigtable:v0", 16_000)
    ref = "wandb-client-artifact://cid-v0/t.table.json"
    requested = _stub_refs(
        monkeypatch, {ref: "e/p/run-r1-bigtable:v0"}, {"e/p/run-r1-bigtable:v0": v0()}
    )
    return files_root, {_TABLE_PATH: ref}, requested, v0


@pytest.mark.parametrize(
    "copy", ["below-cap", "cap", "missing", "null", "[]", '"text"', '{"data": 1}']
)
def test_table_artifact_staging_by_copy_state(monkeypatch, tmp_path, copy) -> None:
    """Suspect copies are overlaid via the ref; a complete copy pays nothing."""
    files_root, refs, requested, v0 = _v0(monkeypatch, tmp_path, copy)
    entries = _stage(files_root, [v0], refs)
    if copy == "below-cap":
        assert entries == [] and requested == [] and _rows(files_root) == 5
    else:
        assert _rows(files_root) == 16_000
        assert requested == ["e/p/run-r1-bigtable:v0"]
        assert [e["status"] for e in entries] == ["downloaded"]


def test_table_artifact_stages_ref_named_version_over_positional(
    monkeypatch, tmp_path
) -> None:
    """Overwritten 5 -> 16,000 rows stages the version its ref names."""
    files_root = tmp_path / "files"
    _write_run_table(files_root, 10_000)
    v0 = _plain_table_artifact("run-r1-bigtable:v0", 5)
    v1 = _plain_table_artifact("run-r1-bigtable:v1", 16_000)
    ref = "wandb-client-artifact://cid-v1/t.table.json"
    requested = _stub_refs(
        monkeypatch,
        {ref: "e/p/run-r1-bigtable:v1"},
        {"e/p/run-r1-bigtable:v1": v1()},
    )
    entries = _stage(files_root, [v0, v1], {_TABLE_PATH: ref})
    assert _rows(files_root) == 16_000
    assert requested == ["e/p/run-r1-bigtable:v1"]
    assert [e["status"] for e in entries] == ["downloaded"]


def test_table_artifact_repeated_contents_stage_each_step_by_ref(
    monkeypatch, tmp_path
) -> None:
    """Deduped logs (3 paths, 2 versions) stage each step's own ref."""
    files_root = tmp_path / "files"
    paths = [f"media/table/results_{i}_h.table.json" for i in (0, 1, 2)]
    for p in paths:
        _write_run_table(files_root, 10_000, path=p)
    v0 = _plain_table_artifact("run-r1-results:v0", 10_000, marker=1)  # A
    v1 = _plain_table_artifact("run-r1-results:v1", 16_000, marker=3)  # B
    refs = {p: f"wandb-client-artifact://c{i}/t.json" for i, p in enumerate(paths)}
    _stub_refs(
        monkeypatch,
        {
            refs[paths[0]]: "e/p/run-r1-results:v0",
            refs[paths[1]]: "e/p/run-r1-results:v0",
            refs[paths[2]]: "e/p/run-r1-results:v1",
        },
        {"e/p/run-r1-results:v0": v0(), "e/p/run-r1-results:v1": v1()},
    )
    entries = _stage(
        files_root, [v0, v1], refs, placeholders={"results": paths}
    )
    for p in paths[:2]:
        data = json.loads((files_root / p).read_text())["data"]
        assert data[-1] == [9999, 9999]  # step's own A, not B
    data = json.loads((files_root / paths[2]).read_text())["data"]
    assert data[-1] == [15_999, 47_997]
    assert sorted(e["path"] for e in entries) == sorted(paths)


def test_plain_table_unresolved_ref_is_not_overlaid(monkeypatch, tmp_path) -> None:
    """An unresolvable ref on a plain table keeps the run-file copy."""
    files_root = tmp_path / "files"
    _write_run_table(files_root, 10_000)
    v0 = _plain_table_artifact("run-r1-bigtable:v0", 5)
    v1 = _plain_table_artifact("run-r1-bigtable:v1", 16_000)
    _stub_refs(monkeypatch, {}, {})  # every ref resolves to None
    entries = _stage(
        files_root,
        [v0, v1],
        {_TABLE_PATH: "wandb-client-artifact://cid/t.table.json"},
    )
    assert _rows(files_root) == 10_000
    assert [(e["status"], e["reason"]) for e in entries] == [
        ("skipped", "table_artifact_unresolved")
    ]


def test_table_artifact_ref_pressure_escalates(monkeypatch, tmp_path) -> None:
    """Server pressure during ref resolution re-raises under the stop flag."""
    from wandb_migrate import media as media_mod

    files_root = tmp_path / "files"
    _write_run_table(files_root, 10_000)
    err = RuntimeError("HTTP 429 Too Many Requests")
    err.response = SimpleNamespace(status_code=429, headers={})  # type: ignore[attr-defined]

    def _raise(q, v):
        raise err

    monkeypatch.setattr(media_mod, "_table_ref_gql", _raise)
    v0 = _plain_table_artifact("run-r1-bigtable:v0", 16_000)
    ref = "wandb-client-artifact://cid/t.table.json"
    with pytest.raises(RuntimeError, match="429"):
        _stage(files_root, [v0], {_TABLE_PATH: ref}, stop_on_server_pressure=True)
    # Without the flag it degrades to a skipped entry, never aborting.
    entries = _stage(files_root, [v0], {_TABLE_PATH: ref})
    assert [e["status"] for e in entries] == ["skipped"]
    assert _rows(files_root) == 10_000


def _media_table_artifact(name: str, rows: int) -> type:
    """A run_table artifact whose manifest embeds one media file."""

    class FakeArtifact:
        type = "run_table"
        manifest = SimpleNamespace(
            entries={"t.table.json": object(), "media/images/cell.png": object()}
        )

        def download(self, root):
            root = Path(root)
            (root / "media/images").mkdir(parents=True, exist_ok=True)
            (root / "media/images/cell.png").write_bytes(b"png")
            (root / "t.table.json").write_text(
                json.dumps({"data": [[i, i] for i in range(rows)]})
            )
            return str(root)

    FakeArtifact.name = name
    return FakeArtifact


def _exploding_table_artifact(name: str) -> type:
    """A media-bearing run_table artifact whose download always fails."""

    class FakeArtifact:
        type = "run_table"
        manifest = SimpleNamespace(
            entries={"t.table.json": object(), "media/images/cell.png": object()}
        )

        def download(self, root):
            raise OSError("temporary read failure")

    FakeArtifact.name = name
    return FakeArtifact


def test_media_fallback_keeps_per_candidate_errors(tmp_path) -> None:
    """A failing older media candidate cannot stop a later one."""
    files_root = tmp_path / "files"
    files_root.mkdir(parents=True)
    bad = _exploding_table_artifact("run-r1-bigtable:v0")
    good = _media_table_artifact("run-r1-bigtable:v1", 3)

    entries = _stage(files_root, [bad, good])

    assert _rows(files_root) == 3
    assert (files_root / "media/images/cell.png").read_bytes() == b"png"
    statuses = [(e["status"], e.get("error_type")) for e in entries]
    assert ("error", "OSError") in statuses
    assert sum(s == "downloaded" for s, _ in statuses) >= 2


def test_ref_artifact_fetch_uses_source_http_timeout(
    monkeypatch, tmp_path
) -> None:
    """WANDB_HTTP_TIMEOUT reaches the Api used for ref-resolved fetches."""
    files_root, refs, requested, v0 = _v0(monkeypatch, tmp_path, "cap")
    monkeypatch.setenv("WANDB_HTTP_TIMEOUT", "20")
    captured = {}
    import wandb

    monkeypatch.setattr(
        wandb,
        "Api",
        lambda **kw: captured.update(kw)
        or SimpleNamespace(artifact=lambda name: v0()),
    )

    _stage(files_root, [v0], refs)

    assert captured.get("timeout") == 20
    assert _rows(files_root) == 16_000


def _mapping_entry(version: int) -> dict:
    return {
        "versionIndex": version,
        "artifactType": {"name": "run_table"},
        "artifactSequence": {
            "name": "run-r1-bigtable",
            "project": {"name": "p", "entityName": "e"},
        },
    }


@pytest.mark.parametrize(
    "entry", ["good", None, "wrong-type", "incomplete"]
)
def test_resolve_table_artifact_ref(monkeypatch, entry) -> None:
    """Usable mappings resolve to ``e/p/seq:vN``; the rest give ``None``."""
    from wandb_migrate import media as media_mod
    from wandb_migrate import registry

    assert media_mod._resolve_table_artifact_ref("https://host/x/y") is None
    good = _mapping_entry(1)
    if entry == "wrong-type":
        good["artifactType"] = {"name": "model"}
    elif entry == "incomplete":
        del good["artifactSequence"]["name"]
    elif entry is None:
        good = None
    # Patch the shared retry wrapper so _table_ref_gql itself is exercised.
    monkeypatch.setattr(
        registry, "_gql", lambda q, v: {"clientIDMapping": {"entry": good}}
    )
    resolved = media_mod._resolve_table_artifact_ref(
        "wandb-client-artifact://cid/t.table.json"
    )
    assert resolved == ("e/p/run-r1-bigtable:v1" if entry == "good" else None)


def test_rebuild_table_reconstructs_all_rows_from_staged_copy(
    monkeypatch, tmp_path
) -> None:
    """A staged full table rebuilds every row, not the 10,000-row cap."""
    _install_fake_wandb(monkeypatch)
    files_root = tmp_path / "files"
    _write_run_table(files_root, 16_000)
    row = {"bigtable": {"_type": "table-file", "path": _TABLE_PATH}}
    converted, unresolved = rebuild_media_values(row, files_root)
    assert unresolved == []
    table = converted["bigtable"]
    assert isinstance(table, FakeTable)
    assert len(table.kwargs["data"]) == 16_000


def test_stage_table_artifact_media_serializes_shared_placeholder(tmp_path) -> None:
    """Versions overflowing the placeholder list share paths[-1]; last wins."""
    from wandb_migrate.media import stage_table_artifact_media

    files_root = tmp_path / "files"
    dest = files_root / "media/table/preds_0.table.json"

    def make_artifact(version: int, payload: str):
        class FakeManifest:
            entries = {"preds.table.json": object(), "media/images/cell.png": object()}

        class FakeArtifact:
            type = "run_table"
            name = f"run-r1-preds:v{version}"
            manifest = FakeManifest()

            def download(self, root):
                root = Path(root)
                (root / "media/images").mkdir(parents=True, exist_ok=True)
                (root / "preds.table.json").write_text(json.dumps({
                    "columns": ["version"], "data": [[payload]],
                }))
                return str(root)

        return FakeArtifact()

    class FakeRun:
        id = "r1"

        def logged_artifacts(self):
            return [make_artifact(1, "v1-content"), make_artifact(2, "v2-content")]

    entries = stage_table_artifact_media(
        FakeRun(), {"preds": "media/table/preds_0.table.json"}, files_root
    )

    # Both versions resolve to paths[-1] and must apply in logged-artifact order.
    assert json.loads(dest.read_text())["data"] == [["v2-content"]]
    assert all(e["status"] == "downloaded" for e in entries)


def test_stage_table_artifact_media_matches_sanitized_name(tmp_path) -> None:
    from wandb_migrate.media import stage_table_artifact_media
    from wandb.sdk.artifacts._internal_artifact import sanitize_artifact_name

    files_root = tmp_path / "files"
    degraded = files_root / "media/table/bbox_table.json"
    degraded.parent.mkdir(parents=True)
    degraded.write_text(
        json.dumps({"columns": ["id", "image"], "data": [["0", "Image"]]})
    )

    class FakeManifest:
        entries = {"table.table.json": object(), "media/images/cell.png": object()}

    key = "Predictions/BBox Table"
    sanitized_art_name = sanitize_artifact_name(f"run-r1-{key}")

    class FakeArtifact:
        type = "run_table"
        name = f"{sanitized_art_name}:v0"
        manifest = FakeManifest()

        def download(self, root):
            root = Path(root)
            (root / "media/images").mkdir(parents=True, exist_ok=True)
            (root / "media/images/cell.png").write_bytes(b"png-bytes")
            (root / "table.table.json").write_text(
                json.dumps(
                    {
                        "columns": ["id", "image"],
                        "data": [
                            [
                                "0",
                                {
                                    "_type": "image-file",
                                    "path": "media/images/cell.png",
                                    "format": "png",
                                },
                            ]
                        ],
                    }
                )
            )
            return str(root)

    class FakeRun:
        id = "r1"

        def logged_artifacts(self):
            return [FakeArtifact()]

    entries = stage_table_artifact_media(
        FakeRun(), {key: "media/table/bbox_table.json"}, files_root
    )

    full = json.loads(degraded.read_text())
    assert full["data"][0][1]["_type"] == "image-file"
    assert (files_root / "media/images/cell.png").read_bytes() == b"png-bytes"
    statuses = {e["path"]: e["status"] for e in entries}
    assert statuses["media/table/bbox_table.json"] == "downloaded"
    assert statuses["media/images/cell.png"] == "downloaded"


def test_stage_table_artifact_media_skips_tables_without_media(tmp_path) -> None:
    from wandb_migrate.media import stage_table_artifact_media

    files_root = tmp_path / "files"
    files_root.mkdir()
    # A complete sub-cap run-file copy: no media and below the SDK row cap, so
    # the artifact adds nothing and must not be downloaded.
    run_file = files_root / "media/table/preds_1_deg.table.json"
    run_file.parent.mkdir(parents=True)
    run_file.write_text(
        json.dumps({"columns": ["id"], "data": [[i] for i in range(5)]})
    )

    class FakeManifest:
        entries = {"preds.table.json": object()}  # no media/ entries

    class FakeArtifact:
        type = "run_table"
        name = "run-r1-preds:v0"
        manifest = FakeManifest()

        def download(self, root):  # pragma: no cover - must not be called
            raise AssertionError("download should be skipped for media-less tables")

    class FakeRun:
        id = "r1"

        def logged_artifacts(self):
            return [FakeArtifact()]

    entries = stage_table_artifact_media(
        FakeRun(), {"preds": "media/table/preds_1_deg.table.json"}, files_root
    )

    assert entries == []


def test_rebuild_table_with_overlays_and_classes(monkeypatch, tmp_path) -> None:
    _install_fake_wandb(monkeypatch)
    files_root = tmp_path / "files"
    image_path = files_root / "media/images/cell_abc.png"
    image_path.parent.mkdir(parents=True)
    image_path.write_bytes(b"png-bytes")

    mask_path = files_root / "media/images/mask/m_abc.mask.png"
    mask_path.parent.mkdir(parents=True)
    mask_path.write_bytes(b"mask-bytes")

    cls_path = files_root / "media/classes/cls_abc.classes.json"
    cls_path.parent.mkdir(parents=True)
    cls_path.write_text(
        json.dumps(
            {
                "_type": "classes",
                "class_set": [{"id": 0, "name": "background"}, {"id": 1, "name": "face"}],
            }
        )
    )

    table_path = files_root / "media/table/preds_0_a.table.json"
    table_path.parent.mkdir(parents=True)
    table_path.write_text(
        json.dumps(
            {
                "columns": ["id", "image"],
                "data": [
                    [
                        "0",
                        {
                            "_type": "image-file",
                            "path": "media/images/cell_abc.png",
                            "format": "png",
                            "classes": {
                                "type": "classes-file",
                                "path": "media/classes/cls_abc.classes.json",
                            },
                            "masks": {
                                "ground_truth": {
                                    "_type": "mask",
                                    "path": "media/images/mask/m_abc.mask.png",
                                }
                            },
                            "boxes": {
                                "predictions": [
                                    {
                                        "box_caption": "face",
                                        "class_id": 1,
                                        "position": {
                                            "minX": 0.1,
                                            "minY": 0.1,
                                            "maxX": 0.5,
                                            "maxY": 0.5,
                                        },
                                        "scores": {"conf": 0.9},
                                    }
                                ]
                            },
                        },
                    ]
                ],
            }
        )
    )
    row = {"preds": {"_type": "table-file", "path": "media/table/preds_0_a.table.json"}}

    converted, unresolved = rebuild_media_values(row, files_root)

    assert unresolved == []
    table = converted["preds"]
    assert isinstance(table, FakeTable)
    cell = table.kwargs["data"][0][1]
    assert isinstance(cell, FakeImage)
    assert cell.kwargs["masks"]["ground_truth"].val["class_labels"] == {0: "background", 1: "face"}
    assert cell.kwargs["boxes"]["predictions"].val["class_labels"] == {0: "background", 1: "face"}
    assert isinstance(cell.kwargs["classes"], FakeClasses)
    assert cell.kwargs["classes"]._class_set == [{"id": 0, "name": "background"}, {"id": 1, "name": "face"}]


def test_rebuild_table_with_overlays_against_real_sdk_serializes_to_artifact(tmp_path) -> None:
    """Real W&B SDK must serialize reconstructed table with overlays to artifact without ValueError."""
    import io
    from PIL import Image as PILImage
    import wandb
    from wandb_migrate.media import rebuild_media_values

    buf = io.BytesIO()
    PILImage.new("RGB", (10, 10), color="white").save(buf, format="PNG")
    png_bytes = buf.getvalue()

    files_root = tmp_path / "files"
    image_path = files_root / "media/images/cell_abc.png"
    image_path.parent.mkdir(parents=True)
    image_path.write_bytes(png_bytes)

    mask_path = files_root / "media/images/mask/m_abc.mask.png"
    mask_path.parent.mkdir(parents=True)
    mask_path.write_bytes(png_bytes)

    cls_path = files_root / "media/classes/cls_abc.classes.json"
    cls_path.parent.mkdir(parents=True)
    cls_path.write_text(
        json.dumps(
            {
                "_type": "classes",
                "class_set": [{"id": 0, "name": "background"}, {"id": 1, "name": "face"}],
            }
        )
    )

    table_path = files_root / "media/table/preds_0_a.table.json"
    table_path.parent.mkdir(parents=True)
    table_path.write_text(
        json.dumps(
            {
                "columns": ["id", "image"],
                "data": [
                    [
                        "0",
                        {
                            "_type": "image-file",
                            "path": "media/images/cell_abc.png",
                            "format": "png",
                            "classes": {
                                "type": "classes-file",
                                "path": "media/classes/cls_abc.classes.json",
                            },
                            "masks": {
                                "ground_truth": {
                                    "_type": "mask",
                                    "path": "media/images/mask/m_abc.mask.png",
                                }
                            },
                            "boxes": {
                                "predictions": [
                                    {
                                        "box_caption": "face",
                                        "class_id": 1,
                                        "position": {
                                            "minX": 0.1,
                                            "minY": 0.1,
                                            "maxX": 0.5,
                                            "maxY": 0.5,
                                        },
                                    }
                                ]
                            },
                        },
                    ]
                ],
            }
        )
    )
    row = {"preds": {"_type": "table-file", "path": "media/table/preds_0_a.table.json"}}

    converted, unresolved = rebuild_media_values(row, files_root)
    assert unresolved == []
    table = converted["preds"]
    assert isinstance(table, wandb.Table)

    class DummyArtifact(wandb.Artifact):
        def __init__(self):
            self._added_local_paths = {}

        def add_file(self, *a, **k):
            class Entry:
                path = "dummy"
                digest = "dummy"
            return Entry()

        def add(self, *a, **k):
            class Entry:
                path = "dummy"
                digest = "dummy"
            return Entry()

    result = table.to_json(DummyArtifact())
    assert result["columns"] == ["id", "image"]
    cell_result = result["data"][0][1]
    assert cell_result["_type"] == "image-file"
    assert "classes" in cell_result
    assert "masks" in cell_result
    assert "boxes" in cell_result


def test_stage_table_artifact_media_stages_multiple_step_versions(tmp_path) -> None:
    from wandb_migrate.media import stage_table_artifact_media

    files_root = tmp_path / "files"
    deg30 = files_root / "media/table/preds_30.table.json"
    deg62 = files_root / "media/table/preds_62.table.json"
    deg94 = files_root / "media/table/preds_94.table.json"
    for d in (deg30, deg62, deg94):
        d.parent.mkdir(parents=True, exist_ok=True)
        d.write_text(json.dumps({"columns": ["id"], "data": [["degraded"]]}))

    class FakeManifest:
        entries = {"preds.table.json": object(), "media/images/cell.png": object()}

    class FakeArtifact:
        def __init__(self, name: str, step_val: str) -> None:
            self.type = "run_table"
            self.name = name
            self.manifest = FakeManifest()
            self.step_val = step_val

        def download(self, root):
            root = Path(root)
            (root / "media/images").mkdir(parents=True, exist_ok=True)
            (root / "media/images/cell.png").write_bytes(b"png-bytes")
            (root / "preds.table.json").write_text(
                json.dumps({"columns": ["id"], "data": [[self.step_val]]})
            )
            return str(root)

    class FakeRun:
        id = "r1"

        def logged_artifacts(self):
            return [
                FakeArtifact("run-r1-preds:v0", "step-30"),
                FakeArtifact("run-r1-preds:v1", "step-62"),
                FakeArtifact("run-r1-preds:v2", "step-94"),
            ]

    table_placeholders = {
        "preds": [
            "media/table/preds_30.table.json",
            "media/table/preds_62.table.json",
            "media/table/preds_94.table.json",
        ]
    }
    entries = stage_table_artifact_media(FakeRun(), table_placeholders, files_root)
    assert len(entries) > 0

    assert json.loads(deg30.read_text())["data"] == [["step-30"]]
    assert json.loads(deg62.read_text())["data"] == [["step-62"]]
    assert json.loads(deg94.read_text())["data"] == [["step-94"]]


def _incremental_placeholder(increment_num: int, *, nrows: int) -> dict[str, Any]:
    # Run-file naming follows the real SDK shape <key>_<increment>_<hash>,
    # which the importer's series identity derivation relies on.
    previous = [f"media/table/t_{i}_h{i}.table.json" for i in range(increment_num)]
    return {
        "_type": "incremental-table-file",
        "path": f"media/table/t_{increment_num}_h{increment_num}.table.json",
        "sha256": "cc" * 32,
        "size": 50,
        "ncols": 1,
        "nrows": nrows,
        "log_mode": "INCREMENTAL",
        "increment_num": increment_num,
        "previous_increments_paths": previous,
    }


def test_collect_media_paths_includes_previous_increments(tmp_path) -> None:
    row = {"t": _incremental_placeholder(1, nrows=2)}

    assert collect_media_paths(row) == {
        "media/table/t_0_h0.table.json",
        "media/table/t_1_h1.table.json",
    }


def test_normalize_reconciles_incremental_and_materialized_tables() -> None:
    expected = _incremental_placeholder(1, nrows=2)
    # Importing materializes the increments into a regular IMMUTABLE table with
    # the same cumulative shape.
    actual = {
        "_type": "table-file",
        "path": "media/table/t_full.table.json",
        "sha256": "dd" * 32,
        "size": 120,
        "ncols": 1,
        "nrows": 2,
        "log_mode": "IMMUTABLE",
    }
    mismatched = dict(actual, nrows=3)

    assert normalize_media_for_compare(expected) == normalize_media_for_compare(actual)
    assert normalize_media_for_compare(expected) != normalize_media_for_compare(mismatched)


def test_normalize_keeps_bokeh_content_digest() -> None:
    expected = {
        "_type": "bokeh-file",
        "path": "media/bokeh/p_src.bokeh.json",
        "sha256": "aa" * 32,
        "size": 512,
    }
    # Bokeh relogs are byte-identical, so only the upload path may differ.
    actual = dict(expected, path="media/bokeh/p_tgt.bokeh.json")
    corrupted = dict(actual, sha256="bb" * 32)

    assert normalize_media_for_compare(expected) == normalize_media_for_compare(actual)
    assert normalize_media_for_compare(expected) != normalize_media_for_compare(corrupted)


def test_rebuild_media_values_rebuilds_bokeh_from_bundled_bytes(
    monkeypatch, tmp_path
) -> None:
    _install_fake_wandb(monkeypatch)
    files_root = tmp_path / "files"
    bokeh_path = files_root / "media/bokeh/p.bokeh.json"
    bokeh_path.parent.mkdir(parents=True)
    bokeh_path.write_text(json.dumps({"roots": []}))

    row = {"b": {"_type": "bokeh-file", "path": "media/bokeh/p.bokeh.json"}}
    converted, unresolved = rebuild_media_values(row, files_root)

    assert unresolved == []
    assert isinstance(converted["b"], FakeBokeh)
    assert converted["b"].args == (str(bokeh_path),)


def test_rebuild_media_values_rebuilds_trace_tree_from_inline_dumps(
    monkeypatch, tmp_path
) -> None:
    _install_fake_wandb(monkeypatch)
    root_span = {
        "span_id": "s1",
        "name": "root",
        "start_time_ms": 1,
        "end_time_ms": 2,
        "status_code": "SUCCESS",
        "status_message": None,
        "attributes": {"attr_1": 1},
        "results": [{"inputs": {"q": "hi"}, "outputs": {"a": "yo"}}],
        "child_spans": None,
        "span_kind": "LLM",
    }
    placeholder = {
        "_type": "wb_trace_tree",
        "root_span_dumps": json.dumps(root_span),
        "model_dict_dumps": json.dumps({"_kind": "openai"}),
        "model_hash": "abc123",
    }

    converted, unresolved = rebuild_media_values(
        {"trace": placeholder}, tmp_path / "files"
    )

    assert unresolved == []
    tree = converted["trace"]
    assert isinstance(tree, FakeTraceTree)
    assert tree.kwargs["model_dict"] == {"_kind": "openai"}
    span = tree.kwargs["root_span"]
    assert isinstance(span, FakeSpan)
    assert span.kwargs["name"] == "root"
    assert span.kwargs["status_code"] == "SUCCESS"
    assert span.kwargs["results"] == [{"inputs": {"q": "hi"}, "outputs": {"a": "yo"}}]


def test_rebuild_media_values_rebuilds_graph_from_bundled_json(
    monkeypatch, tmp_path
) -> None:
    _install_fake_wandb(monkeypatch)
    files_root = tmp_path / "files"
    graph_path = files_root / "media/graph/graph_0.graph.json"
    graph_path.parent.mkdir(parents=True)
    graph_path.write_text(
        json.dumps(
            {
                "format": "keras",
                "nodes": [
                    {"name": "dense", "id": "dense", "class_name": "Dense"},
                    {"name": "out", "id": "out", "class_name": "Dense"},
                ],
                "edges": [["dense", "out"]],
            }
        )
    )
    placeholder = {
        "_type": "graph-file",
        "path": "media/graph/graph_0.graph.json",
        "sha256": "aa" * 32,
        "size": 10,
    }

    converted, unresolved = rebuild_media_values({"g": placeholder}, files_root)

    assert unresolved == []
    graph = converted["g"]
    assert isinstance(graph, FakeGraph)
    assert graph.format == "keras"
    assert [node._attributes["id"] for node in graph.nodes] == ["dense", "out"]
    assert graph.nodes[0]._attributes["class_name"] == "Dense"
    assert graph.edges == [(graph.nodes_by_id["dense"], graph.nodes_by_id["out"])]


def _write_increment_files(files_root: Path, *payloads: dict[str, Any]) -> None:
    for increment, payload in enumerate(payloads):
        path = files_root / f"media/table/t_{increment}_h{increment}.table.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload))


def test_rebuild_media_values_materializes_incremental_table_without_state(
    monkeypatch, tmp_path
) -> None:
    _install_fake_wandb(monkeypatch)
    files_root = tmp_path / "files"
    _write_increment_files(
        files_root,
        {"columns": ["a"], "data": [[1]]},
        {"columns": ["a"], "data": [[2]]},
    )

    row = {"t": _incremental_placeholder(1, nrows=2)}
    converted, unresolved = rebuild_media_values(row, files_root)

    assert unresolved == []
    assert isinstance(converted["t"], FakeTable)
    assert converted["t"].kwargs == {"columns": ["a"], "data": [[1], [2]]}


def test_rebuild_media_values_replays_incremental_series_natively(
    monkeypatch, tmp_path
) -> None:
    _install_fake_wandb(monkeypatch)
    files_root = tmp_path / "files"
    _write_increment_files(
        files_root,
        {"columns": ["a"], "data": [[1]]},
        {"columns": ["a"], "data": [[2]]},
    )

    replay = IncrementalTableReplay()
    row0, unresolved0 = rebuild_media_values(
        {"t": _incremental_placeholder(0, nrows=1)}, files_root, replay
    )
    row1, unresolved1 = rebuild_media_values(
        {"t": _incremental_placeholder(1, nrows=2)}, files_root, replay
    )

    assert unresolved0 == [] and unresolved1 == []
    assert replay.fallbacks == []
    # The same live INCREMENTAL table instance is returned for every
    # increment of a series; each rebuild appends only the new delta rows.
    assert row0["t"] is row1["t"]
    assert isinstance(row1["t"], FakeTable)
    assert row1["t"].kwargs == {
        "columns": ["a"],
        "log_mode": "INCREMENTAL",
        "data": [[1], [2]],
    }


def test_rebuild_media_values_replay_catches_up_skipped_increments(
    monkeypatch, tmp_path
) -> None:
    # A history row missing from the bundle must not silently drop its delta:
    # the next replayed increment reads all deltas since the last one.
    _install_fake_wandb(monkeypatch)
    files_root = tmp_path / "files"
    _write_increment_files(
        files_root,
        {"columns": ["a"], "data": [[1]]},
        {"columns": ["a"], "data": [[2]]},
        {"columns": ["a"], "data": [[3]]},
    )

    replay = IncrementalTableReplay()
    row0, _ = rebuild_media_values(
        {"t": _incremental_placeholder(0, nrows=1)}, files_root, replay
    )
    row2, unresolved = rebuild_media_values(
        {"t": _incremental_placeholder(2, nrows=3)}, files_root, replay
    )

    assert unresolved == []
    assert row2["t"] is row0["t"]
    assert row2["t"].kwargs["data"] == [[1], [2], [3]]


def test_rebuild_media_values_replay_materializes_restarted_series(
    monkeypatch, tmp_path
) -> None:
    _install_fake_wandb(monkeypatch)
    files_root = tmp_path / "files"
    _write_increment_files(files_root, {"columns": ["a"], "data": [[1]]})
    restarted_path = files_root / "media/table/t_0_hz.table.json"
    restarted_path.write_text(json.dumps({"columns": ["a"], "data": [[9]]}))

    first = _incremental_placeholder(0, nrows=1)
    restarted = dict(
        _incremental_placeholder(0, nrows=1),
        path="media/table/t_0_hz.table.json",
    )

    replay = IncrementalTableReplay()
    row0, _ = rebuild_media_values({"t": first}, files_root, replay)
    row1, unresolved = rebuild_media_values({"t": restarted}, files_root, replay)

    # Increment numbering going backwards marks the series broken; the
    # restarted occurrence is materialized from its own accumulated content.
    assert unresolved == []
    assert row1["t"] is not row0["t"]
    assert row1["t"].kwargs == {"columns": ["a"], "data": [[9]]}
    assert replay.fallbacks == [
        "incremental-table-file:media/table/t_0_hz.table.json"
    ]


def test_rebuild_media_values_keeps_incremental_placeholder_when_increment_missing(
    monkeypatch, tmp_path
) -> None:
    _install_fake_wandb(monkeypatch)
    files_root = tmp_path / "files"
    # Only the latest increment is bundled; increment 0 is missing.
    path = files_root / "media/table/t_1_h1.table.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({"columns": ["a"], "data": [[2]]}))

    row = {"t": _incremental_placeholder(1, nrows=2)}
    converted, unresolved = rebuild_media_values(row, files_root)

    assert converted == row
    assert unresolved == ["incremental-table-file:media/table/t_1_h1.table.json"]


def test_rebuild_media_values_accumulates_increments_from_artifact_uris(
    monkeypatch, tmp_path
) -> None:
    # Live exports record previous increments as wandb-client-artifact:// URIs
    # with unreliable basenames (the first increment serializes as None-...),
    # while the bytes land in the bundle under the run-file naming of the
    # placeholder's own path. The list position links the two.
    _install_fake_wandb(monkeypatch)
    files_root = tmp_path / "files"
    for name, payload in (
        ("incremental_table_0_hasha", {"columns": ["a"], "data": [[1]]}),
        ("incremental_table_1_hashb", {"columns": ["a"], "data": [[2]]}),
        ("incremental_table_2_hashc", {"columns": ["a"], "data": [[3]]}),
    ):
        path = files_root / f"media/table/{name}.table.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(payload))

    placeholder = {
        "_type": "incremental-table-file",
        "path": "media/table/incremental_table_2_hashc.table.json",
        "sha256": "cc" * 32,
        "size": 50,
        "ncols": 1,
        "nrows": 3,
        "log_mode": "INCREMENTAL",
        "increment_num": 2,
        "previous_increments_paths": [
            "wandb-client-artifact://idzero/None-1784936012193.incremental_table.table.json",
            "wandb-client-artifact://idone/1-1784936022615.incremental_table.table.json",
        ],
    }

    converted, unresolved = rebuild_media_values({"t": placeholder}, files_root)

    assert unresolved == []
    assert isinstance(converted["t"], FakeTable)
    assert converted["t"].kwargs == {"columns": ["a"], "data": [[1], [2], [3]]}

    # Native replay resolves the same URI-listed increments by list position.
    replay = IncrementalTableReplay()
    replayed, replay_unresolved = rebuild_media_values(
        {"t": placeholder}, files_root, replay
    )
    assert replay_unresolved == []
    assert replay.fallbacks == []
    assert replayed["t"].kwargs == {
        "columns": ["a"],
        "log_mode": "INCREMENTAL",
        "data": [[1], [2], [3]],
    }


def test_rebuild_media_values_rebuilds_histogram_from_packed_bins(
    monkeypatch, tmp_path
) -> None:
    _install_fake_wandb(monkeypatch)

    row = {
        "hist": {
            "_type": "histogram",
            "values": [1, 2],
            "packedBins": {"count": 2, "min": 0.0, "size": 0.5},
        }
    }
    converted, unresolved = rebuild_media_values(row, tmp_path / "files")

    assert unresolved == []
    assert isinstance(converted["hist"], FakeHistogram)
    assert converted["hist"].kwargs == {"np_histogram": ([1, 2], [0.0, 0.5, 1.0])}


def test_rebuild_media_values_restores_audio_batch_metadata(
    monkeypatch, tmp_path
) -> None:
    # A path-built wandb.Audio leaves _duration/_sample_rate None, and the
    # SDK emits the batch durations/sampleRates from those private attrs, so
    # the rebuild must restore them from the source placeholder.
    _install_fake_wandb(monkeypatch)
    files_root = tmp_path / "files"
    for name in ("clip_0_x.wav", "clip_1_y.wav"):
        path = files_root / "media/audio" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"wav")

    row = {
        "batch": {
            "_type": "audio",
            "count": 2,
            "audio": [
                {
                    "_type": "audio-file",
                    "path": "media/audio/clip_0_x.wav",
                    "caption": "item 0",
                    "sha256": "aa" * 32,
                    "size": 3,
                },
                {
                    "_type": "audio-file",
                    "path": "media/audio/clip_1_y.wav",
                    "caption": "item 1",
                    "sha256": "bb" * 32,
                    "size": 3,
                },
            ],
            "captions": ["item 0", "item 1"],
            "durations": [1, 1],
            "sampleRates": [16000, 16000],
        }
    }
    converted, unresolved = rebuild_media_values(row, files_root)

    assert unresolved == []
    batch = converted["batch"]
    assert [type(audio) for audio in batch] == [FakeAudio, FakeAudio]
    assert [audio.kwargs["caption"] for audio in batch] == ["item 0", "item 1"]
    assert [audio._duration for audio in batch] == [1, 1]
    assert [audio._sample_rate for audio in batch] == [16000, 16000]


def test_rebuild_media_values_rebuilds_video_batch(monkeypatch, tmp_path) -> None:
    _install_fake_wandb(monkeypatch)
    files_root = tmp_path / "files"
    for name in ("v_0_x.mp4", "v_0_y.gif"):
        path = files_root / "media/videos" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"video")

    row = {
        "batch": {
            "_type": "videos",
            "count": 2,
            "videos": [
                {
                    "_type": "video-file",
                    "path": "media/videos/v_0_x.mp4",
                    "sha256": "aa" * 32,
                    "size": 5,
                    "width": 64,
                    "height": 48,
                },
                {
                    "_type": "video-file",
                    "path": "media/videos/v_0_y.gif",
                    "sha256": "bb" * 32,
                    "size": 5,
                },
            ],
            "captions": ["one", "two"],
        }
    }
    converted, unresolved = rebuild_media_values(row, files_root)

    assert unresolved == []
    batch = converted["batch"]
    assert [type(video) for video in batch] == [FakeVideo, FakeVideo]
    assert batch[0].args == (str(files_root / "media/videos/v_0_x.mp4"),)
    # Batch-level captions are injected into each rebuilt video, and the
    # tensor-derived dimensions are restored from the source placeholder.
    assert [video.kwargs["caption"] for video in batch] == ["one", "two"]
    assert [video.kwargs["format"] for video in batch] == ["mp4", "gif"]
    assert (batch[0]._width, batch[0]._height) == (64, 48)
    assert not hasattr(batch[1], "_width")


def test_rebuild_media_values_rebuilds_html_batch(monkeypatch, tmp_path) -> None:
    _install_fake_wandb(monkeypatch)
    files_root = tmp_path / "files"
    for name in ("page_0_x.html", "page_0_y.html"):
        path = files_root / "media/html" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("<b>hi</b>")

    row = {
        "batch": {
            "_type": "html",
            "count": 2,
            "html": [
                {"_type": "html-file", "path": "media/html/page_0_x.html"},
                {"_type": "html-file", "path": "media/html/page_0_y.html"},
            ],
        }
    }
    converted, unresolved = rebuild_media_values(row, files_root)

    assert unresolved == []
    batch = converted["batch"]
    assert [type(html) for html in batch] == [FakeHtml, FakeHtml]
    assert [html.kwargs for html in batch] == [{"inject": False}, {"inject": False}]


def test_rebuild_media_values_rebuilds_object3d_batch(monkeypatch, tmp_path) -> None:
    _install_fake_wandb(monkeypatch)
    files_root = tmp_path / "files"
    path = files_root / "media/object3D/cloud_0_ab.pts.json"
    path.parent.mkdir(parents=True)
    path.write_text("[[0, 0, 0]]")

    row = {
        "batch": {
            "_type": "object3D",
            "count": 1,
            # Batch filenames are basenames relative to the media subdir; the
            # full run-file paths live in the nested placeholders.
            "filenames": ["cloud_0_ab.pts.json"],
            "objects": [
                {
                    "_type": "object3D-file",
                    "path": "media/object3D/cloud_0_ab.pts.json",
                    "sha256": "dd" * 32,
                    "size": 11,
                }
            ],
        }
    }
    converted, unresolved = rebuild_media_values(row, files_root)

    assert unresolved == []
    batch = converted["batch"]
    assert [type(obj) for obj in batch] == [FakeObject3D]
    assert batch[0].args[0].name == str(path)


def test_rebuild_media_values_rebuilds_molecule_batch(monkeypatch, tmp_path) -> None:
    _install_fake_wandb(monkeypatch)
    files_root = tmp_path / "files"
    for name in ("m_0_x.pdb", "m_0_y.pdb"):
        path = files_root / "media/molecule" / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("HETATM")

    # The molecule batch carries only run-file paths; captions serialize as
    # `false` when no item has one.
    row = {
        "batch": {
            "_type": "molecule",
            "count": 2,
            "filenames": ["media/molecule/m_0_x.pdb", "media/molecule/m_0_y.pdb"],
            "captions": False,
        }
    }
    converted, unresolved = rebuild_media_values(row, files_root)

    assert unresolved == []
    batch = converted["batch"]
    assert [type(mol) for mol in batch] == [FakeMolecule, FakeMolecule]
    assert batch[0].args == (str(files_root / "media/molecule/m_0_x.pdb"),)
    assert [mol.kwargs["caption"] for mol in batch] == [None, None]

    captioned = dict(row["batch"], captions=["first", "second"])
    converted, _ = rebuild_media_values({"batch": captioned}, files_root)
    assert [mol.kwargs["caption"] for mol in converted["batch"]] == [
        "first",
        "second",
    ]


def test_rebuild_media_values_keeps_batch_placeholder_when_bytes_missing(
    monkeypatch, tmp_path
) -> None:
    _install_fake_wandb(monkeypatch)
    files_root = tmp_path / "files"
    # Only the first video is bundled; the second is missing, so the whole
    # batch must stay a raw placeholder instead of importing a partial list.
    path = files_root / "media/videos/v_0_x.mp4"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"video")

    row = {
        "batch": {
            "_type": "videos",
            "count": 2,
            "videos": [
                {"_type": "video-file", "path": "media/videos/v_0_x.mp4"},
                {"_type": "video-file", "path": "media/videos/v_0_missing.mp4"},
            ],
            "captions": False,
        }
    }
    converted, unresolved = rebuild_media_values(row, files_root)

    assert converted == row
    assert unresolved == ["videos"]


def test_normalize_drops_molecule_batch_filenames() -> None:
    expected = {
        "_type": "molecule",
        "count": 1,
        "filenames": ["media/molecule/m_src.pdb"],
        "captions": ["caffeine"],
    }
    actual = dict(expected, filenames=["media/molecule/m_tgt.pdb"])
    mismatched = dict(actual, captions=["aspirin"])

    assert normalize_media_for_compare(expected) == normalize_media_for_compare(actual)
    assert normalize_media_for_compare(expected) != normalize_media_for_compare(
        mismatched
    )


def test_rebuild_media_values_keeps_object3d_caption(monkeypatch, tmp_path) -> None:
    _install_fake_wandb(monkeypatch)
    files_root = tmp_path / "files"
    path = files_root / "media/object3D/cloud_0_ab.pts.json"
    path.parent.mkdir(parents=True)
    path.write_text("[[0, 0, 0]]")

    row = {
        "embedding": {
            "_type": "object3D-file",
            "path": "media/object3D/cloud_0_ab.pts.json",
            "caption": "Point cloud phase 3.00",
            "sha256": "dd" * 32,
            "size": 11,
        }
    }
    converted, unresolved = rebuild_media_values(row, files_root)

    assert unresolved == []
    obj = converted["embedding"]
    assert isinstance(obj, FakeObject3D)
    assert obj.args[0].name == str(path)
    assert obj.kwargs == {"caption": "Point cloud phase 3.00"}


def test_normalize_reconciles_packed_and_explicit_histogram_bins() -> None:
    packed = {
        "_type": "histogram",
        "values": [1, 2],
        "packedBins": {"count": 2, "min": 0.0, "size": 0.5},
    }
    explicit = {"_type": "histogram", "values": [1, 2], "bins": [0.0, 0.5, 1.0]}

    assert normalize_media_for_compare(packed) == normalize_media_for_compare(explicit)


class FakeMediaFile:
    def __init__(self, path: str, payload: bytes) -> None:
        self._path = path
        self._payload = payload

    def download(self, root: str, replace: bool = False) -> None:
        target = Path(root) / self._path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(self._payload)


class FakeMediaSourceRun:
    id = "r1"
    name = "train"
    display_name = "train"
    state = "finished"
    created_at = None
    tags: list[str] = []
    notes = None
    group = None
    job_type = None
    url = None
    config: dict[str, Any] = {}

    def __init__(self, missing: bool = False) -> None:
        self._missing = missing
        self.summary_metrics = {"img": IMAGE_PLACEHOLDER, "acc": 0.9}

    def scan_history(self, page_size: int = 1000):
        yield {"_step": 0, "img": IMAGE_PLACEHOLDER, "loss": 1.0}

    def file(self, path: str) -> FakeMediaFile:
        if self._missing:
            raise ValueError(f"file not found: {path}")
        return FakeMediaFile(path, b"png-bytes")


def _spec() -> CloneSpec:
    return CloneSpec.default(
        source=ProjectRef.parse("source/project"),
        target=ProjectRef.parse("target/project"),
    )


class _SingleRunApi:
    def __init__(self, run: Any) -> None:
        self._run = run

    def runs(self, path, filters=None, order=None, per_page=100):
        return [self._run]


def test_run_export_downloads_media_files(tmp_path) -> None:
    bundle = RunBundleExporter(api=_SingleRunApi(FakeMediaSourceRun())).export(
        spec=_spec(), bundle_root=tmp_path
    )

    local = bundle / "runs/r1/files/media/images/pred_0_abc.png"
    assert local.read_bytes() == b"png-bytes"
    manifest = json.loads((bundle / "runs/r1/media_manifest.json").read_text())
    assert manifest["referenced_paths"] == ["media/images/pred_0_abc.png"]
    assert manifest["files"][0]["status"] == "downloaded"
    record = json.loads((bundle / "runs/index.jsonl").read_text())
    assert record["media_files"] == 1
    assert record["media_errors"] == 0


def test_run_export_media_download_can_be_disabled(tmp_path) -> None:
    bundle = RunBundleExporter(api=_SingleRunApi(FakeMediaSourceRun())).export(
        spec=_spec(),
        bundle_root=tmp_path,
        options=RunExportOptions(download_media=False),
    )

    assert not (bundle / "runs/r1/files").exists()
    manifest = json.loads((bundle / "runs/r1/media_manifest.json").read_text())
    assert manifest["download_media"] is False
    assert manifest["referenced_paths"] == ["media/images/pred_0_abc.png"]


def test_run_export_records_media_download_error_and_continues(tmp_path) -> None:
    bundle = RunBundleExporter(api=_SingleRunApi(FakeMediaSourceRun(missing=True))).export(
        spec=_spec(), bundle_root=tmp_path
    )

    manifest = json.loads((bundle / "runs/r1/media_manifest.json").read_text())
    assert manifest["files"][0]["status"] == "error"
    record = json.loads((bundle / "runs/index.jsonl").read_text())
    assert record["media_files"] == 0
    assert record["media_errors"] == 1


def test_import_run_relogs_media_and_strips_summary_placeholders(
    monkeypatch, tmp_path
) -> None:
    logged_rows: list[dict[str, Any]] = []

    class FakeSettings:
        def __init__(self, **kwargs) -> None:
            pass

    class FakeRun:
        def __init__(self) -> None:
            self.summary = {}

        def log(self, row, step=None) -> None:
            logged_rows.append(row)

        def finish(self, exit_code=None) -> None:
            pass

    fake_run_holder: list[FakeRun] = []

    def fake_init(**kwargs):
        run = FakeRun()
        fake_run_holder.append(run)
        return run

    _install_fake_wandb(monkeypatch, init=fake_init, Settings=FakeSettings)

    run_dir = tmp_path / "runs/r1"
    _write_json(
        run_dir / "metadata.json",
        {
            "id": "r1",
            "name": "train",
            "state": "finished",
            "config": {},
            "summary": {"img": IMAGE_PLACEHOLDER, "acc": 0.9},
        },
    )
    _append_jsonl(
        run_dir / "history.jsonl",
        {"_step": 0, "img": IMAGE_PLACEHOLDER, "loss": 1.0},
    )
    image_path = run_dir / "files/media/images/pred_0_abc.png"
    image_path.parent.mkdir(parents=True)
    image_path.write_bytes(b"png-bytes")

    _import_run(tmp_path, {"id": "r1", "bundle_path": "runs/r1"}, ProjectRef.parse("target/project"))

    assert isinstance(logged_rows[0]["img"], FakeImage)
    assert logged_rows[0]["loss"] == 1.0
    summary = fake_run_holder[0].summary
    assert summary["acc"] == 0.9
    assert "img" not in summary


class FakeTargetRun:
    name = "train"
    state = "finished"
    group = None
    job_type = None
    tags: list[str] = []
    config: dict[str, Any] = {}

    def __init__(
        self,
        summary_metrics: dict[str, Any],
        history: list[dict[str, Any]],
        files: dict[str, bytes] | None = None,
    ) -> None:
        self.summary_metrics = summary_metrics
        self.history = history
        self.files = files or {}

    def scan_history(self, keys=None, page_size: int = 1000):
        yield from self.history

    def file(self, path: str) -> FakeMediaFile:
        if path not in self.files:
            raise ValueError(f"file not found: {path}")
        return FakeMediaFile(path, self.files[path])


class FakeTargetApi:
    def __init__(self, run: FakeTargetRun) -> None:
        self._run = run

    def run(self, path: str) -> FakeTargetRun:
        assert path == "target/project/r1"
        return self._run


def test_run_parity_verifier_ignores_relogged_media_paths(tmp_path) -> None:
    target_run = FakeTargetRun(
        summary_metrics={
            "img": dict(IMAGE_PLACEHOLDER, path="media/images/pred_0_relog.png"),
        },
        history=[
            {
                "_step": 0,
                "img": dict(IMAGE_PLACEHOLDER, path="media/images/pred_0_relog.png"),
                "loss": 1.0,
            }
        ],
    )
    bundle = _write_media_run_bundle(
        tmp_path,
        history=[{"_step": 0, "img": IMAGE_PLACEHOLDER, "loss": 1.0}],
        summary={"img": IMAGE_PLACEHOLDER},
    )

    report = RunParityVerifier(api=FakeTargetApi(target_run)).verify(bundle_root=bundle)

    assert report["summary"]["ok"] is True


def _table_placeholder(path: str, *, nrows: int = 2, ncols: int = 2) -> dict[str, Any]:
    return {
        "_type": "table-file",
        "path": path,
        "sha256": "aa" * 32,
        "size": 100,
        "ncols": ncols,
        "nrows": nrows,
    }


def _write_bundle_file(files_root: Path, path: str, payload: bytes) -> None:
    target = files_root / path
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(payload)


def test_verify_media_content_table_tolerates_relog_drift(tmp_path) -> None:
    files_root = tmp_path / "files"
    _write_bundle_file(
        files_root,
        "media/table/t_src.table.json",
        json.dumps({"columns": ["a", "b"], "data": [[1, 0.08849995389521093], [2, 0.5]]}).encode(),
    )
    target_run = FakeTargetRun(
        {},
        [],
        files={
            "media/table/t_tgt.table.json": json.dumps(
                {"data": [[1, 0.0884999538952], [2, 0.5]], "columns": ["a", "b"]}
            ).encode(),
        },
    )

    mismatches, skipped = verify_media_content(
        target_run=target_run,
        files_root=files_root,
        expected_summary={"t": _table_placeholder("media/table/t_src.table.json")},
        actual_summary={"t": _table_placeholder("media/table/t_tgt.table.json")},
        expected_history=[],
        actual_history=[],
    )

    assert mismatches == []
    assert skipped == []


def test_verify_media_content_table_reports_cell_row_and_column(tmp_path) -> None:
    files_root = tmp_path / "files"
    _write_bundle_file(
        files_root,
        "media/table/t_src.table.json",
        json.dumps({"columns": ["a", "b"], "data": [[1, 0.5], [2, 0.75]]}).encode(),
    )
    target_run = FakeTargetRun(
        {},
        [],
        files={
            "media/table/t_tgt.table.json": json.dumps(
                {"columns": ["a", "b"], "data": [[1, 0.5], [2, 0.99]]}
            ).encode(),
        },
    )

    mismatches, skipped = verify_media_content(
        target_run=target_run,
        files_root=files_root,
        expected_summary={"t": _table_placeholder("media/table/t_src.table.json")},
        actual_summary={"t": _table_placeholder("media/table/t_tgt.table.json")},
        expected_history=[],
        actual_history=[],
    )

    assert skipped == []
    assert len(mismatches) == 1
    assert "row 1" in mismatches[0]
    assert "'b'" in mismatches[0]
    assert "expected 0.75" in mismatches[0]


def test_verify_media_content_table_reports_shape_mismatches(tmp_path) -> None:
    files_root = tmp_path / "files"
    _write_bundle_file(
        files_root,
        "media/table/t_src.table.json",
        json.dumps({"columns": ["a", "b"], "data": [[1, 0.5], [2, 0.75]]}).encode(),
    )
    target_run = FakeTargetRun(
        {},
        [],
        files={
            "media/table/t_tgt.table.json": json.dumps(
                {"columns": ["a", "b"], "data": [[1, 0.5]]}
            ).encode(),
        },
    )

    mismatches, _ = verify_media_content(
        target_run=target_run,
        files_root=files_root,
        expected_summary={"t": _table_placeholder("media/table/t_src.table.json")},
        actual_summary={"t": _table_placeholder("media/table/t_tgt.table.json")},
        expected_history=[],
        actual_history=[],
    )

    assert mismatches == ["summary['t']: table row count differs: expected 2, got 1"]


def test_verify_media_content_pairs_history_rows_by_step(tmp_path) -> None:
    files_root = tmp_path / "files"
    _write_bundle_file(
        files_root,
        "media/table/t_src.table.json",
        json.dumps({"columns": ["a"], "data": [[1]]}).encode(),
    )
    target_run = FakeTargetRun(
        {},
        [],
        files={
            "media/table/t_tgt.table.json": json.dumps(
                {"columns": ["a"], "data": [[2]]}
            ).encode(),
        },
    )

    mismatches, _ = verify_media_content(
        target_run=target_run,
        files_root=files_root,
        expected_summary={},
        actual_summary={},
        expected_history=[
            {"_step": 5, "t": _table_placeholder("media/table/t_src.table.json", nrows=1, ncols=1)}
        ],
        # Same step arrives at a different list position on the target side.
        actual_history=[
            {"_step": 4, "loss": 1.0},
            {"_step": 5, "t": _table_placeholder("media/table/t_tgt.table.json", nrows=1, ncols=1)},
        ],
    )

    assert len(mismatches) == 1
    assert mismatches[0].startswith("history[0]['t']: table cell differs")


def test_verify_media_content_chart_ignores_uid_and_precision_drift(tmp_path) -> None:
    files_root = tmp_path / "files"
    _write_bundle_file(
        files_root,
        "media/plotly/c_src.plotly.json",
        json.dumps(
            {"data": [{"uid": "aaa", "y": [0.08849995389521093]}], "layout": {"title": "t"}}
        ).encode(),
    )
    chart_placeholder = {"_type": "plotly-file", "path": "media/plotly/c_src.plotly.json"}
    target_files = {
        "media/plotly/c_tgt.plotly.json": json.dumps(
            {"layout": {"title": "t"}, "data": [{"uid": "bbb", "y": [0.0884999538952]}]}
        ).encode(),
        "media/plotly/c_bad.plotly.json": json.dumps(
            {"layout": {"title": "t"}, "data": [{"uid": "bbb", "y": [0.2]}]}
        ).encode(),
    }
    target_run = FakeTargetRun({}, [], files=target_files)

    ok_mismatches, _ = verify_media_content(
        target_run=target_run,
        files_root=files_root,
        expected_summary={"c": chart_placeholder},
        actual_summary={"c": {"_type": "plotly-file", "path": "media/plotly/c_tgt.plotly.json"}},
        expected_history=[],
        actual_history=[],
    )
    bad_mismatches, _ = verify_media_content(
        target_run=target_run,
        files_root=files_root,
        expected_summary={"c": chart_placeholder},
        actual_summary={"c": {"_type": "plotly-file", "path": "media/plotly/c_bad.plotly.json"}},
        expected_history=[],
        actual_history=[],
    )

    assert ok_mismatches == []
    assert bad_mismatches == ["summary['c']: chart content differs"]


def test_verify_media_content_compares_graph_json(tmp_path) -> None:
    files_root = tmp_path / "files"
    graph_json = {
        "format": "keras",
        "nodes": [{"name": "dense", "id": "dense", "class_name": "Dense"}],
        "edges": [],
    }
    _write_bundle_file(
        files_root, "media/graph/g_src.graph.json", json.dumps(graph_json).encode()
    )
    graph_placeholder = {"_type": "graph-file", "path": "media/graph/g_src.graph.json"}
    corrupted = dict(graph_json, nodes=[{"name": "conv", "id": "conv", "class_name": "Conv2D"}])
    target_run = FakeTargetRun(
        {},
        [],
        files={
            # Key order drift from re-serialization must not fail parity.
            "media/graph/g_tgt.graph.json": json.dumps(
                {"edges": [], "nodes": graph_json["nodes"], "format": "keras"}
            ).encode(),
            "media/graph/g_bad.graph.json": json.dumps(corrupted).encode(),
        },
    )

    ok_mismatches, _ = verify_media_content(
        target_run=target_run,
        files_root=files_root,
        expected_summary={"g": graph_placeholder},
        actual_summary={"g": {"_type": "graph-file", "path": "media/graph/g_tgt.graph.json"}},
        expected_history=[],
        actual_history=[],
    )
    bad_mismatches, _ = verify_media_content(
        target_run=target_run,
        files_root=files_root,
        expected_summary={"g": graph_placeholder},
        actual_summary={"g": {"_type": "graph-file", "path": "media/graph/g_bad.graph.json"}},
        expected_history=[],
        actual_history=[],
    )

    assert ok_mismatches == []
    assert bad_mismatches == ["summary['g']: graph content differs"]


def test_verify_media_content_compares_batched_image_bytes(tmp_path) -> None:
    files_root = tmp_path / "files"
    _write_bundle_file(files_root, "media/images/b_0_x.png", b"one")
    _write_bundle_file(files_root, "media/images/b_0_y.png", b"two")
    expected_batch = {
        "_type": "images/separated",
        "count": 2,
        "filenames": ["media/images/b_0_x.png", "media/images/b_0_y.png"],
    }
    actual_batch = {
        "_type": "images/separated",
        "count": 2,
        "filenames": ["media/images/t_0_x.png", "media/images/t_0_y.png"],
    }
    target_run = FakeTargetRun(
        {},
        [],
        files={"media/images/t_0_x.png": b"one", "media/images/t_0_y.png": b"CORRUPT"},
    )

    mismatches, skipped = verify_media_content(
        target_run=target_run,
        files_root=files_root,
        expected_summary={"batch": expected_batch},
        actual_summary={"batch": actual_batch},
        expected_history=[],
        actual_history=[],
    )

    assert skipped == []
    assert len(mismatches) == 1
    assert mismatches[0].startswith("summary['batch'][1]: image bytes differ")


def test_verify_media_content_compares_molecule_batch_bytes(tmp_path) -> None:
    files_root = tmp_path / "files"
    _write_bundle_file(files_root, "media/molecule/m_0_x.pdb", b"HETATM one")
    _write_bundle_file(files_root, "media/molecule/m_0_y.pdb", b"HETATM two")
    expected_batch = {
        "_type": "molecule",
        "count": 2,
        "filenames": ["media/molecule/m_0_x.pdb", "media/molecule/m_0_y.pdb"],
        "captions": False,
    }
    actual_batch = {
        "_type": "molecule",
        "count": 2,
        "filenames": ["media/molecule/t_0_x.pdb", "media/molecule/t_0_y.pdb"],
        "captions": False,
    }
    target_run = FakeTargetRun(
        {},
        [],
        files={
            "media/molecule/t_0_x.pdb": b"HETATM one",
            "media/molecule/t_0_y.pdb": b"CORRUPT",
        },
    )

    mismatches, skipped = verify_media_content(
        target_run=target_run,
        files_root=files_root,
        expected_summary={"batch": expected_batch},
        actual_summary={"batch": actual_batch},
        expected_history=[],
        actual_history=[],
    )

    assert skipped == []
    assert len(mismatches) == 1
    assert mismatches[0].startswith("summary['batch'][1]: molecule bytes differ")


def test_verify_media_content_skips_without_bundled_bytes(tmp_path) -> None:
    target_run = FakeTargetRun({}, [], files={})

    mismatches, skipped = verify_media_content(
        target_run=target_run,
        files_root=tmp_path / "files",
        expected_summary={"t": _table_placeholder("media/table/t_src.table.json")},
        actual_summary={"t": _table_placeholder("media/table/t_tgt.table.json")},
        expected_history=[],
        actual_history=[],
    )

    assert mismatches == []
    assert skipped == ["summary['t']: no bundled bytes for 'media/table/t_src.table.json' (bundle exported with --media none?)"]


def test_verify_media_content_reports_missing_target_file(tmp_path) -> None:
    files_root = tmp_path / "files"
    _write_bundle_file(
        files_root,
        "media/table/t_src.table.json",
        json.dumps({"columns": ["a"], "data": [[1]]}).encode(),
    )
    target_run = FakeTargetRun({}, [], files={})

    mismatches, _ = verify_media_content(
        target_run=target_run,
        files_root=files_root,
        expected_summary={"t": _table_placeholder("media/table/t_src.table.json")},
        actual_summary={"t": _table_placeholder("media/table/t_missing.table.json")},
        expected_history=[],
        actual_history=[],
    )

    assert len(mismatches) == 1
    assert "could not download target file 'media/table/t_missing.table.json'" in mismatches[0]


def test_run_parity_verifier_deep_media_catches_table_content_change(tmp_path) -> None:
    # Structurally identical placeholders (same shape/columns) hide a changed
    # cell from the standard check; only --deep-media catches it.
    expected_placeholder = _table_placeholder("media/table/t_src.table.json")
    actual_placeholder = _table_placeholder("media/table/t_tgt.table.json")
    bundle = _write_media_run_bundle(
        tmp_path,
        history=[{"_step": 0, "t": expected_placeholder}],
        summary={"t": expected_placeholder},
    )
    _write_bundle_file(
        bundle / "runs/r1/files",
        "media/table/t_src.table.json",
        json.dumps({"columns": ["a", "b"], "data": [[1, 0.5], [2, 0.75]]}).encode(),
    )
    target_run = FakeTargetRun(
        summary_metrics={"t": actual_placeholder},
        history=[{"_step": 0, "t": actual_placeholder}],
        files={
            "media/table/t_tgt.table.json": json.dumps(
                {"columns": ["a", "b"], "data": [[1, 0.5], [2, 0.99]]}
            ).encode(),
        },
    )

    shallow = RunParityVerifier(api=FakeTargetApi(target_run)).verify(bundle_root=bundle)
    deep = RunParityVerifier(api=FakeTargetApi(target_run)).verify(
        bundle_root=bundle, deep_media=True
    )

    assert shallow["summary"]["ok"] is True
    assert deep["summary"]["ok"] is False
    assert deep["deep_media"] is True
    mismatches = deep["runs"][0]["mismatches"]
    # The same wrong cell is reported for both the summary and the history row.
    assert any(item.startswith("summary['t']: table cell differs") for item in mismatches)
    assert any(item.startswith("history[0]['t']: table cell differs") for item in mismatches)


def test_run_parity_verifier_deep_media_passes_on_matching_content(tmp_path) -> None:
    expected_placeholder = _table_placeholder("media/table/t_src.table.json")
    actual_placeholder = _table_placeholder("media/table/t_tgt.table.json")
    bundle = _write_media_run_bundle(
        tmp_path,
        history=[{"_step": 0, "t": expected_placeholder}],
        summary={"t": expected_placeholder},
    )
    table_payload = json.dumps({"columns": ["a", "b"], "data": [[1, 0.5], [2, 0.75]]}).encode()
    _write_bundle_file(bundle / "runs/r1/files", "media/table/t_src.table.json", table_payload)
    target_run = FakeTargetRun(
        summary_metrics={"t": actual_placeholder},
        history=[{"_step": 0, "t": actual_placeholder}],
        files={"media/table/t_tgt.table.json": table_payload},
    )

    report = RunParityVerifier(api=FakeTargetApi(target_run)).verify(
        bundle_root=bundle, deep_media=True
    )

    assert report["summary"]["ok"] is True


def test_verify_media_content_checks_incremental_table_accumulation(tmp_path) -> None:
    files_root = tmp_path / "files"
    _write_bundle_file(
        files_root,
        "media/table/t_0_h0.table.json",
        json.dumps({"columns": ["a"], "data": [[1]]}).encode(),
    )
    _write_bundle_file(
        files_root,
        "media/table/t_1_h1.table.json",
        json.dumps({"columns": ["a"], "data": [[2]]}).encode(),
    )
    materialized = {
        "_type": "table-file",
        "path": "media/table/t_full.table.json",
        "ncols": 1,
        "nrows": 2,
    }
    expected_history = [
        {"_step": 0, "t": _incremental_placeholder(0, nrows=1)},
        {"_step": 1, "t": _incremental_placeholder(1, nrows=2)},
    ]
    # Intermediate steps carry their own materialized tables; only the final
    # state is content-checked, so the step-0 file is deliberately absent
    # from the target's files.
    actual_history = [
        {
            "_step": 0,
            "t": {
                "_type": "table-file",
                "path": "media/table/t_step0.table.json",
                "ncols": 1,
                "nrows": 1,
            },
        },
        {"_step": 1, "t": materialized},
    ]
    target_ok = FakeTargetRun(
        {},
        [],
        files={
            "media/table/t_full.table.json": json.dumps(
                {"columns": ["a"], "data": [[1], [2]]}
            ).encode(),
        },
    )
    target_bad = FakeTargetRun(
        {},
        [],
        files={
            "media/table/t_full.table.json": json.dumps(
                {"columns": ["a"], "data": [[1], [99]]}
            ).encode(),
        },
    )

    ok_mismatches, ok_skipped = verify_media_content(
        target_run=target_ok,
        files_root=files_root,
        expected_summary={"t": _incremental_placeholder(1, nrows=2)},
        actual_summary={"t": materialized},
        expected_history=expected_history,
        actual_history=actual_history,
    )
    bad_mismatches, _ = verify_media_content(
        target_run=target_bad,
        files_root=files_root,
        expected_summary={"t": _incremental_placeholder(1, nrows=2)},
        actual_summary={"t": materialized},
        expected_history=expected_history,
        actual_history=actual_history,
    )

    assert ok_mismatches == []
    assert ok_skipped == []
    assert bad_mismatches == [
        "summary['t']: table cell differs at row 1, column 'a': expected 2, got 99"
    ]


def _target_incremental_placeholder(increment_num: int, *, nrows: int) -> dict[str, Any]:
    """A read-back placeholder from a natively replayed target run.

    Its own ``path`` is a target run-file path holding only that increment's
    delta; previous increments are client-artifact URIs, as the live SDK
    records them.
    """
    return {
        "_type": "incremental-table-file",
        "path": f"media/table/t_{increment_num}_tgt{increment_num}.table.json",
        "sha256": "ee" * 32,
        "size": 50,
        "ncols": 1,
        "nrows": nrows,
        "log_mode": "INCREMENTAL",
        "increment_num": increment_num,
        "previous_increments_paths": [
            f"wandb-client-artifact://tgtid{i}/{i}-123.t.table.json"
            for i in range(increment_num)
        ],
    }


def test_verify_media_content_checks_natively_replayed_incremental_target(
    tmp_path,
) -> None:
    files_root = tmp_path / "files"
    _write_bundle_file(
        files_root,
        "media/table/t_0_h0.table.json",
        json.dumps({"columns": ["a"], "data": [[1]]}).encode(),
    )
    _write_bundle_file(
        files_root,
        "media/table/t_1_h1.table.json",
        json.dumps({"columns": ["a"], "data": [[2]]}).encode(),
    )
    expected_history = [
        {"_step": 0, "t": _incremental_placeholder(0, nrows=1)},
        {"_step": 1, "t": _incremental_placeholder(1, nrows=2)},
    ]
    actual_history = [
        {"_step": 0, "t": _target_incremental_placeholder(0, nrows=1)},
        {"_step": 1, "t": _target_incremental_placeholder(1, nrows=2)},
    ]
    target_files_ok = {
        "media/table/t_0_tgt0.table.json": json.dumps(
            {"columns": ["a"], "data": [[1]]}
        ).encode(),
        "media/table/t_1_tgt1.table.json": json.dumps(
            {"columns": ["a"], "data": [[2]]}
        ).encode(),
    }
    target_files_bad = dict(
        target_files_ok,
        **{
            "media/table/t_1_tgt1.table.json": json.dumps(
                {"columns": ["a"], "data": [[99]]}
            ).encode()
        },
    )

    ok_mismatches, ok_skipped = verify_media_content(
        target_run=FakeTargetRun({}, [], files=target_files_ok),
        files_root=files_root,
        expected_summary={"t": _incremental_placeholder(1, nrows=2)},
        actual_summary={"t": _target_incremental_placeholder(1, nrows=2)},
        expected_history=expected_history,
        actual_history=actual_history,
    )
    bad_mismatches, _ = verify_media_content(
        target_run=FakeTargetRun({}, [], files=target_files_bad),
        files_root=files_root,
        expected_summary={"t": _incremental_placeholder(1, nrows=2)},
        actual_summary={"t": _target_incremental_placeholder(1, nrows=2)},
        expected_history=expected_history,
        actual_history=actual_history,
    )

    assert ok_mismatches == []
    assert ok_skipped == []
    assert bad_mismatches == [
        "summary['t']: table cell differs at row 1, column 'a': expected 2, got 99"
    ]


def test_verify_media_content_skips_replayed_target_with_missing_increment(
    tmp_path,
) -> None:
    files_root = tmp_path / "files"
    _write_bundle_file(
        files_root,
        "media/table/t_0_h0.table.json",
        json.dumps({"columns": ["a"], "data": [[1]]}).encode(),
    )
    _write_bundle_file(
        files_root,
        "media/table/t_1_h1.table.json",
        json.dumps({"columns": ["a"], "data": [[2]]}).encode(),
    )
    # Only the final increment appears in the compared rows, so the target's
    # increment 0 run-file path is unknown and the pair cannot be deep-checked.
    mismatches, skipped = verify_media_content(
        target_run=FakeTargetRun({}, [], files={}),
        files_root=files_root,
        expected_summary={"t": _incremental_placeholder(1, nrows=2)},
        actual_summary={"t": _target_incremental_placeholder(1, nrows=2)},
        expected_history=[],
        actual_history=[],
    )

    assert mismatches == []
    assert skipped == [
        "summary['t']: target increment 0 not found in target history"
    ]


def test_verify_media_content_skips_incremental_without_bundled_increments(
    tmp_path,
) -> None:
    materialized = {
        "_type": "table-file",
        "path": "media/table/t_full.table.json",
        "ncols": 1,
        "nrows": 2,
    }
    target_run = FakeTargetRun({}, [], files={})

    mismatches, skipped = verify_media_content(
        target_run=target_run,
        files_root=tmp_path / "files",
        expected_summary={"t": _incremental_placeholder(1, nrows=2)},
        actual_summary={"t": materialized},
        expected_history=[],
        actual_history=[],
    )

    assert mismatches == []
    assert skipped == [
        "summary['t']: no bundled increment bytes (bundle exported with --media none?)"
    ]


def test_run_parity_verifier_reports_unsupported_media(tmp_path) -> None:
    placeholder = {"_type": "partitioned-table", "parts_path": "parts"}
    bundle = _write_media_run_bundle(
        tmp_path,
        history=[{"_step": 0, "pt": placeholder}],
        summary={"pt": placeholder},
    )
    # Importing replays these placeholders verbatim, so the target mirrors them.
    target_run = FakeTargetRun(
        summary_metrics={"pt": placeholder},
        history=[{"_step": 0, "pt": placeholder}],
    )

    report = RunParityVerifier(api=FakeTargetApi(target_run)).verify(bundle_root=bundle)

    assert report["summary"]["ok"] is True
    assert report["summary"]["unsupported_media_placeholders"] == 2
    run_result = report["runs"][0]
    assert run_result["unsupported_media_count"] == 2
    assert run_result["unsupported_media"] == [
        "summary['pt']: partitioned-table",
        "history[0]['pt']: partitioned-table",
    ]


def _write_incremental_run_bundle(monkeypatch, tmp_path):
    """Fake wandb + a one-run bundle whose history logs a 2-increment table."""
    logged_rows: list[dict[str, Any]] = []

    class FakeSettings:
        def __init__(self, **kwargs) -> None:
            pass

    class FakeRun:
        def __init__(self) -> None:
            self.summary = {}

        def log(self, row, step=None) -> None:
            # Snapshot the row so later mutations of a live incremental table
            # do not retroactively change what was "logged" at this step; keep
            # the object reference so identity can still be asserted.
            logged_rows.append(dict(row))

        def finish(self, exit_code=None) -> None:
            pass

    fake_run_holder: list[FakeRun] = []

    def fake_init(**kwargs):
        run = FakeRun()
        fake_run_holder.append(run)
        return run

    _install_fake_wandb(monkeypatch, init=fake_init, Settings=FakeSettings)

    run_dir = tmp_path / "runs/r1"
    _write_json(
        run_dir / "metadata.json",
        {
            "id": "r1",
            "name": "train",
            "state": "finished",
            "config": {},
            "summary": {"t": _incremental_placeholder(1, nrows=2), "acc": 0.9},
        },
    )
    _append_jsonl(
        run_dir / "history.jsonl",
        {"_step": 0, "t": _incremental_placeholder(0, nrows=1)},
    )
    _append_jsonl(
        run_dir / "history.jsonl",
        {"_step": 1, "t": _incremental_placeholder(1, nrows=2)},
    )
    _write_increment_files(
        run_dir / "files",
        {"columns": ["a"], "data": [[1]]},
        {"columns": ["a"], "data": [[2]]},
    )
    return logged_rows, fake_run_holder


def test_import_run_replays_incremental_tables_natively(monkeypatch, tmp_path) -> None:
    logged_rows, fake_run_holder = _write_incremental_run_bundle(monkeypatch, tmp_path)

    _import_run(
        tmp_path, {"id": "r1", "bundle_path": "runs/r1"}, ProjectRef.parse("target/project")
    )

    # The default mode-matches the source: one live INCREMENTAL table is
    # appended to and re-logged at each step, exactly like the source run.
    assert isinstance(logged_rows[0]["t"], FakeTable)
    assert logged_rows[0]["t"] is logged_rows[1]["t"]
    assert logged_rows[1]["t"].kwargs == {
        "columns": ["a"],
        "log_mode": "INCREMENTAL",
        "data": [[1], [2]],
    }
    summary = fake_run_holder[0].summary
    assert summary["acc"] == 0.9
    assert "t" not in summary


def test_import_run_materializes_incremental_tables_on_request(
    monkeypatch, tmp_path
) -> None:
    logged_rows, fake_run_holder = _write_incremental_run_bundle(monkeypatch, tmp_path)

    _import_run(
        tmp_path,
        {"id": "r1", "bundle_path": "runs/r1"},
        ProjectRef.parse("target/project"),
        incremental_tables="materialize",
    )

    # Each step re-logs the accumulated rows as a fresh immutable table; the
    # last step holds the full content.
    assert isinstance(logged_rows[0]["t"], FakeTable)
    assert logged_rows[0]["t"] is not logged_rows[1]["t"]
    assert logged_rows[0]["t"].kwargs == {"columns": ["a"], "data": [[1]]}
    assert logged_rows[1]["t"].kwargs == {"columns": ["a"], "data": [[1], [2]]}
    summary = fake_run_holder[0].summary
    assert summary["acc"] == 0.9
    assert "t" not in summary


def _write_media_run_bundle(
    bundle_root: Path,
    *,
    history: list[dict[str, Any]],
    summary: dict[str, Any],
) -> Path:
    _write_json(bundle_root / "clone_spec.json", _spec().model_dump(mode="json"))
    _append_jsonl(
        bundle_root / "runs" / "index.jsonl",
        {"id": "r1", "name": "train", "state": "finished", "bundle_path": "runs/r1"},
    )
    _write_json(
        bundle_root / "runs" / "r1" / "metadata.json",
        {
            "id": "r1",
            "name": "train",
            "display_name": "train",
            "state": "finished",
            "created_at": None,
            "tags": [],
            "notes": None,
            "group": None,
            "job_type": None,
            "url": None,
            "config": {},
            "summary": summary,
        },
    )
    for row in history:
        _append_jsonl(bundle_root / "runs" / "r1" / "history.jsonl", row)
    return bundle_root


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")


def _append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, sort_keys=True))
        handle.write("\n")



# --- verify float tolerance -------------------------------------------------
# round_floats is absolute (6 decimal places). Known gap, tracked open in
# docs/bug-catalog.md (absolute-6-decimal-rounding): values below 5e-7 collapse.
# The fix is a structured relative-tolerance comparison, not a different
# rounding: significant-digit buckets broke event timestamps (~1.7e9 -> 1e4 s
# buckets) and still split float32 noise at bucket boundaries.


@pytest.mark.xfail(strict=True, reason="absolute-6-decimal-rounding (open): small values collapse to 0.0")
def test_float_tolerance_never_hides_drift_in_small_values() -> None:
    from wandb_migrate.media import round_floats

    assert round_floats(1e-7) != round_floats(4e-7)


def test_float_tolerance_keeps_event_timestamps_distinct() -> None:
    # Regression guard for the reverted significant-digit attempt.
    from wandb_migrate.media import round_floats

    assert round_floats(1729012345.678) != round_floats(1729012360.678)


def test_float_tolerance_keeps_special_values() -> None:
    import math

    from wandb_migrate.media import round_floats

    assert round_floats(0.0) == 0.0 and round_floats(-0.0) == 0.0
    assert math.isinf(round_floats(float("inf"))) and math.isnan(round_floats(float("nan")))
    assert round_floats(7) == 7 and round_floats([1.0, "x"]) == [1.0, "x"]


def test_rebuild_table_raises_artifact_row_cap_for_over_cap_data(
    monkeypatch, tmp_path
) -> None:
    """A staged >cap table relogs with a raised cap, keeping every row."""
    import wandb

    monkeypatch.setattr(wandb.Table, "MAX_ARTIFACT_ROWS", 50)
    files_root = tmp_path / "files"
    (files_root / _TABLE_PATH).parent.mkdir(parents=True, exist_ok=True)
    (files_root / _TABLE_PATH).write_text(
        json.dumps({"columns": ["a", "b"], "data": [[i, i] for i in range(60)]})
    )

    converted, unresolved = rebuild_media_values(
        {"bigtable": {"_type": "table-file", "path": _TABLE_PATH}}, files_root
    )

    assert unresolved == []
    table = converted["bigtable"]
    assert wandb.Table.MAX_ARTIFACT_ROWS >= 60
    assert len(table._to_table_json(wandb.Table.MAX_ARTIFACT_ROWS)["data"]) == 60


def test_rebuild_table_under_cap_leaves_artifact_row_limit(
    monkeypatch, tmp_path
) -> None:
    """An under-cap table never raises (or lowers) the artifact row limit."""
    import wandb

    monkeypatch.setattr(wandb.Table, "MAX_ARTIFACT_ROWS", 50)
    files_root = tmp_path / "files"
    (files_root / _TABLE_PATH).parent.mkdir(parents=True, exist_ok=True)
    (files_root / _TABLE_PATH).write_text(
        json.dumps({"columns": ["a", "b"], "data": [[i, i] for i in range(10)]})
    )

    converted, _ = rebuild_media_values(
        {"bigtable": {"_type": "table-file", "path": _TABLE_PATH}}, files_root
    )

    assert isinstance(converted["bigtable"], wandb.Table)
    assert wandb.Table.MAX_ARTIFACT_ROWS == 50


def test_rebuild_incremental_table_raises_artifact_row_cap(
    monkeypatch, tmp_path
) -> None:
    """The materialization fallback also raises the cap for accumulated rows."""
    import wandb

    monkeypatch.setattr(wandb.Table, "MAX_ARTIFACT_ROWS", 50)
    files_root = tmp_path / "files"
    for i in range(3):
        path = files_root / f"media/table/t_{i}_h{i}.table.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {"columns": ["a"], "data": [[j] for j in range(20 * i, 20 * i + 20)]}
            )
        )
    placeholder = {
        "_type": "incremental-table-file",
        "path": "media/table/t_2_h2.table.json",
        "ncols": 1,
        "nrows": 60,
        "log_mode": "INCREMENTAL",
        "increment_num": 2,
        "previous_increments_paths": [
            "media/table/t_0_h0.table.json",
            "media/table/t_1_h1.table.json",
        ],
    }

    converted, unresolved = rebuild_media_values({"t": placeholder}, files_root)

    assert unresolved == []
    assert isinstance(converted["t"], wandb.Table)
    assert wandb.Table.MAX_ARTIFACT_ROWS >= 60
    assert (
        len(converted["t"]._to_table_json(wandb.Table.MAX_ARTIFACT_ROWS)["data"]) == 60
    )


def test_table_artifact_staging_records_source_rows(monkeypatch, tmp_path) -> None:
    """The table entry records the row count the source artifact stored."""
    files_root, refs, _, v0 = _v0(monkeypatch, tmp_path, "cap")
    entries = _stage(files_root, [v0], refs)
    assert [e["path"] for e in entries] == [_TABLE_PATH]
    assert entries[0]["rows"] == 16_000
    assert entries[0]["source"] == "run_table_artifact"


def test_longer_run_file_copy_is_not_overwritten_by_shorter_artifact(
    monkeypatch, tmp_path
) -> None:
    """A complete run-file copy longer than the resolved artifact is kept."""
    import wandb

    monkeypatch.setattr(wandb.Table, "MAX_ROWS", 50)
    monkeypatch.setattr(
        "wandb_migrate.media.SOURCE_TABLE_ARTIFACT_ROW_LIMIT", 50
    )
    files_root = tmp_path / "files"
    _write_run_table(files_root, 250)
    v0 = _plain_table_artifact("run-r1-bigtable:v0", 200)
    ref = "wandb-client-artifact://cid-v0/t.table.json"
    _stub_refs(
        monkeypatch, {ref: "e/p/run-r1-bigtable:v0"}, {"e/p/run-r1-bigtable:v0": v0()}
    )
    entries = _stage(files_root, [v0], {_TABLE_PATH: ref})
    # The 250-row copy survives; the recorded count is the kept maximum.
    assert _rows(files_root) == 250
    table_entry = next(e for e in entries if e["path"] == _TABLE_PATH)
    assert table_entry["rows"] == 250


def test_shorter_run_file_copy_is_replaced_by_artifact(
    monkeypatch, tmp_path
) -> None:
    """When the artifact holds more rows it still overlays the run copy."""
    import wandb

    monkeypatch.setattr(wandb.Table, "MAX_ROWS", 50)
    monkeypatch.setattr(
        "wandb_migrate.media.SOURCE_TABLE_ARTIFACT_ROW_LIMIT", 50
    )
    files_root = tmp_path / "files"
    _write_run_table(files_root, 200)
    v0 = _plain_table_artifact("run-r1-bigtable:v0", 250)
    ref = "wandb-client-artifact://cid-v0/t.table.json"
    _stub_refs(
        monkeypatch, {ref: "e/p/run-r1-bigtable:v0"}, {"e/p/run-r1-bigtable:v0": v0()}
    )
    entries = _stage(files_root, [v0], {_TABLE_PATH: ref})
    assert _rows(files_root) == 250
    table_entry = next(e for e in entries if e["path"] == _TABLE_PATH)
    assert table_entry["rows"] == 250


def test_positional_fallback_records_no_rows(monkeypatch, tmp_path) -> None:
    """An unresolved ref stages positionally but records no ``rows``, so a
    wrong-version match stays a verify mismatch."""
    files_root = tmp_path / "files"
    paths = [f"media/table/results_{i}_h.table.json" for i in (0, 1, 2)]
    for p in paths:
        _write_run_table(files_root, 10_000, path=p)
    v0 = _media_table_artifact("run-r1-results:v0", 60)
    v1 = _media_table_artifact("run-r1-results:v1", 90)
    refs = {p: f"wandb-client-artifact://c{i}/t.json" for i, p in enumerate(paths)}
    # Middle path's ref does not resolve: it falls back to positional staging.
    _stub_refs(
        monkeypatch,
        {
            refs[paths[0]]: "e/p/run-r1-results:v0",
            refs[paths[2]]: "e/p/run-r1-results:v1",
        },
        {"e/p/run-r1-results:v0": v0(), "e/p/run-r1-results:v1": v1()},
    )
    entries = _stage(
        files_root, [v0, v1], refs, placeholders={"results": paths}
    )
    by_path = {}
    for e in entries:
        by_path.setdefault(e["path"], e)
    assert by_path[paths[0]]["rows"] == 60
    assert by_path[paths[2]]["rows"] == 90
    assert "rows" not in by_path[paths[1]]


def test_unreadable_array_columns_get_no_row_waiver(monkeypatch, tmp_path) -> None:
    """An invalid NPZ sidecar records a staging error, never a row waiver."""
    files_root = tmp_path / "files"
    files_root.mkdir(parents=True)

    class FakeArtifact:
        type = "run_table"
        name = "run-r1-bigtable:v0"
        manifest = SimpleNamespace(
            entries={
                "t.table.json": object(),
                "media/serialized_data/arr_x.npz": object(),
            }
        )

        def download(self, root):
            root = Path(root)
            (root / "media/serialized_data").mkdir(parents=True, exist_ok=True)
            (root / "media/serialized_data/arr_x.npz").write_bytes(b"npz")
            (root / "t.table.json").write_text(
                json.dumps(
                    {
                        "columns": ["a", "arr"],
                        "data": [[i, None] for i in range(250)],
                        "column_types": {
                            "wb_type": "typedDict",
                            "params": {
                                "type_map": {
                                    "a": {"wb_type": "number", "params": {}},
                                    "arr": {
                                        "wb_type": "union",
                                        "params": {
                                            "allowed_types": [
                                                {
                                                    "wb_type": "ndarray",
                                                    "params": {
                                                        "shape": [3, 3],
                                                        "serialization_path": {"path": "media/serialized_data/arr_x.npz", "key": "arr"},
                                                    },
                                                },
                                                {"wb_type": "none", "params": {}},
                                            ]
                                        },
                                    },
                                }
                            },
                        },
                    }
                )
            )
            return str(root)

    ref = "wandb-client-artifact://cid-v0/t.table.json"
    _stub_refs(
        monkeypatch,
        {ref: "e/p/run-r1-bigtable:v0"},
        {"e/p/run-r1-bigtable:v0": FakeArtifact()},
    )
    entries = _stage(files_root, [FakeArtifact], {_TABLE_PATH: ref})
    table_entry = next(e for e in entries if e["path"] == _TABLE_PATH)
    assert table_entry["status"] == "error"
    assert "rows" not in table_entry


def _media_cell_table_artifact(name: str, rows: int, marker: int = 0) -> type:
    """A media-table artifact whose image cells are media references."""

    class FakeArtifact:
        type = "run_table"
        manifest = SimpleNamespace(
            entries={
                "t.table.json": object(),
                "media/images/cell.png": object(),
            }
        )

        def download(self, root):
            root = Path(root)
            (root / "media/images").mkdir(parents=True, exist_ok=True)
            (root / "media/images/cell.png").write_bytes(b"png")
            (root / "t.table.json").write_text(
                json.dumps(
                    {
                        "columns": ["a", "img"],
                        "data": [
                            [i + marker, {"_type": "image-file",
                                          "path": "media/images/cell.png"}]
                            for i in range(rows)
                        ],
                    }
                )
            )
            return str(root)

    FakeArtifact.name = name
    return FakeArtifact


def _write_media_run_table(files_root, rows: int, path: str = _TABLE_PATH) -> None:
    """The run-file copy of a media table: image cells are name strings."""
    f = files_root / path
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(
        json.dumps(
            {"columns": ["a", "img"], "data": [[i, "Image"] for i in range(rows)]}
        )
    )


def _first_cell(files_root, path: str = _TABLE_PATH):
    return json.loads((files_root / path).read_text())["data"][0][1]


def test_media_table_tie_stages_artifact_cells(monkeypatch, tmp_path) -> None:
    """Exact-match media table at a capped tie: the artifact's richer cells win."""
    monkeypatch.setattr(
        "wandb_migrate.media.SOURCE_TABLE_ARTIFACT_ROW_LIMIT", 50
    )
    files_root = tmp_path / "files"
    _write_media_run_table(files_root, 250)
    v0 = _media_cell_table_artifact("run-r1-bigtable:v0", 250)
    ref = "wandb-client-artifact://cid-v0/t.table.json"
    _stub_refs(
        monkeypatch, {ref: "e/p/run-r1-bigtable:v0"}, {"e/p/run-r1-bigtable:v0": v0()}
    )
    _stage(files_root, [v0], {_TABLE_PATH: ref})
    assert _first_cell(files_root) == {
        "_type": "image-file",
        "path": "media/images/cell.png",
    }


def test_media_table_longer_run_file_stages_artifact_without_rows(
    monkeypatch, tmp_path
) -> None:
    """A media table whose run file is strictly longer still stages the
    artifact for its cells — and records no ``rows``, since neither copy
    alone holds everything."""
    monkeypatch.setattr(
        "wandb_migrate.media.SOURCE_TABLE_ARTIFACT_ROW_LIMIT", 50
    )
    files_root = tmp_path / "files"
    _write_media_run_table(files_root, 250)
    v0 = _media_cell_table_artifact("run-r1-bigtable:v0", 200)
    ref = "wandb-client-artifact://cid-v0/t.table.json"
    _stub_refs(
        monkeypatch, {ref: "e/p/run-r1-bigtable:v0"}, {"e/p/run-r1-bigtable:v0": v0()}
    )
    entries = _stage(files_root, [v0], {_TABLE_PATH: ref})
    assert _first_cell(files_root) == {
        "_type": "image-file",
        "path": "media/images/cell.png",
    }
    table_entry = next(e for e in entries if e["path"] == _TABLE_PATH)
    assert "rows" not in table_entry


def test_positional_fallback_later_candidate_always_wins(
    monkeypatch, tmp_path
) -> None:
    """Two equal-sized positional candidates for one path: the LATER
    candidate's content is staged unconditionally."""
    monkeypatch.setattr(
        "wandb_migrate.media.SOURCE_TABLE_ARTIFACT_ROW_LIMIT", 50
    )
    files_root = tmp_path / "files"
    _write_media_run_table(files_root, 10_000)
    v0 = _media_cell_table_artifact("run-r1-bigtable:v0", 200, marker=0)
    v1 = _media_cell_table_artifact("run-r1-bigtable:v1", 200, marker=10_000)
    _stub_refs(monkeypatch, {}, {})  # no ref resolves: positional fallback
    run = SimpleNamespace(
        id="r1", logged_artifacts=lambda: [v0(), v1()]
    )
    from wandb_migrate.media import stage_table_artifact_media

    entries = stage_table_artifact_media(
        run,
        {"bigtable": _TABLE_PATH},
        files_root,
        table_artifact_refs={_TABLE_PATH: "wandb-client-artifact://cid/t.json"},
    )
    cell = _first_cell(files_root)
    assert cell == {"_type": "image-file", "path": "media/images/cell.png"}
    data = json.loads((files_root / _TABLE_PATH).read_text())["data"]
    assert data[0][0] == 10_000  # v1's marker, not v0's
    table_entry = next(e for e in entries if e["path"] == _TABLE_PATH)
    assert "rows" not in table_entry


def _ndarray_table_artifact(name: str, rows: int) -> type:
    """A run_table artifact with only serialized ndarray sidecars."""

    class FakeArtifact:
        type = "run_table"
        manifest = SimpleNamespace(
            entries={
                "t.table.json": object(),
                "media/serialized_data/arr_x.npz": object(),
            }
        )

        def download(self, root):
            root = Path(root)
            (root / "media/serialized_data").mkdir(parents=True, exist_ok=True)
            import numpy as np
            np.savez(root / "media/serialized_data/arr_x.npz",
                     arr=np.tile([[1, 2], [3, 4]], (rows, 1, 1)))
            (root / "t.table.json").write_text(
                json.dumps(
                    {
                        "columns": ["a", "arr"],
                        "data": [[i, None] for i in range(rows)],
                        "column_types": {
                            "wb_type": "typedDict",
                            "params": {
                                "type_map": {
                                    "a": {"wb_type": "number", "params": {}},
                                    "arr": {
                                        "wb_type": "union",
                                        "params": {
                                            "allowed_types": [
                                                {
                                                    "wb_type": "ndarray",
                                                    "params": {
                                                        "shape": [2, 2],
                                                        "serialization_path": {"path": "media/serialized_data/arr_x.npz", "key": "arr"},
                                                    },
                                                },
                                                {"wb_type": "none", "params": {}},
                                            ]
                                        },
                                    },
                                }
                            },
                        },
                    }
                )
            )
            return str(root)

    FakeArtifact.name = name
    return FakeArtifact


def _write_ndarray_run_table(files_root, rows: int, path: str = _TABLE_PATH) -> None:
    """The run-file copy: ndarray cells are nested lists, never nulls."""
    f = files_root / path
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(
        json.dumps(
            {"columns": ["a", "arr"], "data": [[i, [[1, 2], [3, 4]]] for i in range(rows)]}
        )
    )


def test_ndarray_table_positional_fallback_stages_artifact(
    monkeypatch, tmp_path
) -> None:
    """An ndarray table whose ref doesn't resolve stages through the
    positional fallback like any other artifact with media/ entries — its
    serialized_data sidecars keep it eligible."""
    files_root = tmp_path / "files"
    _write_ndarray_run_table(files_root, 10_000)
    v0 = _ndarray_table_artifact("run-r1-bigtable:v0", 300)
    _stub_refs(monkeypatch, {}, {})  # no ref resolves: positional fallback
    entries = _stage(
        files_root,
        [v0],
        {_TABLE_PATH: "wandb-client-artifact://cid/t.table.json"},
    )
    assert _rows(files_root) == 300
    table_entry = next(e for e in entries if e["path"] == _TABLE_PATH)
    assert "rows" not in table_entry


def test_ndarray_table_tie_records_restorable_rows(
    monkeypatch, tmp_path
) -> None:
    """An exact ref match on a capped ndarray table stages the artifact even
    at a row-count tie. Valid sidecars make the stored count usable."""
    monkeypatch.setattr(
        "wandb_migrate.media.SOURCE_TABLE_ARTIFACT_ROW_LIMIT", 50
    )
    files_root = tmp_path / "files"
    _write_ndarray_run_table(files_root, 10_000)
    v0 = _ndarray_table_artifact("run-r1-bigtable:v0", 10_000)
    ref = "wandb-client-artifact://cid-v0/t.table.json"
    _stub_refs(
        monkeypatch, {ref: "e/p/run-r1-bigtable:v0"}, {"e/p/run-r1-bigtable:v0": v0()}
    )
    entries = _stage(files_root, [v0], {_TABLE_PATH: ref})
    data = json.loads((files_root / _TABLE_PATH).read_text())["data"]
    assert data[0] == [0, None]
    table_entry = next(e for e in entries if e["path"] == _TABLE_PATH)
    assert table_entry["rows"] == 10_000


def test_table_artifact_staging_omits_rows_on_positional_entries(tmp_path) -> None:
    """Positional fallback entries record no ``rows`` — the count cannot be
    trusted when the artifact was not matched by its resolved reference."""
    from wandb_migrate.media import stage_table_artifact_media

    files_root = tmp_path / "files"

    class FakeManifest:
        entries = {"preds.table.json": object(), "media/images/cell.png": object()}

    class FakeArtifact:
        type = "run_table"
        name = "run-r1-preds:v0"
        manifest = FakeManifest()

        def download(self, root):
            root = Path(root)
            (root / "media/images").mkdir(parents=True, exist_ok=True)
            (root / "media/images/cell.png").write_bytes(b"png")
            (root / "preds.table.json").write_text(
                json.dumps({"columns": ["a"], "data": [[1], [2], [3]]})
            )
            return str(root)

    run = SimpleNamespace(id="r1", logged_artifacts=lambda: [FakeArtifact()])
    entries = stage_table_artifact_media(
        run, {"preds": "media/table/preds_0.table.json"}, files_root
    )

    table_entry = next(e for e in entries if e["path"].endswith("table.json"))
    media_entry = next(e for e in entries if e["path"] == "media/images/cell.png")
    assert "rows" not in table_entry
    assert "rows" not in media_entry
