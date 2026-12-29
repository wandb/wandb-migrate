"""Media files and table artifacts a direct-copy run's cells point at.

History and summary cells name media by run-relative path (``media/...``) and
tables by client ID (``wandb-client-artifact://<id>/...``). Direct copy keeps
the cells byte-for-byte, so the import must recreate both on the destination:
media files as run files under the same paths, and each table artifact under
its original client and sequence client IDs (Core's ``spec.references``).

Within one instance the original client IDs are always taken. The import then
picks new IDs, derived deterministically from the destination so a resumed
import computes the same spec, and rewrites only the strings that name them.
"""

from __future__ import annotations

import base64
import hashlib
import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from wandb_migrate.media import CLIENT_ARTIFACT_REF, client_id_from_ref, collect_media_paths
from wandb_migrate.native_history_client import NativeHistoryClient, md5_hex_from_manifest
from wandb_migrate.paths import UnsafePathError, safe_join

CLIENT_ARTIFACT = CLIENT_ARTIFACT_REF
ARTIFACTS_DIR = "native_artifacts"
REMAP_DIR = "native_history_remap"
MEDIA_FILES_DIR = "files"
_BASE36 = "0123456789abcdefghijklmnopqrstuvwxyz"


def verify_native_run_files(spec_path: Path, target_run: Any) -> list[str]:
    """Check the size and checksum native publication must expose for media.

    The spec holds hashes of the uploaded bytes, independent of the source
    server's potentially incomplete file metadata. SDK replay can rename
    media and is checked by the existing media verifier instead.
    """
    if not spec_path.exists():
        return ["native media metadata cannot be verified: native spec missing; re-export this run"]
    refs = (json.loads(spec_path.read_text()).get("references") or {}).get("files", [])
    if not refs:
        return []
    files = {file.name: file for file in target_run.files()}
    mismatches = []
    for ref in refs:
        file = files.get(ref["path"])
        if file is None:
            mismatches.append(f"native media file missing on target: {ref['path']}")
            continue
        size = getattr(file, "size", None)
        if size != ref["size"]:
            mismatches.append(
                f"native media size differs: {ref['path']} (expected {ref['size']}, got {size})"
            )
        expected_md5 = base64.b64encode(bytes.fromhex(ref["md5"])).decode("ascii")
        if getattr(file, "md5", None) != expected_md5:
            mismatches.append(f"native media MD5 missing or differs: {ref['path']}")
    return mismatches


class IneligibleReferences(ValueError):
    def __init__(self, message: str, reason: str):
        super().__init__(message)
        self.reason = reason


def _client_id(value: Any) -> str | None:
    return client_id_from_ref(value)


def _contains_client_ref(value: Any) -> bool:
    if isinstance(value, str):
        return value.startswith(CLIENT_ARTIFACT)
    if isinstance(value, dict):
        return any(_contains_client_ref(item) for item in value.values())
    if isinstance(value, list):
        return any(_contains_client_ref(item) for item in value)
    return False


def _walk(value: Any, key: str | None, table_ids: dict[str, str], placeholders: dict) -> None:
    if isinstance(value, dict):
        if value.get("_type") != "table-file" and _contains_client_ref(value):
            # Incremental, joined and partitioned table cells reference
            # artifacts we do not stage; copying them would keep source IDs.
            raise IneligibleReferences(
                f"cell {key!r} references a client artifact",
                "unsupported_artifact_reference_cell",
            )
        if value.get("_type") == "table-file":
            cid = _client_id(value.get("artifact_path"))
            sid = _client_id(value.get("_latest_artifact_path"))
            if cid is not None:
                if sid is None:
                    raise IneligibleReferences(
                        f"table {key!r} has no sequence client ID", "table_reference_incomplete"
                    )
                if table_ids.setdefault(cid, sid) != sid:
                    raise IneligibleReferences(
                        f"table client ID {cid} names two sequences", "table_reference_incomplete"
                    )
            path = value.get("path")
            if key is not None and isinstance(path, str):
                paths = placeholders.setdefault(key, [])
                if path not in paths:
                    paths.append(path)
        for item in value.values():
            _walk(item, None, table_ids, placeholders)
    elif isinstance(value, list):
        for item in value:
            _walk(item, None, table_ids, placeholders)


def collect_references(
    paths: list[Path], summary: dict
) -> tuple[set[str], dict[str, list[str]], dict[str, str]]:
    """Media paths, table placeholders and table client IDs in history and summary.

    Only struct and list columns can hold typed cells, so scalar columns are
    never decoded.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    media: set[str] = set()
    placeholders: dict[str, list[str]] = {}
    table_ids: dict[str, str] = {}
    for path in paths:
        parquet = pq.ParquetFile(path)
        nested = [
            f.name
            for f in parquet.schema_arrow
            if pa.types.is_struct(f.type) or pa.types.is_list(f.type)
        ]
        if not nested:
            continue
        for batch in parquet.iter_batches(batch_size=4096, columns=nested):
            for name, column in zip(batch.schema.names, batch.columns):
                for value in column.to_pylist():
                    if value is None:
                        continue
                    media |= collect_media_paths(value)
                    _walk(value, name, table_ids, placeholders)
    media |= collect_media_paths(summary)
    for key, value in summary.items():
        _walk(value, key, table_ids, placeholders)
    return media, placeholders, table_ids


def _digests(path: Path) -> dict:
    size, sha256, md5 = NativeHistoryClient.file_digests(path)
    return {"size": size, "sha256": sha256, "md5": md5}


def referenced_files(run_dir: Path, media_paths: set[str], manifest: dict) -> list[dict]:
    """One reference per media path, from the bytes the media export staged."""
    downloaded = {
        entry["path"]
        for entry in manifest.get("files", [])
        if entry.get("status") == "downloaded"
    }
    missing = sorted(media_paths - downloaded)
    if missing:
        raise IneligibleReferences(
            f"{len(missing)} referenced media file(s) were not downloaded (e.g. {missing[0]})",
            "referenced_file_missing",
        )
    root = run_dir / MEDIA_FILES_DIR
    return [
        {"path": path, **_digests(safe_join(root, path, kind="media path"))}
        for path in sorted(media_paths)
    ]


_MAPPING_QUERY = """
query NativeImportClientID($id: ID!) {
  clientIDMapping(clientID: $id) {
    entry {
      __typename
      ... on Artifact {
        versionIndex
        artifactType { name }
        artifactSequence { name project { name entityName } }
      }
    }
  }
}
"""


def _gql(client: Any, query: str, variables: dict) -> dict:
    """One GraphQL read through whichever transport the client exposes: SDK
    test doubles (and the pre-0.31 vendored client) take ``execute``; wandb
    0.31 exposes ``_service_api.execute_graphql``."""
    execute = getattr(client, "execute", None)
    if execute is not None:
        return execute(query, variable_values=variables) or {}
    service = getattr(client, "_service_api", client)
    return service.execute_graphql(query, variables=variables) or {}


def stage_referenced_artifacts(
    run: Any, table_ids: dict[str, str], run_dir: Path, *, workers: int = 1
) -> list[dict]:
    """Download each referenced table artifact and describe it for the spec.

    Files are staged under ``native_artifacts/<collection>/`` so a client ID
    remap at import time does not move them.
    """
    import wandb

    if not table_ids:
        return []
    api = wandb.Api(timeout=120)
    root = run_dir / ARTIFACTS_DIR
    shutil.rmtree(root, ignore_errors=True)

    def resolve(item: tuple[str, str]) -> tuple[str, str, dict]:
        cid, sid = item
        gql_client = getattr(run, "client", None) or getattr(run, "_service_api", None)
        data = _gql(gql_client, _MAPPING_QUERY, {"id": cid})
        entry = ((data.get("clientIDMapping") or {}).get("entry")) or {}
        if entry.get("__typename") != "Artifact":
            raise IneligibleReferences(
                f"table client ID {cid} does not resolve to an artifact on the source",
                "table_artifact_unresolved",
            )
        return cid, sid, entry

    resolved = [resolve(item) for item in sorted(table_ids.items())]
    collections = [entry["artifactSequence"]["name"] for _, _, entry in resolved]
    if len(collections) != len(set(collections)):
        raise IneligibleReferences(
            "two table placeholders resolve to versions of one artifact collection",
            "table_collection_repeated",
        )

    def stage(item: tuple[str, str, dict]) -> dict:
        cid, sid, entry = item
        sequence = entry["artifactSequence"]
        collection = sequence["name"]
        project = sequence["project"]
        artifact = api.artifact(
            f"{project['entityName']}/{project['name']}/{collection}:v{entry['versionIndex']}"
        )
        entries = artifact.manifest.entries
        if not entries or any(getattr(e, "ref", None) for e in entries.values()):
            raise IneligibleReferences(
                f"table artifact {collection} is empty or holds references",
                "table_artifact_unsupported",
            )
        dest = safe_join(root, collection, kind="artifact collection")
        artifact.download(root=str(dest))
        files, seen = [], set()
        for name, e in sorted(entries.items()):
            digests = _digests(safe_join(dest, name, kind="artifact file"))
            if digests["md5"] != md5_hex_from_manifest(str(e.digest)):
                raise IneligibleReferences(
                    f"{collection}/{name} does not match its manifest", "table_artifact_unsupported"
                )
            if digests["md5"] in seen:
                raise IneligibleReferences(
                    f"table artifact {collection} has two files with one MD5",
                    "table_artifact_unsupported",
                )
            seen.add(digests["md5"])
            files.append({"path": name, **digests})
        return {
            "client_id": cid,
            "sequence_client_id": sid,
            "type": entry["artifactType"]["name"],
            "collection": collection,
            "files": files,
        }

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(stage, resolved))


# -- import: destination client IDs -----------------------------------------------


def taken_client_ids(client: Any, ids: list[str]) -> set[str]:
    """Client IDs the destination already maps to an artifact or sequence."""
    taken = set()
    for cid in ids:
        data = _gql(client, "query($id: ID!){ clientIDMapping(clientID: $id){ clientID } }", {"id": cid})
        if data.get("clientIDMapping"):
            taken.add(cid)
    return taken


def _derived_id(destination_key: str) -> str:
    digest = hashlib.sha256(destination_key.encode()).digest() + hashlib.sha512(destination_key.encode()).digest()
    number = int.from_bytes(digest, "big")
    out = []
    while number and len(out) < 128:
        number, rem = divmod(number, 36)
        out.append(_BASE36[rem])
    return "".join(out)


def _replace(value: Any, mapping: dict[str, str]) -> Any:
    if isinstance(value, str):
        for old, new in mapping.items():
            value = value.replace(CLIENT_ARTIFACT + old, CLIENT_ARTIFACT + new)
        return value
    if isinstance(value, dict):
        return {k: _replace(v, mapping) for k, v in value.items()}
    if isinstance(value, list):
        return [_replace(v, mapping) for v in value]
    return value


def _rewrite_array(array: Any, mapping: dict[str, str], pa: Any, pc: Any) -> Any:
    dtype = array.type
    if pa.types.is_string(dtype):
        if array.null_count == len(array) or not pc.any(
            pc.match_substring(array, CLIENT_ARTIFACT)
        ).as_py():
            return array
        for old, new in mapping.items():
            array = pc.replace_substring(array, CLIENT_ARTIFACT + old, CLIENT_ARTIFACT + new)
        return array
    if pa.types.is_struct(dtype):
        children = [
            _rewrite_array(array.field(i), mapping, pa, pc) for i in range(dtype.num_fields)
        ]
        return pa.StructArray.from_arrays(
            children, fields=list(dtype), mask=pc.is_null(array) if array.null_count else None
        )
    if pa.types.is_list(dtype):
        values = _rewrite_array(array.values, mapping, pa, pc)
        offsets = array.offsets
        if array.null_count:
            return pa.ListArray.from_arrays(
                offsets, values, type=dtype, mask=pc.is_null(array)
            )
        return pa.ListArray.from_arrays(offsets, values, type=dtype)
    return array


def _rewrite_partition(src: Path, dst: Path, mapping: dict[str, str]) -> None:
    import pyarrow as pa
    import pyarrow.compute as pc
    import pyarrow.parquet as pq

    table = pq.read_table(src)
    columns = []
    for column in table.columns:
        chunks = [_rewrite_array(chunk, mapping, pa, pc) for chunk in column.chunks]
        columns.append(pa.chunked_array(chunks, type=column.type))
    rewritten = pa.Table.from_arrays(columns, schema=table.schema)
    pq.write_table(rewritten, dst, store_schema=False, compression="zstd")


def remap_for_destination(
    spec: dict, run_dir: Path, partition_dir: Path, destination_key: str, taken: set[str]
) -> tuple[dict, Path]:
    """Give every referenced table new client IDs and rewrite the cells naming them.

    ``destination_key`` identifies the destination, so the same import always derives the
    same IDs and the same bytes.
    """
    refs = spec.get("references") or {}
    mapping: dict[str, str] = {}
    # All or nothing, so a resumed import (which only remembers whether it
    # remapped) derives the same spec.
    if taken:
        for artifact in refs.get("artifacts", []):
            for old in (artifact["client_id"], artifact["sequence_client_id"]):
                mapping[old] = _derived_id(f"{destination_key}|{old}")
    if not mapping:
        return spec, partition_dir
    out = run_dir / REMAP_DIR / hashlib.sha256(destination_key.encode()).hexdigest()[:16]
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    spec = json.loads(json.dumps(spec))
    for partition in spec["snapshot"]["partitions"]:
        # The spec is bundle-supplied: a partition name that is anything but a
        # plain filename would read (and rewrite) files outside the bundle.
        name = partition["name"]
        if (
            not isinstance(name, str)
            or not name.endswith(".parquet")
            or Path(name).name != name
            or "\\" in name
        ):
            raise UnsafePathError(f"unsafe partition name: {name!r}")
        target = out / name
        _rewrite_partition(
            safe_join(partition_dir, name, kind="partition"), target, mapping
        )
        size, sha256, md5 = NativeHistoryClient.file_digests(target)
        partition.update(size=size, sha256=sha256, md5=md5)
    for name in ("keys_info.json",):
        if (partition_dir / name).exists():
            shutil.copyfile(partition_dir / name, out / name)
    spec["summary"] = _replace(spec.get("summary") or {}, mapping)
    spec["references"]["artifacts"] = [
        {
            **a,
            "client_id": mapping.get(a["client_id"], a["client_id"]),
            "sequence_client_id": mapping.get(a["sequence_client_id"], a["sequence_client_id"]),
        }
        for a in refs.get("artifacts", [])
    ]
    return spec, out


def reference_uploads(spec: dict, run_dir: Path) -> list[tuple[str, Path, dict]]:
    """(upload name, local path, declared digests) for every referenced object."""
    refs = spec.get("references") or {}
    uploads = [
        ("files/" + f["path"], safe_join(run_dir / MEDIA_FILES_DIR, f["path"], kind="media path"), f)
        for f in refs.get("files", [])
    ]
    for a in refs.get("artifacts", []):
        base = safe_join(run_dir / ARTIFACTS_DIR, a["collection"], kind="artifact collection")
        for f in a["files"]:
            uploads.append(
                (f"artifacts/{a['client_id']}/{f['path']}", safe_join(base, f["path"], kind="artifact file"), f)
            )
    return uploads
