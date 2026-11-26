from __future__ import annotations

import io
from unittest.mock import MagicMock

import pytest
from botocore.exceptions import IncompleteReadError

from app.core.exceptions import StorageException, TransientStorageException
from app.core.storage.s3 import S3ObjectStorage


@pytest.fixture
def mock_client(monkeypatch: pytest.MonkeyPatch) -> MagicMock:
    client = MagicMock()
    monkeypatch.setattr(
        "app.core.storage.s3.boto3.client", MagicMock(return_value=client)
    )
    return client


@pytest.fixture
def storage(mock_client: MagicMock) -> S3ObjectStorage:
    return S3ObjectStorage(
        bucket_name="test-bucket",
        endpoint_url="http://localhost:9000",
        region_name="us-east-1",
        access_key_id="test-access-key",
        secret_access_key="test-secret-key",
    )


def _given_prefix_objects(mock_client: MagicMock, *keys: str) -> None:
    paginator = mock_client.get_paginator.return_value
    paginator.paginate.return_value = [{"Contents": [{"Key": key} for key in keys]}]


@pytest.mark.parametrize("error_code", ["SlowDown", "ServiceUnavailable"])
def test_delete_prefix_raises_transient_on_throttled_batch_errors(
    storage: S3ObjectStorage,
    mock_client: MagicMock,
    error_code: str,
) -> None:
    _given_prefix_objects(mock_client, "projects/p1/a.txt", "projects/p1/b.txt")
    mock_client.delete_objects.return_value = {
        "Errors": [
            {
                "Key": "projects/p1/a.txt",
                "Code": error_code,
                "Message": "Please reduce your request rate.",
            }
        ]
    }

    with pytest.raises(
        TransientStorageException,
        match="Temporary storage failure while deleting prefix",
    ):
        storage.delete_prefix("projects/p1/")

    mock_client.delete_objects.assert_called_once_with(
        Bucket="test-bucket",
        Delete={
            "Objects": [{"Key": "projects/p1/a.txt"}, {"Key": "projects/p1/b.txt"}],
            "Quiet": True,
        },
    )


def test_delete_prefix_raises_storage_exception_on_access_denied(
    storage: S3ObjectStorage,
    mock_client: MagicMock,
) -> None:
    _given_prefix_objects(mock_client, "projects/p1/a.txt")
    mock_client.delete_objects.return_value = {
        "Errors": [
            {
                "Key": "projects/p1/a.txt",
                "Code": "AccessDenied",
                "Message": "Access Denied",
            }
        ]
    }

    with pytest.raises(StorageException) as exc_info:
        storage.delete_prefix("projects/p1/")

    assert exc_info.value.message == "Failed to delete storage prefix"
    assert not isinstance(exc_info.value, TransientStorageException)


def test_delete_prefix_mixed_errors_prefer_transient_retry(
    storage: S3ObjectStorage,
    mock_client: MagicMock,
) -> None:
    _given_prefix_objects(mock_client, "projects/p1/a.txt", "projects/p1/b.txt")
    mock_client.delete_objects.return_value = {
        "Errors": [
            {"Key": "projects/p1/a.txt", "Code": "AccessDenied", "Message": "Denied"},
            {"Key": "projects/p1/b.txt", "Code": "InternalError", "Message": "Oops"},
        ]
    }

    with pytest.raises(TransientStorageException):
        storage.delete_prefix("projects/p1/")


@pytest.mark.parametrize("response", [{}, {"Errors": []}, {"Deleted": [{"Key": "k"}]}])
def test_delete_prefix_succeeds_when_batch_reports_no_errors(
    storage: S3ObjectStorage,
    mock_client: MagicMock,
    response: dict[str, object],
) -> None:
    _given_prefix_objects(mock_client, "projects/p1/a.txt")
    mock_client.delete_objects.return_value = response

    storage.delete_prefix("projects/p1/")

    mock_client.delete_objects.assert_called_once()


def test_download_to_file_preserves_stream_error_when_close_raises(
    storage: S3ObjectStorage,
    mock_client: MagicMock,
) -> None:
    body = MagicMock()
    streaming_error = IncompleteReadError(actual_bytes=4, expected_bytes=1024)
    body.read.side_effect = streaming_error
    body.close.side_effect = RuntimeError("socket already closed")
    mock_client.get_object.return_value = {"Body": body}
    destination = io.BytesIO()

    with pytest.raises(TransientStorageException) as exc_info:
        storage.download_to_file("projects/p1/a.txt", destination)

    assert exc_info.value.__cause__ is streaming_error
    body.close.assert_called_once()


def test_download_to_file_streams_content_and_closes_body(
    storage: S3ObjectStorage,
    mock_client: MagicMock,
) -> None:
    body = MagicMock()
    body.read.side_effect = [b"hello ", b"world", b""]
    mock_client.get_object.return_value = {"Body": body}
    destination = io.BytesIO()

    storage.download_to_file("projects/p1/a.txt", destination)

    assert destination.getvalue() == b"hello world"
    body.close.assert_called_once()


def test_download_to_file_swallows_close_error_on_success(
    storage: S3ObjectStorage,
    mock_client: MagicMock,
) -> None:
    body = MagicMock()
    body.read.side_effect = [b"payload", b""]
    body.close.side_effect = RuntimeError("close failed after success")
    mock_client.get_object.return_value = {"Body": body}
    destination = io.BytesIO()

    storage.download_to_file("projects/p1/a.txt", destination)

    assert destination.getvalue() == b"payload"
