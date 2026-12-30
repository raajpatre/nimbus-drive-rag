import os
from dataclasses import dataclass
from pathlib import Path

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build


SCOPES = ["https://www.googleapis.com/auth/drive.readonly"]
TOKEN_PATH = Path("token.json")
CLIENT_PATH = Path("credentials.json")
PDF = "application/pdf"
GOOGLE_DOC = "application/vnd.google-apps.document"
TEXT = "text/plain"
DOCX = "application/vnd.openxmlformats-officedocument.wordprocessingml.document"
FOLDER = "application/vnd.google-apps.folder"
SUPPORTED_MIME_TYPES = {PDF, GOOGLE_DOC, TEXT, DOCX}


@dataclass(frozen=True)
class DriveDocument:
    id: str
    name: str
    mime_type: str
    content: bytes


@dataclass(frozen=True)
class DriveFile:
    id: str
    name: str
    mime_type: str
    path: str
    content_version: str | None = None


@dataclass(frozen=True)
class FolderListing:
    id: str
    name: str
    folders_scanned: int
    files: list[DriveFile]


def authorize() -> None:
    if not CLIENT_PATH.is_file():
        raise SystemExit("Place the Google OAuth Desktop app JSON at credentials.json first.")

    flow = InstalledAppFlow.from_client_secrets_file(str(CLIENT_PATH), SCOPES)
    credentials = flow.run_local_server(port=0)
    fd = os.open(TOKEN_PATH, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as token:
        os.fchmod(token.fileno(), 0o600)
        token.write(credentials.to_json())
    print("Saved Google Drive authorization to token.json.")


def drive_service():
    if not TOKEN_PATH.is_file():
        raise FileNotFoundError("Run python -m nimbus_rag.drive to authorize Google Drive first.")

    credentials = Credentials.from_authorized_user_file(str(TOKEN_PATH), SCOPES)
    if not credentials.valid:
        credentials.refresh(Request())
    return build("drive", "v3", credentials=credentials)


def fetch_document(file_id: str) -> DriveDocument:
    files = drive_service().files()
    metadata = files.get(
        fileId=file_id, fields="id,name,mimeType,trashed", supportsAllDrives=True
    ).execute(num_retries=2)

    if metadata.get("trashed"):
        raise ValueError("The configured Google Drive file is in the trash.")

    item = DriveFile(metadata["id"], metadata["name"], metadata["mimeType"], metadata["name"])
    return download_document(files, item)


def download_document(files, item: DriveFile) -> DriveDocument:
    if item.mime_type == GOOGLE_DOC:
        request = files.export_media(fileId=item.id, mimeType=TEXT)
    elif item.mime_type in SUPPORTED_MIME_TYPES:
        request = files.get_media(fileId=item.id, supportsAllDrives=True)
    else:
        raise ValueError(f"Unsupported Google Drive MIME type: {item.mime_type}")

    return DriveDocument(item.id, item.name, item.mime_type, request.execute(num_retries=2))


def scan_folder(files, folder_id: str) -> FolderListing:
    root = files.get(
        fileId=folder_id, fields="id,name,mimeType,trashed,driveId", supportsAllDrives=True
    ).execute(num_retries=2)
    if root.get("trashed") or root["mimeType"] != FOLDER:
        raise ValueError("DRIVE_FOLDER_ID must point to a Google Drive folder outside the trash.")

    corpus = {"corpora": "drive", "driveId": root["driveId"]} if root.get("driveId") else {}
    pending = [(root["id"], "")]
    visited = set()
    documents = []
    while pending:
        parent_id, parent_path = pending.pop()
        if parent_id in visited:
            continue
        visited.add(parent_id)

        page_token = None
        while True:
            page = files.list(
                q=f"'{parent_id}' in parents and trashed = false",
                fields="nextPageToken,incompleteSearch,files(id,name,mimeType,md5Checksum,headRevisionId,version)",
                pageSize=100,
                pageToken=page_token,
                supportsAllDrives=True,
                includeItemsFromAllDrives=True,
                **corpus,
            ).execute(num_retries=2)
            if page.get("incompleteSearch"):
                raise RuntimeError("Google Drive returned an incomplete folder listing.")
            for child in page.get("files", []):
                path = f"{parent_path}/{child['name']}" if parent_path else child["name"]
                if child["mimeType"] == FOLDER:
                    pending.append((child["id"], path))
                else:
                    revision = next(
                        (f"{child['mimeType']}:{field}:{child[field]}"
                         for field in ("md5Checksum", "headRevisionId", "version") if child.get(field)),
                        None,
                    )
                    documents.append(
                        DriveFile(child["id"], child["name"], child["mimeType"], path, revision)
                    )
            page_token = page.get("nextPageToken")
            if not page_token:
                break

    return FolderListing(root["id"], root["name"], len(visited), sorted(documents, key=lambda item: item.path.casefold()))


if __name__ == "__main__":
    authorize()
