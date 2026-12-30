"""Exercise the API with a Drive HTTP fixture and real local Ollama models."""

import asyncio
import json
from collections import defaultdict
from io import BytesIO
from mimetypes import guess_type
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import IsolatedAsyncioTestCase, TestCase
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit
from zipfile import ZipFile

import httplib2
import httpx
from docx import Document
from googleapiclient.discovery import build

from nimbus_rag import ingestion, models
from nimbus_rag.api import app, complete_duration
from nimbus_rag.drive import FOLDER, GOOGLE_DOC, PDF, TEXT, DriveDocument, DriveFile, FolderListing
from nimbus_rag.index import IndexedDocument, ParseFailure, load, replace_folder
from nimbus_rag.search import Chunk


SAMPLE_DATA = Path(__file__).resolve().parents[1] / "nimbus_sample_data.zip"


class SampleDrive(httplib2.Http):
    def __init__(self, pdf: bytes):
        super().__init__()
        self.pdf = pdf
        self.requests = []

    def request(self, uri, method="GET", **kwargs):
        url = urlsplit(uri)
        if method != "GET" or url.path != "/drive/v3/files/refund-test":
            raise AssertionError(f"Unexpected Drive request: {method} {uri}")

        download = parse_qs(url.query).get("alt") == ["media"]
        self.requests.append("download" if download else "metadata")
        metadata = {"id": "refund-test", "name": "Refund_Policy.pdf", "mimeType": PDF}
        body = self.pdf if download else json.dumps(metadata).encode("utf-8")
        return httplib2.Response({"status": "200"}), body


class SampleFolder(httplib2.Http):
    def __init__(self):
        super().__init__()
        self.children = defaultdict(list)
        self.content = {}
        self.downloads = []
        self.exports = []
        prefix = "nimbus_sample_data/drive_upload/"
        with ZipFile(SAMPLE_DATA) as archive:
            for entry in archive.infolist():
                if entry.is_dir() or not entry.filename.startswith(prefix):
                    continue
                path = Path(entry.filename.removeprefix(prefix))
                parent = "folder-test"
                for part in path.parts[:-1]:
                    child = {"id": f"{parent}-{part}", "name": part, "mimeType": FOLDER}
                    if child not in self.children[parent]:
                        self.children[parent].append(child)
                    parent = child["id"]
                file_id = f"file-{len(self.content)}"
                metadata = {
                    "id": file_id, "name": path.name, "mimeType": guess_type(path.name)[0],
                    "md5Checksum": f"original-{file_id}",
                }
                content = archive.read(entry)
                if path.name == "Compliance_Policy.docx":
                    # Simulate Drive exporting the converted native Google Doc.
                    metadata = {
                        "id": file_id, "name": path.stem, "mimeType": GOOGLE_DOC, "version": "1",
                    }
                    document = Document(BytesIO(content))
                    content = "\n".join(paragraph.text for paragraph in document.paragraphs).encode()
                self.children[parent].append(metadata)
                self.content[file_id] = content

    def apply_sync_changes(self):
        policies = self.children["folder-test-Policies"]
        refund = next(file for file in policies if file["name"] == "Refund_Policy.pdf")
        refund["md5Checksum"] = "updated-refund"
        with ZipFile(SAMPLE_DATA) as archive:
            self.content[refund["id"]] = archive.read("nimbus_sample_data/sync_changes/Refund_Policy.pdf")

        sop = next(
            file for file in self.children["folder-test-SOPs"] if file["name"] == "IT_Security_SOP.txt"
        )
        sop["name"] = "SOP-SEC-014.txt"
        hr = self.children["folder-test-HR"]
        hr[:] = [file for file in hr if file["name"] != "Leave_Policy.docx"]
        return refund["id"]

    def request(self, uri, method="GET", **kwargs):
        url = urlsplit(uri)
        query = parse_qs(url.query)
        if method != "GET":
            raise AssertionError(f"Unexpected Drive request: {method}")
        if url.path == "/drive/v3/files":
            parent = query["q"][0].split("'")[1]
            children = self.children[parent]
            start = int(query.get("pageToken", ["0"])[0])
            page = {"files": children[start:start + 2]}
            if start + 2 < len(children):
                page["nextPageToken"] = str(start + 2)
            result = json.dumps(page).encode()
        elif url.path == "/drive/v3/files/folder-test":
            result = json.dumps({
                "id": "folder-test", "name": "Nimbus_RAG_Test", "mimeType": FOLDER,
            }).encode()
        elif url.path.endswith("/export") and query.get("mimeType") == [TEXT]:
            file_id = url.path.split("/")[-2]
            self.exports.append(file_id)
            result = self.content[file_id]
        else:
            self.assert_download(url.path, query)
            file_id = url.path.rsplit("/", 1)[1]
            self.downloads.append(file_id)
            result = self.content[file_id]
        return httplib2.Response({"status": "200"}), result

    def assert_download(self, path, query):
        if not path.startswith("/drive/v3/files/file-") or query.get("alt") != ["media"]:
            raise AssertionError(f"Unexpected Drive download: {path}")


class DurationTest(TestCase):
    def test_only_adds_a_date_when_the_cited_occurrences_agree(self):
        agreement = Chunk("agreement.pdf", "Payment terms: 30 days from delivery date")
        other_clause = Chunk("agreement.pdf", "Returns: 30 days from purchase date")

        self.assertEqual(complete_duration("30 days", [agreement]), "30 days from the delivery date")
        self.assertEqual(complete_duration("30 days", [agreement, other_clause]), "30 days")
        self.assertEqual(complete_duration("60 days", [agreement]), "60 days")


class PolicyFlowTest(IsolatedAsyncioTestCase):
    async def test_sync_overlaps_stages_and_commits_one_snapshot(self):
        first = DriveFile("first", "first.txt", TEXT, "first.txt", "first-v1")
        second = DriveFile("second", "second.txt", TEXT, "second.txt", "second-v1")
        listing = FolderListing("folder", "Test folder", 1, [first, second])
        first_embedding = asyncio.Event()
        second_download = asyncio.Event()
        fail_batch = True
        original = DriveDocument("old", "old.txt", TEXT, b"Old passage")
        record = IndexedDocument(original, [("Old passage", [1.0, 0.0])], "old-v1")

        with TemporaryDirectory() as directory:
            db_path = Path(directory) / "test.sqlite3"
            replace_folder(db_path, "folder", [record], {"old": "old.txt"}, {}, models.EMBEDDING_MODEL)

            async def download(item):
                if item == second:
                    await first_embedding.wait()
                    corpus = load(db_path, "folder", folder=True)
                    self.assertEqual([chunk.path for chunk in corpus.chunks], ["old.txt"])
                    second_download.set()
                return DriveDocument(item.id, item.name, TEXT, item.id.encode())

            async def embed(_client, texts):
                if texts == ["first"]:
                    first_embedding.set()
                    await second_download.wait()
                if texts == ["second"] and fail_batch:
                    raise httpx.ReadTimeout("Simulated embedding failure")
                return [[1.0, 0.0]]

            with patch("nimbus_rag.models.embed_documents", side_effect=embed):
                with self.assertRaises(httpx.ReadTimeout):
                    await asyncio.wait_for(
                        ingestion.sync_listing("folder", listing, download, db_path), timeout=5
                    )
                corpus = load(db_path, "folder", folder=True)
                self.assertEqual([chunk.path for chunk in corpus.chunks], ["old.txt"])

                fail_batch = False
                result = await asyncio.wait_for(
                    ingestion.sync_listing("folder", listing, download, db_path), timeout=5
                )

            self.assertEqual(result.documents_reembedded, 2)
            self.assertEqual(result.documents_removed, 1)
            corpus = load(db_path, "folder", folder=True)
            self.assertEqual([chunk.path for chunk in corpus.chunks], ["first.txt", "second.txt"])

    async def test_sync_ask_and_replace(self):
        with ZipFile(SAMPLE_DATA) as archive:
            original = archive.read("nimbus_sample_data/drive_upload/Policies/Refund_Policy.pdf")
            updated = archive.read("nimbus_sample_data/sync_changes/Refund_Policy.pdf")

        fake_drive = SampleDrive(original)
        service = build("drive", "v3", http=fake_drive)
        question = {"query": "How many days after delivery can a customer request a refund?"}

        with (
            TemporaryDirectory() as directory,
            patch.dict(
                "os.environ",
                {
                    "DRIVE_FOLDER_ID": "",
                    "DRIVE_FILE_ID": "refund-test",
                    "NIMBUS_DB_PATH": f"{directory}/test.sqlite3",
                },
            ),
            patch("nimbus_rag.drive.drive_service", return_value=service),
        ):
            async with app.router.lifespan_context(app), httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            ) as client:
                await self.exercise_endpoints(client, fake_drive, updated, question)

        self.assertEqual(fake_drive.requests, ["metadata", "download", "metadata", "download"])

    async def exercise_endpoints(self, client, fake_drive, updated, question):
        response = await client.post("/ask", json=question)
        self.assertEqual(response.status_code, 409)

        response = await client.post("/sync-drive")
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json(), {
            "doc_id": "refund-test",
            "file_name": "Refund_Policy.pdf",
            "source": "gdrive",
            "chunks_indexed": 1,
        })
        print("Initial sync:", response.json(), flush=True)

        response = await client.post("/ask", json=question)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertIn("14 days", response.json()["answer"])
        self.assertEqual(response.json()["sources"], ["Refund_Policy.pdf"])
        print("Initial answer:", response.json(), flush=True)

        response = await client.post("/ask", json={"query": "What is the CEO's salary?"})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()["sources"], [])
        print("Unsupported question:", response.json(), flush=True)

        fake_drive.pdf = updated
        response = await client.post("/sync-drive")
        self.assertEqual(response.status_code, 200, response.text)
        response = await client.post("/ask", json=question)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertIn("10 days", response.json()["answer"])
        self.assertEqual(response.json()["sources"], ["Refund_Policy.pdf"])
        print("Updated answer:", response.json(), flush=True)

    async def test_folder_sync_and_citations(self):
        fake_drive = SampleFolder()
        service = build("drive", "v3", http=fake_drive)
        scan = next(
            file for file in fake_drive.children["folder-test-Edge_Cases"]
            if file["name"] == "Vendor_Agreement_Scanned.pdf"
        )
        with (
            TemporaryDirectory() as directory,
            patch.dict(
                "os.environ",
                {"DRIVE_FOLDER_ID": "folder-test", "NIMBUS_DB_PATH": f"{directory}/test.sqlite3"},
            ),
            patch("nimbus_rag.drive.drive_service", return_value=service),
        ):
            # The pre-OCR release cached this scan as a parse failure.
            legacy_failure = ParseFailure(
                f"{PDF}:md5Checksum:{scan['md5Checksum']}",
                "The document has no extractable text.",
            )
            replace_folder(
                Path(directory) / "test.sqlite3",
                "folder-test",
                [],
                {},
                {scan["id"]: legacy_failure},
                "nomic-embed-text",
            )
            async with app.router.lifespan_context(app), httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://test"
            ) as client:
                response = await client.post("/sync-drive")
                self.assertEqual(response.status_code, 200, response.text)
                summary = response.json()
                self.assertEqual(summary["folders_scanned"], 7)
                self.assertEqual(summary["files_found"], 16)
                self.assertEqual(summary["documents_indexed"], 12)
                self.assertEqual(summary["documents_reembedded"], 12)
                self.assertEqual(len(summary["skipped"]), 4)
                self.assertIn(scan["id"], fake_drive.downloads)
                self.assertEqual(len(fake_drive.exports), 1)
                corpus = load(Path(directory) / "test.sqlite3", "folder-test", folder=True)
                self.assertIsNotNone(corpus)
                self.assertTrue(any(
                    chunk.path == "Edge_Cases/Vendor_Agreement_Scanned.pdf"
                    and "45 days from invoice date" in chunk.text
                    for chunk in corpus.chunks
                ))
                print("Folder sync:", summary, flush=True)

                cases = [
                    (
                        "How many days after delivery can a customer request a refund?",
                        r"\b14\b",
                        "Policies/Refund_Policy.pdf",
                    ),
                    (
                        "How many earned leaves does an intern get?",
                        r"\b6\b",
                        "HR/Leave_Policy.docx",
                    ),
                    (
                        "What is the deadline for reporting a lost laptop to the IT helpdesk?",
                        r"\b2 hours\b",
                        "SOPs/IT_Security_SOP.txt",
                    ),
                    (
                        "What is the hotel limit for grade G7 in a Tier 2 city?",
                        r"\b6,?400\b",
                        "Policies/Travel_Expense_Policy.pdf",
                    ),
                    (
                        "What are the payment terms with Kaveri Logistics?",
                        r"\A45 days from the invoice date\Z",
                        "Edge_Cases/Vendor_Agreement_Scanned.pdf",
                    ),
                    (
                        "How long are customer invoices retained under the compliance policy?",
                        r"\b8 years\b",
                        "Policies/Compliance_Policy",
                    ),
                ]
                for question, value, source in cases:
                    with self.subTest(question=question):
                        response = await client.post("/ask", json={"query": question})
                        self.assertEqual(response.status_code, 200, response.text)
                        result = response.json()
                        print(question, result, flush=True)
                        self.assertRegex(result["answer"], value)
                        self.assertEqual(result["sources"], [source])

                response = await client.post("/ask", json={
                    "query": cases[0][0],
                    "filters": {"folder_path": "Archive/", "file_name": "refund_policy_2024.pdf"},
                })
                self.assertEqual(response.status_code, 200, response.text)
                self.assertRegex(response.json()["answer"], r"\b30\b")
                self.assertEqual(response.json()["sources"], ["Archive/Refund_Policy_2024.pdf"])

                response = await client.post("/ask", json={
                    "query": cases[0][0],
                    "filters": {"folder_path": "Archive", "include_archived": False},
                })
                self.assertEqual(response.status_code, 200, response.text)
                self.assertEqual(response.json()["sources"], [])

                updated_id = fake_drive.apply_sync_changes()
                fake_drive.downloads.clear()
                response = await client.post("/sync-drive")
                self.assertEqual(response.status_code, 200, response.text)
                summary = response.json()
                self.assertEqual(fake_drive.downloads, [updated_id])
                self.assertEqual(summary["documents_indexed"], 11)
                self.assertEqual(summary["documents_reembedded"], 1)
                self.assertEqual(summary["documents_reused"], 10)
                self.assertEqual(summary["paths_updated"], 1)
                self.assertEqual(summary["documents_removed"], 1)
                print("Incremental folder sync:", summary, flush=True)

                for question, value, sources in [
                    (cases[0][0], r"\b10\b", ["Policies/Refund_Policy.pdf"]),
                    (
                        "What was the refund window in the archived 2024 policy?",
                        r"\b30\b",
                        ["Archive/Refund_Policy_2024.pdf"],
                    ),
                    (cases[2][0], r"\b2 hours\b", ["SOPs/SOP-SEC-014.txt"]),
                    (cases[1][0], r"couldn't find", []),
                ]:
                    with self.subTest(question=question, sync="incremental"):
                        response = await client.post("/ask", json={"query": question})
                        self.assertEqual(response.status_code, 200, response.text)
                        result = response.json()
                        print(question, result, flush=True)
                        self.assertRegex(result["answer"], value)
                        self.assertEqual(result["sources"], sources)

                response = await client.post("/sync-drive")
                self.assertEqual(response.status_code, 200, response.text)
                self.assertEqual(response.json()["files_downloaded"], 0)
                self.assertEqual(response.json()["documents_reembedded"], 0)
