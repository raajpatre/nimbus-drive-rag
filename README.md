# Nimbus Drive RAG

Sync a Google Drive folder and its subfolders, then ask questions and get answers with file citations. The API also supports syncing a single file.

## Local setup

Use Python 3.11 or newer and [Ollama](https://ollama.com/download). Run these commands from the project root. Start Ollama with the app or run `ollama serve` in another terminal.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
ollama pull nomic-embed-text
ollama pull llama3.2:3b
```

If the models are already installed, skip the pulls. The API uses `http://127.0.0.1:11434` by default. Set `OLLAMA_URL` if your instance uses a different address. `OLLAMA_EMBED_MODEL` and `OLLAMA_CHAT_MODEL` override the model defaults. Re-sync after changing the embedding model.

## Connect Google Drive

1. In [Google Cloud Console](https://console.cloud.google.com/), select or create a project and enable the [Google Drive API](https://console.cloud.google.com/apis/library/drive.googleapis.com).
2. In Google Auth platform, configure Branding and Audience. If you use an External app in Testing, add your Google account as a test user. Under Data Access, add `https://www.googleapis.com/auth/drive.readonly`. The OAuth scope allows reading Drive files visible to the signed-in account. The app reads the configured file or folder tree.
3. Under Clients, create an OAuth client of type **Desktop app**. Download its JSON to the project root as `credentials.json`. Follow the [Google Drive Python quickstart](https://developers.google.com/workspace/drive/api/quickstart/python) for the console steps.
4. Create a `Nimbus_RAG_Test` folder in Drive and upload the contents of `nimbus_sample_data/drive_upload/` from the ZIP, keeping the subfolders. For the sample's native Google Docs export check, convert `Compliance_Policy.docx` and `Leave_Policy.docx` using **File → Save as Google Docs** and remove the two uploaded Word originals. Open your Drive folder and copy its ID from `https://drive.google.com/drive/folders/<FOLDER_ID>`.
5. Run the authorization command and approve read-only access in the browser. Then start the API.

   ```sh
   python -m nimbus_rag.drive
   export DRIVE_FOLDER_ID='paste-your-folder-id-here'
   python -m uvicorn nimbus_rag.api:app --host 127.0.0.1 --port 8000
   ```

The authorization command saves `token.json` locally. The project ignores both OAuth JSON files and the database directory. If Google revokes or expires your testing authorization, run the authorization command again.

For single-file mode, leave `DRIVE_FOLDER_ID` unset and set `DRIVE_FILE_ID` to the ID in the file's Drive link. If both are set, the folder takes precedence.

## Sync and verify

Open [Swagger UI](http://127.0.0.1:8000/docs) or use these commands from a second terminal.

```sh
curl --fail-with-body -sS -X POST http://127.0.0.1:8000/sync-drive

curl --fail-with-body -sS http://127.0.0.1:8000/ask \
  -H 'Content-Type: application/json' \
  -d '{"query":"How many days after delivery can a customer request a refund?"}'
```

The folder sync response shows the number of folders scanned, files found, documents indexed, and chunks indexed, along with the path and reason for each skipped file. Native Google Docs are exported to text. Uploaded Word files can also be parsed directly. Password-protected PDFs, corrupt files, empty files, and unsupported image files appear in the skip report.

The original policy gives a **14-day** window and cites `Policies/Refund_Policy.pdf` in folder mode. Single-file mode gives the filename alone.

## Scanned PDFs

The dependencies in `requirements.txt` include PDFium for rendering and RapidOCR with ONNX Runtime for local text recognition. The app reads the embedded text first and runs OCR on pages without text. Folder sync automatically retries PDFs that the previous text-only parser skipped for lack of text. After indexing, an unchanged scan reuses its embeddings like other documents.

Ask “What are the payment terms with Kaveri Logistics?” The sample agreement says **45 days from the invoice date** and the source is `Edge_Cases/Vendor_Agreement_Scanned.pdf`.

## Test incremental folder sync

Folder sync lists the tree and compares the content fingerprints or revision identifiers reported by Drive. Only new or changed content is downloaded and embedded. A path change with the same content reuses the saved embeddings and updates the citation. Files absent from the new listing are removed from folder search. The API commits these changes together after a successful scan.

Ordinary questions search current files. Ask for a historical policy or mention a year to include the sample's `Archive/` files.

1. Sync the original folder once. The first sync after upgrading an existing index also seeds revision metadata.
2. In `Policies`, use **Manage versions → Upload new version** on `Refund_Policy.pdf` and select `nimbus_sample_data/sync_changes/Refund_Policy.pdf` from the ZIP. This keeps the original Drive ID.
3. In `SOPs`, rename `IT_Security_SOP.txt` to `SOP-SEC-014.txt`. In `HR`, move `Leave_Policy.docx` or its converted Google Doc to the Drive trash.
4. Call `POST /sync-drive` again. With the rest of the folder unchanged, the result should report one download, one re-embedded document, one updated path, and one removed document.

In the live Drive test, this sync downloaded and re-embedded one document, updated one source path, and removed one document from search. The intern leave question returned an empty source list until the policy was restored as a native Google Doc. An unchanged repeat sync reported zero downloads and zero documents re-embedded.

## Verified sample outputs

These responses came from `POST /ask` against the live-synced Nimbus folder after the incremental edits and the native Google Docs export check. The two Google Docs appear by their folder-relative titles.

| Query | API response |
| --- | --- |
| How many days after delivery can a customer request a refund under the current policy? | `{"answer":"10","sources":["Policies/Refund_Policy.pdf"]}` |
| How long are customer invoices retained under the compliance policy? | `{"answer":"8 years","sources":["Policies/Compliance_Policy"]}` |
| How many earned leaves does an intern get? | `{"answer":"6","sources":["HR/Leave_Policy"]}` |
| What is the deadline for reporting a lost laptop to the IT helpdesk? | `{"answer":"2 hours","sources":["SOPs/SOP-SEC-014.txt"]}` |
| What are the payment terms with Kaveri Logistics? | `{"answer":"45 days from the invoice date","sources":["Edge_Cases/Vendor_Agreement_Scanned.pdf"]}` |
| What is our stock option policy? | `{"answer":"I couldn't find that in the synced documents.","sources":[]}` |

## Tests

Run the integration tests with Ollama running and both models installed. The tests simulate Drive HTTP responses using the bundled sample files. Parsing, storage, ranking, and answer generation run normally.

```sh
python -m unittest discover -s tests -v
```

## How it works

| Module | Responsibility |
| --- | --- |
| `drive.py` | Gets OAuth authorization, traverses Drive folders with paginated list requests, downloads supported uploads, and exports native Google Docs as text. |
| `documents.py` and `ocr.py` | Extract embedded text, run local OCR on image-only PDF pages, and prepare passages for indexing. |
| `models.py` | Calls Ollama in a batch for document embeddings and uses the same embedding model for the question. The chat model sees the retrieved passages and can return an answer or indicate that evidence is missing. |
| `index.py` | Persists document bytes, chunk text, embeddings, and folder-relative source paths in SQLite. It caches the FAISS index for each loaded snapshot. |
| `search.py` | Ranks normalized embeddings with FAISS `IndexFlatIP`. The selected vector positions map back to the stored passages and sources. |
| `api.py` | Exposes sync and query endpoints. Folder sync refreshes changed files and updates the searchable snapshot. The API maps the model's excerpt IDs back to source paths. |

An **embedding** is a vector representation of text. **Cosine similarity** compares the directions of two vectors, so passages about the same topic can rank highly even when the wording differs. **RAG** uses the top passages as context for the language model. It gives the model relevant policy text at query time without retraining it.

The API is a single-user local demo. Its searchable content is determined by what the signed-in Google account can read, including readable material in the sample's Restricted folder. It has no separate per-user permission model.
